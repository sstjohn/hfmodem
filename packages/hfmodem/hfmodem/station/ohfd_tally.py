# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Who reported our own OHFD transmissions to ohfd.org, and at what power.

The site gives its latest messages at /api/v1/spots, for a band and up to a limit (read
2026-12-27). It is asked for everybody's, and ours are picked out here."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPException
import json
from urllib.request import Request, urlopen

from hfmodem.core.config import spell_power
from hfmodem.harrier.ramp import stated_w

from . import ohfd_org
from .pskreporter import Reception, SOFTWARE, _band

#: The most the site gives in one answer, whatever is asked for.
MOST = 500
REPLY_LIMIT = 4 << 20
TIMEOUT_S = 10
#: A receiver dates a message by when it was read, usually about this long after it ended.
READ_S = 10
#: How far from that a report may be dated and still be of that transmission.
NEAR_S = 60
KM_PER_MILE = 1.609344


@dataclass(frozen=True)
class Sent:
    """One whole transmission. `ended` is Unix time."""
    ended: float
    hz: float
    mode: str
    call: str
    dbm: int | None


def fetch(band_m):
    request = Request(f'{ohfd_org.URL}spots?band={band_m}m&limit={MOST}', headers={'User-Agent': SOFTWARE})
    with urlopen(request, timeout=TIMEOUT_S) as reply:
        answer = json.loads(reply.read(REPLY_LIMIT))
    if not isinstance(answer, dict) or not isinstance(answer.get('spots'), list):
        raise ValueError('its answer was not understood')
    return [spot for spot in answer['spots'] if isinstance(spot, dict) and type(spot.get('ts')) in (int, float)]


def lines(sent, *, get=fetch):
    """The table for the screen, or the one line that says why there is none."""
    if not sent:
        return []
    known, spots = [], []
    try:
        for band in sorted({band for one in sent if (band := _band(one.hz))}):
            found = get(band)
            since = min(spot['ts'] for spot in found) if len(found) >= MOST else 0
            known += [one for one in sent if _band(one.hz) == band and one.ended >= since]
            spots += [(band, spot) for spot in found]
    except (OSError, HTTPException, ValueError) as error:
        return [f'ohfd.org did not say who heard this run ({error})']
    except KeyboardInterrupt:
        return ['stopped before ohfd.org said who heard this run']
    return _table(known, spots, len(sent) - len(known))


def matches(one, band, spot):
    return (_band(one.hz) == band and abs(spot['ts'] - one.ended - READ_S) <= NEAR_S
            and (spot.get('tx_call'), spot.get('tier'), spot.get('tx_pwr_dbm')) == (one.call, one.mode.upper(), one.dbm))


def receptions(one):
    """Reports of one sounding, from receivers on the same band."""
    band = _band(one.hz)
    found = []
    for spot in fetch(band):
        call, snr = _plain(spot.get('rx_call')), spot.get('snr_db')
        if (matches(one, band, spot) and call and call != one.call
                and type(snr) in (int, float) and -1000 < snr < 1000):
            found.append(Reception(call, datetime.fromtimestamp(spot['ts'], timezone.utc), band, one.mode.upper(),
                                   _plain(spot.get('rx_grid')), snr, 'ohfd.org'))
    return found


def _table(sent, spots, older):
    heard, where = defaultdict(dict), {}
    for band, spot in spots:
        off = {n: abs(spot['ts'] - one.ended - READ_S) for n, one in enumerate(sent)
               if matches(one, band, spot)}
        call, snr, km = _plain(spot.get('rx_call')), spot.get('snr_db'), spot.get('distance_km')
        if not off or not call or type(snr) not in (int, float):
            continue
        heard[call][min(off, key=off.get)] = snr
        where[call] = _plain(spot.get('rx_grid')), km / KM_PER_MILE if type(km) in (int, float) else None
    many = f'{len(sent)} transmission{"s" if len(sent) != 1 else ""}'
    missing = [f'  {older} earlier ones are left out: the site gives only its last {MOST} reports'] if older else []
    if not heard:
        return [f'ohfd.org: nobody reported {many}'] + missing
    powers = sorted({one.dbm for one in sent}, key=lambda dbm: -99 if dbm is None else dbm)
    at = {dbm: [n for n, one in enumerate(sent) if one.dbm == dbm] for dbm in powers}
    rows = [['receiver', '', 'miles', *('not said' if dbm is None else spell_power(stated_w(dbm)) for dbm in powers),
             'best mi/W']]
    for call in sorted(heard, key=lambda call: (-(where[call][1] or 0), call)):
        grid, miles = where[call]
        cells, least = [], None
        for dbm in powers:
            got = [heard[call][n] for n in at[dbm] if n in heard[call]]
            cells.append(f'{sum(got) / len(got):+.0f} {len(got)}/{len(at[dbm])}' if got else f'0/{len(at[dbm])}')
            if got and dbm is not None and least is None:
                least = stated_w(dbm)
        rows.append([call, grid, '' if miles is None else f'{miles:,.0f}', *cells,
                     '' if None in (miles, least) else f'{miles / least:,.0f}'])
    wide = [max(map(len, column)) for column in zip(*rows)]
    return [f'ohfd.org: who reported {many}. At each power, the average SNR in dB and how many were reported',
            *('  ' + '  '.join(cell.ljust(w) if n < 2 else cell.rjust(w)
                               for n, (cell, w) in enumerate(zip(row, wide))).rstrip() for row in rows), *missing]


def _plain(text):
    return ''.join(filter(str.isprintable, text))[:16] if isinstance(text, str) else ''
