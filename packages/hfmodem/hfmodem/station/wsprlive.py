# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Who heard a station's WSPR, from the database of WSPRnet's reports at https://wspr.live.

It answers SQL sent in a web address (https://wspr.live, 2026-12-28). A question names the
callsign asked about, the time and the bands, and nothing about who asks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from urllib.parse import urlencode

from hfmodem.core.config import spell_power
from hfmodem.harrier.ramp import stated_w
from hfmodem.harrier.wspr_message import POWERS

from .ohfd_tally import KM_PER_MILE, _plain
from .pskreporter import _CALL
from .wsprnet import _asked, _fetch

URL = 'https://db1.wspr.live/'
#: The database numbers a band by its whole megahertz.
BANDS = {160: 1, 80: 3, 60: 5, 40: 7, 30: 10, 20: 14, 17: 18, 15: 21, 12: 24, 10: 28, 6: 50}
_METRES = {mhz: metres for metres, mhz in BANDS.items()}
#: The most reports asked for, newest first.
MOST = 5000
#: The database's number for WSPR in two-minute slots.
TWO_MINUTE = 1


@dataclass(frozen=True)
class Report:
    """One listener's report of one transmission."""
    at: datetime
    band_m: int
    hz: float
    snr_db: int
    dbm: int
    by: str
    grid: str
    km: int

    @property
    def miles(self):
        return f'{self.km / KM_PER_MILE:,.0f}'


def question(call, hours, band_m=None):
    if not _CALL.fullmatch(call):
        raise ValueError(f'{call} is not a callsign')
    bands = ', '.join(map(str, [BANDS[band_m]] if band_m else BANDS.values()))
    return ('SELECT toUnixTimestamp(time), band, toFloat64(frequency), snr, power, rx_sign, rx_loc, distance '
            f"FROM wspr.rx WHERE tx_sign = '{call}' AND time > now() - INTERVAL {hours} HOUR AND band IN ({bands}) "
            f'AND code = {TWO_MINUTE} ORDER BY time DESC, distance DESC LIMIT {MOST} FORMAT JSONCompact')


def heard(call, hours, band_m=None, *, fetch=_fetch):
    """The reports of `call` in the last `hours`, newest first. OSError or ValueError says why there is no answer."""
    query = question(call, hours, band_m)
    reply = _asked(fetch, f'{URL}?{urlencode(dict(query=query))}')
    try:
        return [Report(datetime.fromtimestamp(at, timezone.utc), _METRES[band], hz, snr, dbm, _plain(by), _plain(grid), km)
                for at, band, hz, snr, dbm, by, grid, km in json.loads(reply)['data']]
    except (KeyError, TypeError, ValueError):
        raise ValueError('its answer was not understood') from None


def table(reports, rows):
    """The newest `rows` reports, then the farthest listener and the best signal on each band."""
    shown = [['UTC', 'band', 'MHz', 'SNR', 'power', 'listener', 'locator', 'miles']]
    shown += [[f'{r.at:%Y-%m-%d %H:%M}', f'{r.band_m} m', f'{r.hz / 1e6:.6f}', f'{r.snr_db:+d}', _power(r.dbm), r.by,
               r.grid, r.miles] for r in reports[:rows]]
    bands = [['band', 'reports', 'listeners', 'farthest', 'best SNR']]
    for band_m in sorted({r.band_m for r in reports}, reverse=True):
        there = [r for r in reports if r.band_m == band_m]
        far, loud = max(there, key=lambda r: r.km), max(there, key=lambda r: r.snr_db)
        bands.append([f'{band_m} m', f'{len(there):,}', f'{len({r.by for r in there}):,}', f'{far.by}, {far.miles} miles',
                      f'{loud.snr_db:+d} dB, {loud.by}'])
    return [*_columns(shown, '><>>><<>'), '', *_columns(bands, '>>><<')]


def _power(dbm):
    return spell_power(stated_w(dbm)) if dbm in POWERS else f'{dbm} dBm'


def _columns(rows, sides):
    wide = [max(map(len, column)) for column in zip(*rows)]
    return ['  ' + '  '.join(f'{cell:{side}{w}}' for cell, side, w in zip(row, sides, wide)).rstrip() for row in rows]
