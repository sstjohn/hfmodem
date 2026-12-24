# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Winlink stations on the air now, brought into each mode's station list.

Two sources list the same channels. rmsradar.ku0hn.radio serves the Winlink
gateway status feed as one JSON file for every mode; winlink.org exports a CSV
for one mode at a time. A channel is one callsign, centre frequency and
bandwidth, and a channel in either source is listed. Where both have it,
winlink.org's mode, hours, grid and town stand, and the later status report
gives the age.

Some gateways listed under VARA or ARDOP run another modem, and only the feed's
service code says so. The feed's codes therefore decide for every source, and for
the list already saved: such a channel is not listed, and a saved one is marked
`inactive_since` with its `service_code`.

Active means that the station reported to Winlink in the 48 hours before the
newest report in that source. A listed channel that no source has any more is
marked `inactive_since` and kept. Every field a source does not supply belongs
to the operator and stays as it was.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import io
import json
import re
import time
import urllib.request

from hfmodem import __version__
from hfmodem.core.band import DIAL_OFFSET_HZ

from . import modes, operator

RADAR_URL = 'https://rmsradar.ku0hn.radio/api/gateways'
RADAR, WINLINK = 'rmsradar.ku0hn.radio', 'winlink.org'
ACTIVE = timedelta(hours=48)
#: A second refresh inside this time reads the saved download.
CACHE_S = 600
TIMEOUT_S = 60
LARGEST = 32_000_000
#: The mode names of the winlink.org page, which begin the mode of every row.
NAMES = {'pactor': 'Pactor', 'vara': 'VARA', 'ardop': 'ARDOP', 'rpr': 'Robust Packet'}
LISTED = ('advertised_mode', 'bw_hz', 'hours', 'grid', 'qth')

BANDS = {160: (1_800_000, 2_000_000), 80: (3_500_000, 4_000_000),
         60: (5_250_000, 5_450_000), 40: (7_000_000, 7_300_000),
         30: (10_100_000, 10_150_000), 20: (14_000_000, 14_350_000),
         17: (18_068_000, 18_168_000), 15: (21_000_000, 21_450_000),
         12: (24_890_000, 24_990_000), 10: (28_000_000, 29_700_000)}


def band_for(centre):
    return next((band for band, (lo, hi) in BANDS.items() if lo <= centre <= hi), None)


def width(mode, advertised):
    """The bandwidth a listing names. Plain VARA is the 2300 Hz service: a wider
    gateway is listed as VARA 2750 and a plain one does not answer a 2750 call."""
    if mode == 'rpr':
        return 500
    match = re.search(r'\b(2750|2300|2000|1000|500|200)\b', advertised)
    if match:
        return int(match[1])
    return 2300 if mode == 'vara' and advertised.upper() in ('VARA', 'VARA HF') else None


def ident(call, band, centre, bw):
    return f'{call}-{band}m-{centre}' + (f'-{bw}' if bw else '')


def channel(mode, call, centre, advertised, *, hours='', grid='', qth='', reported=None):
    """One listed channel, or None where this mode has no use for the row."""
    call, advertised = call.strip().upper(), advertised.replace('\xa0', ' ').strip()
    band, bw = band_for(centre), None
    if (not advertised.upper().startswith(NAMES[mode].upper()) or re.search(r'\bFM\b', advertised.upper())
            or not re.fullmatch(r'[A-Z0-9]+(?:-[A-Z0-9]+)?', call)
            or not 0 < centre < 30_000_000 or band is None and mode != 'rpr'):
        return None
    if mode != 'pactor' and (bw := width(mode, advertised)) is None:
        return None
    peer = dict(id=ident(call, band, centre, bw), call=call, band_m=band, centre_hz=centre,
                dial_hz=centre - DIAL_OFFSET_HZ, advertised_mode=advertised,
                hours=hours.strip(), grid=grid.strip(), qth=qth.strip())
    if bw:
        peer['bw_hz'] = bw
    if reported:
        peer['reported_utc'] = reported.isoformat(timespec='seconds')
    return peer


def moment(text, form):
    try:
        return datetime.strptime(text.strip(), form).replace(tzinfo=timezone.utc)
    except (AttributeError, ValueError):
        return None


def from_radar(text, mode):
    """Only the PUBLIC service code: the feed lists other modems' gateways under
    the modes VARA, ARDOP and Packet, and those do not answer this station."""
    try:
        return [channel(mode, station['callsign'], int(row['center_frequency_hz']), row['raw_mode'],
                        hours=row.get('operating_hours') or '', grid=row.get('gridsquare') or '',
                        reported=moment(station.get('last_status'), '%a, %d %b %Y %H:%M:%S %Z'))
                for station in json.loads(text) for row in station['channels']
                if row['service_code'] == 'PUBLIC']
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'the reply is not a station list ({type(error).__name__})') from error


def other_modems(text, mode):
    """A test for rows the feed has under this mode's name for another modem.

    It gives the service code, or None. A dial can carry both, so a channel the
    feed also lists as PUBLIC is this mode's own.
    """
    own, other = set(), {}
    for station in json.loads(text):
        for row in station['channels']:
            peer = channel(mode, station['callsign'], int(row['center_frequency_hz']), row['raw_mode'])
            if peer and row['service_code'] == 'PUBLIC':
                own.add(key(mode, peer))
            elif peer:
                other[peer['call'], peer['centre_hz']] = row['service_code']
    return lambda peer: None if key(mode, peer) in own else other.get(key(mode, peer)[:2])


def service_codes(replies):
    """The feed's reply, or the last one saved: reading a CSV file asks no site for anything."""
    if RADAR in replies:
        return replies[RADAR][0]
    path = operator.data_root() / 'cache' / 'rmsradar-gateways.json'
    return path.read_text(encoding='utf-8') if path.is_file() else None


def from_winlink(text, mode):
    rows = csv.DictReader(io.StringIO(text.lstrip('\ufeff')))
    if not {'Callsign', 'Frequency', 'Mode'} <= set(rows.fieldnames or ()):
        raise ValueError('the reply is not a channel CSV')
    found = []
    for row in rows:
        match = re.fullmatch(r'([\d,]+(?:\.\d+)?)\s*(kHz|MHz|Hz)', (row['Frequency'] or '').strip(), re.I)
        if match:
            scale = {'hz': 1, 'khz': 1000, 'mhz': 1_000_000}[match[2].lower()]
            found.append(channel(
                mode, row['Callsign'] or '', round(float(match[1].replace(',', '')) * scale), row['Mode'] or '',
                hours=row.get('Hours') or '', grid=row.get('GridSquare') or '', qth=row.get('QTH') or '',
                reported=moment(row.get('Timestamp'), '%m/%d/%Y %I:%M:%S %p')))
    return found


def active(rows, mode, when=None):
    """The channels of the stations that still report, from a reply no older than that itself."""
    rows = [row for row in rows if row]
    if not rows:
        raise ValueError(f'lists no HF {NAMES[mode]} channels')
    newest = max((row['reported_utc'] for row in rows if 'reported_utc' in row), default=None)
    if not newest:
        return rows
    if when and when - datetime.fromisoformat(newest) > ACTIVE:
        raise ValueError(f'has no report since {newest[:10]}')
    oldest = (datetime.fromisoformat(newest) - ACTIVE).isoformat(timespec='seconds')
    return [row for row in rows if row.get('reported_utc', oldest) >= oldest]


def get_radar():
    """The station list, asked for with nothing about this station in the request."""
    request = urllib.request.Request(RADAR_URL, headers={'User-Agent': f'hfmodem/{__version__}'})
    deadline = time.monotonic() + TIMEOUT_S
    body = bytearray()
    with urllib.request.urlopen(request, timeout=20) as reply:
        while block := reply.read1(1 << 16):
            body += block
            if time.monotonic() > deadline or len(body) > LARGEST:
                raise ValueError('the reply was too slow or too large')
        if reply.length:
            raise ValueError('the reply was cut short')
    return body.decode('utf-8')


def get_winlink(mode):
    from hfcapture import fetch_gateways
    return fetch_gateways(NAMES[mode])


def download(name, get, check):
    """One reply and its time, kept for a few minutes once `check` can read it."""
    path = operator.data_root() / 'cache' / name
    if path.is_file() and 0 <= time.time() - path.stat().st_mtime < CACHE_S:
        return path.read_text(encoding='utf-8'), datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    text = get()
    check(text)
    operator.write_atomic(path, text)
    return text, datetime.now(timezone.utc)


def key(mode, peer):
    advertised = peer.get('advertised_mode') or ''
    return peer['call'].upper(), peer['centre_hz'], width(mode, advertised) or peer.get('bw_hz')


def from_listing(peer):
    """Whether a source ever listed this channel. One the operator wrote is never marked."""
    return any(peer.get(field) for field in ('advertised_mode', 'advertised', 'advertised_pactor_levels'))


def combine(mode, sources):
    """Every channel in any source; a later source stands where two disagree."""
    found = {}
    for name, rows in sources.items():
        for row in rows:
            peer = found.setdefault(key(mode, row), {'sources': []})
            reported = max(peer.get('reported_utc', ''), row.get('reported_utc', ''))
            peer.update({field: value for field, value in row.items() if value not in ('', None)
                         or field not in peer})
            if reported:
                peer['reported_utc'] = reported
            peer['sources'] = list(dict.fromkeys([*peer['sources'], name]))
    return found


def merge(mode, peers, found, *, complete, now):
    """The new list in the operator's order, and the calls added, changed and gone.

    A saved channel is matched by what it is, not by its ID, so a channel the
    operator named keeps its name and notes.
    """
    peers, fresh = [dict(peer) for peer in peers], dict(found)
    said = {'added': [], 'changed': [], 'gone': []}
    for peer in peers:
        listed = found.get(key(mode, peer))
        if listed is None:
            if complete and from_listing(peer) and not peer.get('inactive_since'):
                peer['inactive_since'] = now
                said['gone'].append(peer['call'])
            continue
        fresh.pop(key(mode, peer), None)
        listed = {field: value for field, value in listed.items() if value not in ('', None)}
        peer.pop('service_code', None)
        if peer.pop('inactive_since', None):
            said['added'].append(peer['call'])
        elif any(field in listed and peer.get(field) != listed[field] for field in LISTED):
            said['changed'].append(peer['call'])
        if peer['id'] != ident(peer['call'], peer['band_m'], peer['centre_hz'], peer.get('bw_hz')):
            listed['id'] = peer['id']
        peer.pop('status_timestamp', None)
        peer.update(listed)
    new = sorted(fresh.values(), key=lambda peer: (peer['centre_hz'], peer['call'], peer.get('bw_hz', 0)))
    said['added'] += [peer['call'] for peer in new]
    return peers + new, said


def describe(mode, peers, station):
    """Distance from the station's grid, and the licence note Robust Packet channels carry."""
    from hfcapture import distance_km, grid_to_latlon
    from . import rpr
    home = grid_to_latlon(station.grid) if station and station.grid else None
    licence = rpr.licence(station) if mode == 'rpr' else None
    for peer in peers:
        if home and re.fullmatch(r'[A-Ra-r]{2}\d{2}(?:[A-Xa-x]{2})?', peer.get('grid') or ''):
            peer['distance_km'] = round(distance_km(home, grid_to_latlon(peer['grid'])), 1)
        if licence:
            peer.pop('warning', None)
            if reason := rpr.warning(peer['centre_hz'], licence):
                peer['warning'] = reason


def export(mode, peers):
    """The active channels in winlink.org's own CSV columns, where the modems' channel
    guard and handshake readers look for them."""
    out = io.StringIO()
    rows = csv.writer(out, lineterminator='\n')
    rows.writerow(('Timestamp', 'Callsign', 'BaseCallsign', 'GridSquare', 'Frequency', 'Mode',
                   'Hours', 'Sysop', 'QTH'))
    for peer in peers:
        if from_listing(peer) and not peer.get('inactive_since'):
            rows.writerow((peer.get('reported_utc', ''), peer['call'], peer['call'].split('-')[0],
                           peer.get('grid', ''), f'{peer["centre_hz"] / 1000:,.3f} KHz',
                           peer.get('advertised_mode') or peer.get('advertised', ''),
                           peer.get('hours', ''), '', peer.get('qth', '')))
    operator.write_atomic(operator.data_root() / 'cache' / f'winlink-{mode}-gateways.csv', out.getvalue())


def calls(names):
    names = list(dict.fromkeys(names))
    return f' ({", ".join(names[:5])}{", …" if len(names) > 5 else ""})' if names else ''


def reason(error):
    code = getattr(error, 'code', None)
    return f'HTTP {code}' if code else str(getattr(error, 'reason', '') or error) or type(error).__name__


def refresh(names=operator.MODES, *, winlink=False, csv_path=None):
    """Bring the named modes' lists up to date and say what moved, one line a mode."""
    from hfmodem.core import config
    station = config.load(operator.station_file()).station if operator.station_file().is_file() else None
    now = datetime.now(timezone.utc)
    asked = [str(csv_path)] if csv_path else [RADAR, WINLINK] if winlink else [RADAR]
    replies, failed, downloaded, lines, updated = {}, {}, {}, [], 0
    if csv_path:
        replies[str(csv_path)] = csv_path.read_text(encoding='utf-8-sig'), None
    for mode in names:
        sources, times, notes = {}, [], []
        for name in asked:
            if name in failed:
                continue

            def read(text, when=None):
                return active((from_radar if name == RADAR else from_winlink)(text, mode), mode, when)
            try:
                if name == WINLINK:
                    replies[name] = download(f'winlink-{mode}-download.csv', lambda: get_winlink(mode), read)
                elif name not in replies:
                    replies[name] = download('rmsradar-gateways.json', get_radar, read)
            except (ValueError, OSError, HTTPException) as error:
                failed[name] = reason(error)
                continue
            text, when = replies[name]
            try:
                sources[name] = read(text, when)
            except ValueError as error:
                notes.append(f'{name} {error}')
                continue
            times.append(when or now)
            downloaded[name] = min(when, downloaded.get(name, when)) if when else None
        if not sources:
            lines.append(f'{mode.upper():7} unchanged' + ''.join(f'; {note}' for note in notes))
            continue
        target = modes.resolve(mode).roster
        saved = operator.read_roster(target)
        before = [peer for peer in saved['peers'] if from_listing(peer) and not peer.get('inactive_since')]
        codes = service_codes(replies)
        if codes is None and mode in ('vara', 'ardop'):
            notes.append("other modems' gateways may be among them until `console peers refresh` reads the service codes")
        other = other_modems(codes or '[]', mode)
        found = combine(mode, {name: [row for row in rows if not other(row)] for name, rows in sources.items()})
        # A list half the size of the saved one is a partial reply sooner than
        # half the stations closing, so it adds and corrects but retires nothing.
        partial = len(before) >= 20 and len(found) * 2 < len(before)
        peers, said = merge(mode, saved['peers'], found, now=now.isoformat(timespec='seconds'),
                            complete=len(sources) == len(asked) and not partial)
        for peer in peers:
            if from_listing(peer) and (code := other(peer)):
                peer['service_code'] = code
                if not peer.get('inactive_since'):
                    peer['inactive_since'] = now.isoformat(timespec='seconds')
                    said['gone'].append(peer['call'])
        describe(mode, peers, station)
        saved.pop('copied_from', None)
        saved.update(peers=peers, retrieved_utc=min(times).isoformat(timespec='seconds'), source=', '.join(sources))
        if station:
            saved.update(station=f'{station.mycall} {station.grid}', local_grid=station.grid)
        operator.write_roster(target, saved)
        export(mode, peers)
        updated += 1
        notes = ['a short reply, so no station was marked gone'] * partial + notes
        lines.append(f'{mode.upper():7} {sum(not peer.get("inactive_since") for peer in peers)} active channels: '
                     + ', '.join(f'{len(said[what])} {what}{calls(said[what])}'
                                 for what in ('added', 'changed', 'gone'))
                     + ''.join(f'; {note}' for note in notes))
    for name, why in failed.items():
        lines.append(f'{name} did not give a list ({why}).'
                     + (' No station was marked gone.' if updated else ''))
    if not updated:
        raise ValueError('Nothing was refreshed; the saved lists are unchanged.\n' + '\n'.join(lines))
    return lines + [f'From {name}' + (f', downloaded {when:%Y-%m-%d %H:%M} UTC.' if when else '.')
                    for name, when in downloaded.items()]
