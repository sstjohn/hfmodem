# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Winlink and RadioPost gateways, brought into each mode's station list.

Two sources list the same channels. rmsradar.ku0hn.radio serves the Winlink
gateway status feed as one JSON file for every mode; winlink.org exports a CSV
for one mode at a time. A channel is one callsign, centre frequency and
bandwidth, and a channel in either source is listed. Where both have it,
winlink.org's mode, hours, grid and town stand, and the later status report
gives the age. RadioPost lists USB dials and the time to scan the channels.

Some gateways listed under VARA or ARDOP run another modem, and only the feed's
service code says so. Mercury, Data2G, Aether HF and Ion HF have lists of their
own, from their codes. The feed's codes therefore decide for every source, and for
the list already saved: such a channel is not listed, and a saved one is marked
`inactive_since` with its `service_code`.

The packet forwarding network at tprfn.net names the BBS callsigns of its hubs.
Where a hub's station also has a VARA or ARDOP gateway, its channels carry that
callsign as `bbs`: the same modem port answers for both. Chat stations come from
this station's own chat records and, when asked for, from PSKReporter. They join
the VARA and PACTOR lists with `kind` "chat", and `bbs` once one has sent its file list.

Active means that the station reported to Winlink in the 48 hours before the
newest report in that source. A listed channel that no source has any more is
marked `inactive_since` and kept. Every field a source does not supply belongs
to the operator and stays as it was.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import io
import json
import re
import time
from urllib.parse import urlencode
import urllib.request
from xml.etree import ElementTree

from hfmodem import __version__
from hfmodem.core import config
from hfmodem.core.band import DIAL_OFFSET_HZ

from . import modes, operator

RADAR_URL = 'https://rmsradar.ku0hn.radio/api/gateways'
HUBS_URL = 'https://www.tprfn.net/tprfn-hub-profiles'
SPOTS_URL = 'https://retrieve.pskreporter.info/query'
RADAR, WINLINK = 'rmsradar.ku0hn.radio', 'winlink.org'
RADIOPOST = 'radiopost.org'
HUBS, SPOTS, OWN = 'tprfn.net', 'pskreporter.info', 'this station'
AGENT = 'station-list/1.0'
#: The hub list changes a few times a year.
HUBS_CACHE_S = 86_400
#: How far a chat slot lies from its calling frequency at most.
SLOTS_HZ = 4_500
ACTIVE = timedelta(hours=48)
#: A second refresh inside this time reads the saved download.
CACHE_S = 600
TIMEOUT_S = 60
LARGEST = 32_000_000
#: The mode names of the winlink.org page, which begin the mode of every row.
NAMES = {'pactor': 'Pactor', 'vara': 'VARA', 'ardop': 'ARDOP', 'rpr': 'Robust Packet',
         'mercury': 'Mercury', 'data2g': 'Data2G', 'aether': 'Aether HF', 'ion': 'Ion HF', 'ohf2800': 'OHF 2800', 'modem73': 'MODEM73', 'sabir': 'Sabir'}
#: The service codes of the modes Winlink lists under another's name.
CODES = {'mercury': 'MERCURY', 'data2g': 'DATA2G', 'aether': 'AETHER', 'ion': 'IONHF'}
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
    if mode == 'sabir':
        return next((bw for bw in operator.WIDTHS[mode] if advertised.upper() == f'SABIR {bw}'), None)
    if mode == 'ohf2800':
        return 500 if advertised.endswith(' 500') else 2800
    if mode == 'modem73':
        return 2400 if advertised.upper() in ('MODEM73', 'MODEM73 HF', 'MODEM73 2400') else None
    if mode == 'ion':
        return 2450
    if mode in CODES:
        return next((bw for bw in operator.WIDTHS[mode] if advertised.endswith(f' {bw}')), 2300)
    match = re.search(r'\b(2750|2400|2300|2000|1000|500|200)\b', advertised)
    if match and (match[1] != '2400' or mode == 'ardop'):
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
    if mode == 'modem73':
        from hfmodem.ax25.frame import address, callsign
        try:
            call = callsign(address(call))
        except ValueError:
            return None
    peer = dict(id=ident(call, band, centre, bw), call=call, band_m=band, centre_hz=centre,
                dial_hz=centre - DIAL_OFFSET_HZ, advertised_mode=advertised,
                hours=hours.strip(), grid=grid.strip(), qth=qth.strip())
    if bw:
        peer['bw_hz'] = bw
    if reported:
        peer['reported_utc'] = reported.isoformat(timespec='seconds')
    return peer


def direct(call, dial, width=None, band=None, *, mode):
    if not call:
        raise ValueError('Give the station callsign with --dial.')
    if mode == 'modem73':
        from hfmodem.ax25.frame import address, callsign
        call = callsign(address(call.upper()))
        if width not in (None, 2400):
            raise ValueError('MODEM73 takes 2400 Hz')
        advertised = 'MODEM73 2400'
    else:
        from hfmodem.aplomado.frames import address
        address(call.upper())
        if width not in (None, 500, 2800):
            raise ValueError('OHF 2800 takes 500 or 2800 Hz')
        advertised = f'OHF 2800 {width or 2800}'
    peer = channel(mode, call, dial + DIAL_OFFSET_HZ, advertised)
    if not peer or band and peer['band_m'] != band:
        raise ValueError('Check the call, band and USB dial in Hz.')
    return dict(peer, manual=True)


def moment(text, form):
    try:
        return datetime.strptime(text.strip(), form).replace(tzinfo=timezone.utc)
    except (AttributeError, ValueError):
        return None


def from_radar(text, mode):
    """The rows with this mode's service code, PUBLIC for most: the feed lists other
    modems' gateways under VARA, ARDOP and Packet. A row under another mode's name has
    that mode's bandwidth, of which only 500 Hz says anything here."""
    code = CODES.get(mode, 'PUBLIC')

    def advertised(row):
        if mode not in CODES:
            return row['raw_mode']
        narrow = mode != 'ion' and re.search(r'\b500\b', row['raw_mode'])
        return NAMES[mode] + (' 500' if narrow else '')
    try:
        return [channel(mode, station['callsign'], int(row['center_frequency_hz']), advertised(row),
                        hours=row.get('operating_hours') or '', grid=row.get('gridsquare') or '',
                        reported=moment(station.get('last_status'), '%a, %d %b %Y %H:%M:%S %Z'))
                for station in json.loads(text) for row in station['channels']
                if row['service_code'] == code]
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'the reply is not a station list ({type(error).__name__})') from error


def get_radiopost():
    return get(f'https://{RADIOPOST}/data/directory.json')


def from_radiopost(text):
    rows = {mode: [] for mode in modes.KNOWN}
    try:
        for station in json.loads(text)['gateways']:
            for row in station['channels']:
                mode = 'vara' if row['modem'] == 'vara-hf' else row['modem']
                if mode not in rows or row.get('mode', 'USB') != 'USB':
                    continue
                bw, dial = row.get('bandwidth_hz'), row['dial_hz']
                if type(dial) is not int:
                    continue
                advertised = NAMES[mode]
                if mode != 'pactor':
                    if type(bw) is not int or bw not in operator.WIDTHS[mode]:
                        continue
                    advertised += f' {bw}'
                peer = channel(mode, station['callsign'], dial + DIAL_OFFSET_HZ, advertised,
                               grid=station.get('grid') or '', qth=station.get('place') or '',
                               hours=station.get('hours') or '')
                if peer:
                    scan = row.get('scan_s')
                    if type(scan) in (int, float) and 0 < scan < float('inf'):
                        peer['scan_s'] = scan
                    rows[mode].append(peer)
    except (KeyError, AttributeError, TypeError, RecursionError) as error:
        raise ValueError('invalid RadioPost directory') from error
    if not any(rows.values()):
        raise ValueError('no supported HF channels')
    return rows


def systems(peer):
    """The mail systems this channel is listed for, as `config.MAIL_SYSTEMS` names them.

    A list from before the RadioPost directory has no `sources`, and one the operator wrote is in neither.
    """
    sources = set(peer.get('sources', ()))
    winlink = bool(sources & {RADAR, WINLINK}) or (from_listing(peer) and sources != {RADIOPOST})
    return (('wl',) if winlink else ()) + (('rp',) if RADIOPOST in sources else ())


def service(peer):
    return ' + '.join(config.MAIL_SYSTEMS[system] for system in systems(peer))


def services(peers):
    counts = Counter(service(p) for p in peers if not p.get('inactive_since'))
    return ', '.join(f'{n} {name}' for name, n in sorted(counts.items()) if name)


def other_modems(text, mode):
    """A test for rows the feed has under this mode's name for another modem.

    It gives the service code, or None. A dial can carry both, so a channel the
    feed also lists as PUBLIC is this mode's own.
    """
    own, other = set(), {}
    for station in json.loads(text):
        for row in station['channels']:
            peer = channel(mode, station['callsign'], int(row['center_frequency_hz']), row['raw_mode'])
            if peer and row['service_code'] == CODES.get(mode, 'PUBLIC'):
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


def get(url, agent=AGENT):
    """A page, asked for with nothing about this station in the request."""
    request = urllib.request.Request(url, headers={'User-Agent': agent})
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


def get_radar():
    return get(RADAR_URL, f'hfmodem/{__version__}')


def get_hubs():
    return get(HUBS_URL)


def get_spots():
    return get(SPOTS_URL + '?' + urlencode(dict(mode='VARAC', flowStartSeconds=-3600, rronly=1)))


def get_winlink(mode):
    from hfcapture import fetch_gateways
    return fetch_gateways(NAMES[mode])


def download(name, get, check, keep=None):
    """One reply and its time, kept for a few minutes, or `keep` seconds, once `check` can read it."""
    path = operator.data_root() / 'cache' / name
    if path.is_file() and 0 <= time.time() - path.stat().st_mtime < (CACHE_S if keep is None else keep):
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


def merge(mode, peers, found, *, complete, now, post_complete=True):
    """The new list in the operator's order, and the calls added, changed and gone.

    A saved channel is matched by what it is, not by its ID, so a channel the
    operator named keeps its name and notes.
    """
    peers, fresh = [dict(peer) for peer in peers], dict(found)
    said = {'added': [], 'changed': [], 'gone': []}
    for peer in peers:
        listed = found.get(key(mode, peer))
        if listed is None:
            if not post_complete and RADIOPOST in peer.get('sources', ()):
                continue
            if complete and from_listing(peer) and not peer.get('inactive_since'):
                peer['inactive_since'] = now
                said['gone'].append(peer['call'])
            continue
        fresh.pop(key(mode, peer), None)
        listed = {field: value for field, value in listed.items() if value not in ('', None)}
        previous = service(peer), peer.get('scan_s')
        if RADIOPOST in peer.get('sources', ()):
            if post_complete:
                peer.pop('scan_s', None)
            elif RADIOPOST not in listed['sources']:
                listed['sources'].append(RADIOPOST)
        if not complete and RADIOPOST in listed['sources']:
            listed['sources'] += [name for name in peer.get('sources', ()) if name not in listed['sources']]
        peer.pop('service_code', None)
        if peer.pop('inactive_since', None):
            said['added'].append(peer['call'])
        elif (any(field in listed and peer.get(field) != listed[field] for field in LISTED)
              or previous != (service(listed), listed.get('scan_s', peer.get('scan_s')))):
            said['changed'].append(peer['call'])
        if peer['id'] != ident(peer['call'], peer['band_m'], peer['centre_hz'], peer.get('bw_hz')):
            listed['id'] = peer['id']
        peer.pop('status_timestamp', None)
        peer.update(listed)
    new = sorted(fresh.values(), key=lambda peer: (peer['centre_hz'], peer['call'], peer.get('bw_hz', 0)))
    said['added'] += [peer['call'] for peer in new]
    return peers + new, said


def base(call):
    return call.upper().split('-')[0]


def from_hubs(text):
    """The BBS callsign of each hub, by the callsign without its SSID."""
    found = {base(call): call for call in re.findall(r'\bhub-([A-Z0-9]{3,7}(?:-\d{1,2})?)\.pdf', text)}
    if not found:
        raise ValueError('names no hubs')
    return found


def mark_boards(peers, boards):
    """Put each hub's BBS callsign on its channels. A mark the operator wrote stands."""
    held = {peer['bbs'] for peer in peers if peer.get('bbs_source') == HUBS}
    whole = len(boards) * 2 >= len(held)
    for peer in peers:
        if peer.get('kind') == 'chat' or peer.get('bbs') and not peer.get('bbs_source'):
            continue
        if call := boards.get(base(peer['call'])):
            peer.update(bbs=call, bbs_source=HUBS)
        elif whole and peer.pop('bbs_source', None):
            del peer['bbs']


def chat_station(call, hz, when, *, grid='', source, carrier=None, beacon=False):
    """The mode and the channel of a chat station, or None away from the chat frequencies.

    A local CHAT beacon names its own listening dial, including a saved channel.
    """
    from hfmodem.contact import chat_channels, pchat, vchat
    call = call.upper() if carrier == 'sabir' else call.upper().removesuffix('-9')
    mode, dial = next(((mode, dial) for mode, dials, within in (
        ('vara', vchat.CALLING_HZ, SLOTS_HZ), ('pactor', pchat.CALLING_HZ, 0), ('js8', chat_channels.JS8_HZ, 0))
        for dial in dials.values() if abs(hz - dial) <= within), (None, None))
    if beacon and source == OWN and carrier in chat_channels.MODES:
        dial = hz
    centre = dial and dial + DIAL_OFFSET_HZ
    if dial is None or band_for(centre) is None or not re.fullmatch(r'(?=.*\d)[A-Z0-9]{3,9}(?:-\d{1,2})?', call):
        return None
    if carrier in chat_channels.MODES:
        mode = carrier
    band, bw = band_for(centre), {'bw_hz': 500} if mode in ('vara', 'sabir') else {}
    return mode, dict(id=f'{ident(call, band, centre, bw.get("bw_hz"))}-chat', call=call, kind='chat', band_m=band,
                      centre_hz=centre, dial_hz=dial, **bw, grid=grid, sources=[source],
                      reported_utc=when.astimezone(timezone.utc).isoformat(timespec='seconds'))


def from_spots(text):
    try:
        reports = ElementTree.fromstring(text).iter('receptionReport')
    except ElementTree.ParseError as error:
        raise ValueError('the reply is not a list of reports') from error
    found = []
    for report in reports:
        try:
            found.append(chat_station(
                report.attrib['senderCallsign'], int(report.attrib['frequency']),
                datetime.fromtimestamp(int(report.attrib['flowStartSeconds']), timezone.utc),
                grid=report.attrib.get('senderLocator', '')[:6], source=SPOTS))
        except (KeyError, ValueError, OverflowError, OSError):
            continue
    if not any(found):
        raise ValueError('lists no HF chat stations')
    return [one for one in found if one]


def from_own_chat(since=None):
    """What this station's chat sessions heard, and the stations that sent it their BBS file list.

    `since` passes by the sessions that ended before it.
    """
    found, boards = [], set()
    for path in sorted((operator.mode_root('vara-chat') / 'sessions').glob('*/events.jsonl')):
        if since is not None and path.stat().st_mtime < since.timestamp():
            continue
        with path.open(encoding='utf-8', errors='replace') as lines:
            for line in lines:
                if '"heard"' not in line and '"bbs_directory"' not in line:
                    continue
                try:
                    record = json.loads(line)
                    directory = record['kind'] == 'bbs_directory' and record['text'].startswith('<BL:')
                    if not directory and record['kind'] != 'heard':
                        continue
                    one = chat_station(record['peer' if directory else 'call'], record['dial_hz'],
                                       datetime.fromisoformat(record['utc']), grid=record.get('grid') or '',
                                       carrier=record.get('mode'), source=OWN, beacon=record.get('beacon', False))
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
                if one:
                    found.append(one)
                    if directory:
                        boards.add(one[1]['call'])
    return found, boards


def merge_chat(peers, found, boards, now):
    """The list with its chat stations brought up to date.

    One that has no BBS and was last heard longer ago than `ACTIVE` is dropped:
    it was a report of one evening, not a station with a schedule.
    """
    oldest = (now - ACTIVE).isoformat(timespec='seconds')
    chat = {peer['id']: dict(peer) for peer in peers if peer.get('kind') == 'chat'}
    for one in found:
        peer = chat.setdefault(one['id'], dict(one))
        peer['sources'] = list(dict.fromkeys([*peer.get('sources', ()), *one['sources']]))
        peer['reported_utc'] = max(peer.get('reported_utc', ''), one['reported_utc'])
        peer['grid'] = one['grid'] or peer.get('grid', '')
    for peer in chat.values():
        if peer['call'] in boards:
            peer['bbs'] = peer['call']
    grids = {peer['call']: peer['grid'] for peer in chat.values() if peer.get('grid')}
    for peer in chat.values():
        peer['grid'] = peer.get('grid') or grids.get(peer['call'], '')
    return ([peer for peer in peers if peer.get('kind') != 'chat']
            + [peer for peer in chat.values() if peer.get('bbs') or peer.get('reported_utc', oldest) >= oldest])


def describe(mode, peers, station):
    """Distance from the station's grid, and the licence note Robust Packet channels carry."""
    from hfcapture import distance_km, grid_to_latlon
    from . import rpr
    home = grid_to_latlon(station.grid) if station and station.grid else None
    licence = rpr.licence(station) if mode == 'rpr' else None
    for peer in peers:
        if from_listing(peer):
            peer['kind'] = 'mail'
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
        if from_listing(peer) and service(peer) != 'RadioPost' and not peer.get('inactive_since'):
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


def refresh(names=modes.KNOWN, *, winlink=False, spots=False, csv_path=None):
    """Bring the named modes' lists up to date and say what moved, one line a mode."""
    names = [name for name in names if name != 'ohf2800']
    if not names:
        return ['OHF 2800 has no public gateway list. Give a call and --dial HZ.']
    station = config.load(operator.station_file()).station if operator.station_file().is_file() else None
    now = datetime.now(timezone.utc)
    if csv_path:
        # winlink.org has no service codes, so it cannot name these.
        names = [name for name in names if name not in CODES]
    asked = [str(csv_path)] if csv_path else [RADAR, WINLINK] if winlink else [RADAR]
    replies, failed, downloaded, lines, updated = {}, {}, {}, [], 0
    if csv_path:
        replies[str(csv_path)] = csv_path.read_text(encoding='utf-8-sig'), None

    def extra(name, file, get, read, keep=None):
        """What a source that only adds to the lists has, or None and why."""
        try:
            text, when = download(file, get, read, keep)
            found = read(text)
        except (ValueError, OSError, HTTPException) as error:
            failed[name] = reason(error)
            return None
        downloaded[name] = when
        return found
    post = (extra(RADIOPOST, 'radiopost-directory.json', get_radiopost, from_radiopost)
            if names and not csv_path else None)
    boards = (extra(HUBS, 'tprfn-hubs.html', get_hubs, from_hubs, HUBS_CACHE_S)
              if {'vara', 'ardop'} & set(names) and not csv_path else None)
    heard, own_boards = from_own_chat() if names and not csv_path else ([], set())
    if spots and 'vara' in names and not csv_path:
        heard += extra(SPOTS, 'pskreporter-chat.xml', get_spots, from_spots) or []
    for mode in names:
        sources, times, notes = {}, [], []
        feeds = [RADAR] if mode in CODES else asked
        for name in feeds:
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
        if post and post.get(mode):
            sources = {RADIOPOST: post[mode], **sources}
            times.append(downloaded[RADIOPOST])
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
        found = combine(mode, {name: [row for row in rows if name == RADIOPOST or not other(row)]
                               for name, rows in sources.items()})
        # A list half the size of the saved one is a partial reply sooner than
        # half the stations closing, so it adds and corrects but retires nothing.
        partial = len(before) >= 20 and len(found) * 2 < len(before)
        peers, said = merge(mode, saved['peers'], found, now=now.isoformat(timespec='seconds'),
                            complete=all(name in sources for name in feeds) and not partial,
                            post_complete=post is not None)
        for peer in peers:
            if from_listing(peer) and RADIOPOST not in peer.get('sources', ()) and (code := other(peer)):
                peer['service_code'] = code
                if not peer.get('inactive_since'):
                    peer['inactive_since'] = now.isoformat(timespec='seconds')
                    said['gone'].append(peer['call'])
        if boards and mode in ('vara', 'ardop'):
            mark_boards(peers, boards)
        if mode in ('vara', 'pactor') or any(its == mode for its, _ in heard):
            peers = merge_chat(peers, [one for its, one in heard if its == mode], own_boards, now)
        describe(mode, peers, station)
        saved.pop('copied_from', None)
        saved.update(peers=peers, retrieved_utc=min(times).isoformat(timespec='seconds'), source=', '.join(sources))
        if station:
            saved.update(station=f'{station.mycall} {station.grid}', local_grid=station.grid)
        operator.write_roster(target, saved)
        export(mode, peers)
        updated += 1
        if summary := services(peers):
            notes.append(summary)
        notes = ['a short reply, so no station was marked gone'] * partial + notes
        lines.append(f'{mode.upper():7} {sum(not peer.get("inactive_since") for peer in peers)} active channels: '
                     + ', '.join(f'{len(said[what])} {what}{calls(said[what])}'
                                 for what in ('added', 'changed', 'gone'))
                     + ''.join(f'; {note}' for note in notes))
    for name, why in failed.items():
        lines.append(f'{name} did not give a list ({why}).'
                     + (' No station was marked gone.' if updated and name in asked else ''))
    if not updated:
        raise ValueError('Nothing was refreshed; the saved lists are unchanged.\n' + '\n'.join(lines))
    return lines + [f'From {name}' + (f', downloaded {when:%Y-%m-%d %H:%M} UTC.' if when else '.')
                    for name, when in downloaded.items()]
