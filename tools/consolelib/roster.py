# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""FIND A HOST: the channels this station has worked, and which one an arm means.

The roster is data on disk, one `peers.json` per mode: channel, band, centre and
dial, advertised hours, the spacing rule the mode has found works, and the codec
gain that worked on each band by day and by night. A dial is always its centre
minus `core.band.DIAL_OFFSET_HZ`, so a roster that says otherwise is refused
rather than tuned to.
"""
from __future__ import annotations

import json
import math
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from hfmodem.core import config
from hfmodem.core.locator import GRID
from hfmodem.core.band import DIAL_OFFSET_HZ

HOURS = re.compile(r'(\d{1,2})\s*-\s*(\d{1,2})')


def distance_km(peer):
    """One unit for ordering; zero is a real distance, missing is not."""
    for field, scale in (('distance_km', 1), ('distance_mi', 1.609344)):
        try:
            value = float(peer[field]) * scale
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0:
            return value
    return float('inf')


def geography(args):
    return any(getattr(args, field, None) is not None for field in
               ('prefer', 'from_grid', 'min_distance_km', 'max_distance_km'))


def selection(args):
    """Keep the selection request in the campaign record as well as its preview."""
    return {field: getattr(args, field, None) for field in
            ('only', 'prefer', 'from_grid', 'min_distance_km', 'max_distance_km', 'pactor')}


def distance_label(peer, args):
    if not geography(args):
        return ''
    distance = distance_km(peer)
    return f'  {distance:.0f} km' if math.isfinite(distance) else '  distance unknown'


def preference(peer, args):
    """Preferred distance tier first, then other known distances, then unknown."""
    distance = distance_km(peer)
    if not math.isfinite(distance):
        return (2, distance)
    tier = 'near' if distance < 1000 else 'far' if distance < 4000 else 'dx'
    return (0 if tier == args.prefer else 1, distance)


def locate(listing, args):
    """Recompute from grids when available; never rewrite the saved roster."""
    from hfcapture import distance_km as great_circle, grid_to_latlon
    from . import rigsource

    minimum, maximum = (getattr(args, key, None) for key in
                        ('min_distance_km', 'max_distance_km'))
    for value in (minimum, maximum):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError('Distance bounds must be finite, nonnegative kilometres.')
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError('--min-distance-km must not exceed --max-distance-km.')
    if getattr(args, 'prefer', None) and getattr(args, 'order', 'roster') == 'random':
        raise ValueError('--prefer cannot be combined with --order random.')
    config = rigsource.station_config() if not getattr(args, 'from_grid', None) else None
    origin = getattr(args, 'from_grid', None) or (config.station.grid if config else '')
    if not origin or not GRID.fullmatch(origin):
        raise ValueError('Distance selection needs a valid station grid or --from-grid GRID.')
    home = grid_to_latlon(origin)
    # Saved distances only apply when their recorded origin agrees with this one.
    saved_origin = listing.get('local_grid') or (listing.get('station') or '').split()[-1:]
    if isinstance(saved_origin, list):
        saved_origin = saved_origin[0] if saved_origin else ''
    result = []
    for original in listing['peers']:
        peer = dict(original)
        grid = peer.get('grid', '')
        if isinstance(grid, str) and GRID.fullmatch(grid):
            peer['distance_km'] = great_circle(home, grid_to_latlon(grid))
            peer.pop('distance_mi', None)
        elif saved_origin.upper() != origin.upper():
            peer.pop('distance_km', None)
            peer.pop('distance_mi', None)
        result.append(peer)
    return result, origin


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def advertised_levels(peer):
    for field in ('advertised_mode', 'advertised', 'advertised_pactor_levels'):
        value = peer.get(field)
        if isinstance(value, str):
            match = re.fullmatch(r'\s*Pactor\s*([1-4](?:\s*,\s*[1-4])*)\s*', value, re.I)
            if match:
                return sorted({int(part) for part in match[1].split(',')})
        elif (isinstance(value, list) and value
              and all(type(part) is int and 1 <= part <= 4 for part in value)):
            return sorted(set(value))
    return None


def retrieved_utc(name):
    from . import operator
    return operator.read_roster(operator.roster_file(name)).get('retrieved_utc')


def load(mode):
    listing = read_json(mode.roster) if mode.roster.is_file() else {'peers': []}
    if mode.name == 'pactor':
        for peer in listing['peers']:
            peer['pactor_levels'] = advertised_levels(peer)
    return listing


def peers(mode):
    return load(mode)['peers']


def spacing(mode):
    """How long this mode has found it needs between calls at one gateway.

    A roster taken straight off the gateway listing has no such figure, and a
    mode without one reports the gap and leaves the weighing to the operator.
    """
    return load(mode).get('spacing')


def compiled_utc(mode):
    """When this roster was taken off the gateway listing, however it spells it."""
    listing = load(mode)
    return listing.get('compiled_utc') or listing.get('retrieved_utc')


def rank(mode, peer, args):
    """How well one channel fits this arm, for a mode whose channels are not alike.

    A PACTOR channel is a frequency and nothing else, so every one of them fits
    equally and this is 0. A VARA channel also carries the bandwidth it is
    listed at, an arm asks for one, and a station listed at both is wanted at the
    one it advertises exactly -- which is a rank rather than a filter. None means
    this channel is not one the arm may use at all.
    """
    if mode.channel_rank is None or args is None:
        return 0
    return mode.channel_rank(peer, args)


def peer_for(mode, name, band, args=None):
    """One channel, named by call or by full ID, on a band or on the only band it has."""
    if mode.name in ('ohf2800', 'modem73') and getattr(args, 'dial', None) is not None:
        from .gateways import direct
        return direct(name, args.dial, args.bw, band, mode=mode.name)
    listed = peers(mode)
    if name.lower() == 'last':
        from . import logbook
        history = logbook.records(mode)
        if not history:
            raise ValueError(f'No previous {mode.name} channel in the arm history.')
        previous = history[0]
        matches = [p for p in listed if same_channel(p, previous)]
        if len(matches) != 1:
            raise ValueError('Last channel is missing or ambiguous in the current roster.')
        previous_peer = matches[0]
        if band is not None and band != previous_peer['band_m']:
            raise ValueError('--band differs from the last channel.')
        name = previous_peer['id']
        if args is not None and hasattr(args, 'bw') and args.bw is None:
            args.bw = (previous.get('adjustments') or {}).get('bw_hz', previous_peer.get('bw_hz'))
    if not listed:
        raise ValueError(nothing(mode))
    wanted = name.upper()
    ranked = [(fit, p) for p in listed if wanted in (p['id'].upper(), p['call'].upper())
              and (band is None or p['band_m'] == band)
              and (fit := rank(mode, p, args)) is not None]
    # These arms carry mail, so a call means its gateway before its chat station.
    ranked = [(fit, p) for fit, p in ranked if p.get('kind') != 'chat'] or ranked
    # A call means the channels it has now; a full ID still names one that is gone.
    ranked = [(fit, p) for fit, p in ranked if not p.get('inactive_since')] or ranked
    if system := getattr(args, 'mail', None):
        from .gateways import systems
        ranked = [(fit, p) for fit, p in ranked if system in systems(p)] or ranked
    best = min((fit for fit, _ in ranked), default=None)
    matches = [p for fit, p in ranked if fit == best]
    if len(matches) != 1:
        raise ValueError(f'Name one channel: {name!r} on {band or "any band"} matches '
                         f'{len(matches)}. Run `console {mode.name} peers` and use a full '
                         f'ID such as {listed[0]["id"]}.')
    peer = matches[0]
    if args is not None and hasattr(args, 'bw') and args.bw is None and mode.name == 'vara':
        args.bw = peer['bw_hz']
    if peer['dial_hz'] != peer['centre_hz'] - DIAL_OFFSET_HZ:
        raise ValueError(f'{peer["id"]} has a dial that is not its centre minus '
                         f'{DIAL_OFFSET_HZ} Hz.')
    return peer


def gain_hint(mode, band_m, now):
    """What the codec gain has read on this band at this hour. A reading, not a setting."""
    night = not 12 <= now.hour < 23
    points = load(mode).get('codec_gain_working_points') or {}
    return points.get(f'{band_m}-{"night" if night else "day"}')


def hours_open(advertised, hour):
    """The roster's "HH-HH" UTC window, inclusive and possibly wrapping midnight.

    Unreadable hours read as open and say so: a channel is never dropped in
    silence over a string nobody could parse.
    """
    match = HOURS.fullmatch(advertised.strip()) if isinstance(advertised, str) else None
    if not match or any(not 0 <= int(part) <= 23 for part in match.groups()):
        return True, f'unreadable advertised hours {advertised!r}; treated as open'
    start, end = (int(part) for part in match.groups())
    return (start <= hour <= end if start <= end else hour >= start or hour <= end), None


#: `channels` sorts on nothing but the key for these, so a pass interleaves both
#: bands and modes. `reshuffle` says why that is right rather than merely cheap.
CROSSES_BANDS = ('random',)

ORDERS = {
    'roster': None,
    # A channel whose distance the roster never recorded goes last, not first.
    'distance': distance_km,
    'activity': lambda peer: (-peer.get('activity_count_24h', 0),
                              peer.get('latest_activity_utc') or ''),
    # The one order that crosses bands; `channels` drops the band from its key.
    'random': lambda peer: random.random(),  # noqa: ARG005
}


def licensed(name, cfg):
    """Whether this station's profile allows a mode's whole emission, for each channel asked.

    The listing is worldwide, and the launcher refuses such a channel in a way
    that ends a campaign.
    """
    from hfmodem.core.occupied import keyed_hz
    from hfmodem.core.regulatory import Emission, NotPermitted
    if cfg is None or cfg.station.regulatory == 'unregulated':
        return lambda peer: True

    def permitted(peer):
        low, high = keyed_hz(name, '' if name == 'pactor' else str(peer.get('bw_hz', '')))
        try:
            cfg.profile.check(Emission(peer['dial_hz'], low, high, power_w=cfg.declared_power_w),
                              control=cfg.control)
        except NotPermitted:
            return False
        return True
    return permitted


def channels(mode, bands, now, skip=(), limit=0, order='roster', args=None):
    """The channels a campaign may call this hour, in the order it should scan them.

    Filtered by band, by the operator's --skip, and by the hours each channel
    advertises; ordered within a band as the roster lists them, by distance, or by
    how lately the channel was seen.

    BANDS ARE NOT INTERLEAVED, except under an order in `CROSSES_BANDS`. A
    retune inside a band is nearly free and the scan finishes one band before it
    starts the next, in the order the bands were named -- which keeps each band's
    arms together for a pass that is reading one. A pass drawing at random wants
    the opposite, and `reshuffle` says why.
    """
    if order not in ORDERS:
        raise ValueError(f'Unknown order {order!r}; choose {", ".join(ORDERS)}.')
    dropped = {name.upper() for name in skip}
    wanted = {name.upper() for name in getattr(args, 'only', ())}
    chosen, notes = [], []
    listing = load(mode)
    candidates = listing['peers']
    geographic = geography(args)
    minimum = getattr(args, 'min_distance_km', None)
    maximum = getattr(args, 'max_distance_km', None)
    if geographic:
        candidates, origin = locate(listing, args)
        notes.append(f'Distances from {origin}; near <1000 km, far 1000–4000 km, '
                     'dx >=4000 km.')
        if getattr(args, 'prefer', None):
            notes.append(f'Prefer {args.prefer}: that group first, nearest first within '
                         'each group; other known distances follow, unknown last.')
        if minimum is not None or maximum is not None:
            notes.append(f'Distance bounds: {minimum if minimum is not None else 0:g} to '
                         f'{str(maximum) if maximum is not None else "unbounded"} km.')
    unknown = 0
    allowed = getattr(args, 'pactor', None) if mode.name == 'pactor' else None
    generation_dropped = 0
    from . import mailsystem, operator
    passed = {}
    path = operator.station_file()
    permitted, barred = licensed(mode.name, config.load(path) if path.is_file() else None), 0
    for peer in candidates:
        if wanted and not wanted & {peer['call'].upper(), peer['id'].upper()}:
            continue
        if (peer.get('inactive_since') or peer.get('kind') == 'chat') and peer['id'].upper() not in wanted:
            continue
        if peer['band_m'] not in set(bands):
            continue
        if dropped & {peer['call'].upper(), peer['id'].upper()}:
            continue
        if allowed:
            levels = peer['pactor_levels']
            if levels is None:
                notes.append(f'{peer["id"]}: advertised PACTOR generations unknown; kept.')
            elif not set(levels) & set(allowed):
                generation_dropped += 1
                continue
        if rank(mode, peer, args) is None:
            continue
        if not wanted and (why := mailsystem.left_out(peer, args)):
            passed[why] = passed.get(why, 0) + 1
            continue
        open_now, note = hours_open(peer.get('hours', ''), now.hour)
        if note:
            notes.append(f'{peer["id"]}: {note}')
        if not open_now:
            continue
        if not wanted and not permitted(peer):
            barred += 1
            continue
        distance = distance_km(peer)
        if geographic and not math.isfinite(distance):
            unknown += 1
        if minimum is not None or maximum is not None:
            if (not math.isfinite(distance) or
                    (minimum is not None and distance < minimum) or
                    (maximum is not None and distance > maximum)):
                continue
        chosen.append(peer)
    if allowed:
        notes.append(f'--pactor {",".join(map(str, allowed))}: dropped '
                     f'{generation_dropped} channel(s) with no advertised allowed generation.')
    if barred:
        notes.append(f'{barred} channel(s) are outside the station\'s licence segments; '
                     'name one with --only to include it.')
    notes += [f'{count} channel(s) left out: {why}.' for why, count in passed.items()]
    within = ORDERS[order]
    place = {band: index for index, band in enumerate(bands)}
    chosen.sort(key=within if order in CROSSES_BANDS else
                (lambda peer: (place[peer['band_m']], within(peer) if within else 0)))
    if getattr(args, 'prefer', None):
        chosen.sort(key=lambda peer: (place[peer['band_m']], preference(peer, args)))
        for band in dict.fromkeys(bands):
            on_band = [peer for peer in chosen if peer['band_m'] == band]
            if on_band and not any(preference(peer, args)[0] == 0 for peer in on_band):
                notes.append(f'{band} m: no eligible {args.prefer} stations with known '
                             'distance; falling back to the other stations. '
                             'Use distance bounds to exclude that fallback.')
    if unknown:
        notes.append(f'{unknown} eligible channel(s) have unknown distance; '
                     + ('excluded by distance bounds.' if minimum is not None or maximum is not None
                        else 'placed last by --prefer.' if getattr(args, 'prefer', None)
                        else 'kept in the requested order.'))
    return (chosen[:limit] if limit else chosen), notes


def reshuffle(calls, bands):
    """Draw the calling order again, across the bands and inside each mode block.

    A station called at the same place in every pass meets the same point in the
    propagation curve and the same elapsed time since the campaign started every
    time, and that is a bias the order itself put there, so a random campaign
    draws afresh each cycle rather than reusing one shuffle.

    THE DRAW CROSSES BANDS AND MODES, and must, for the same reason. A pass that
    finishes 40 m before it starts 80 m gives every 40 m arm the first half of the
    session and every 80 m arm the second, which confounds the band with the hour
    exactly as a fixed order confounds the station with it. Grouping by mode
    confounds the mode with it the same way. A band hop costs what a within-band
    hop costs -- `RETUNE_S`, two seconds -- because the station's tuner recalls a
    stored match on its own; a mode hop costs a rigctld stop or start, spent rather
    than leave the mode confounded with the hour.

    A channel still keeps its own arms together, in the order the line asked for
    them, because that is what `campaign.preview` promises a reader. What is
    drawn is where each channel falls in the pass, and nothing else.
    """
    at_channel = {}
    for call in calls:
        at_channel.setdefault(call.peer['id'], []).append(call)
    drawn = list(at_channel.values())
    random.shuffle(drawn)
    return [call for arms in drawn for call in arms]


def offset(peer):
    """A channel called off its listing says so wherever its listed centre is printed."""
    return f' {peer["offset_hz"]:+d} Hz' if peer.get('offset_hz') else ''


def peer_arguments(parser):
    parser.add_argument('--band', type=int, metavar='N', help='band in metres')
    parser.add_argument('--level', help='advertised P1–P4 for PACTOR; bandwidth in Hz for other modes')
    parser.add_argument('--open-now', action='store_true', help='channels open at the current UTC hour')
    parser.add_argument('--near', type=float, metavar='MILES', help='within this distance of the station grid')
    parser.add_argument('--auto-ok', action='store_true', help='whole mode emission, with drift, within a Part 97.221 automatic segment')
    parser.add_argument('--all', action='store_true', help='include the stations no source lists any more')
    parser.add_argument('--refresh', action='store_true',
                        help='first bring this list up to date, as `console peers refresh MODE`')
    parser.add_argument('--best', nargs='?', const=5, type=int, metavar='N', help='show only the top N channels (default 5)')


def same_channel(peer, record):
    saved = record.get('peer') or {}
    # Frequency identity matters: a reused ID must not inherit another channel's record.
    if ((record.get('call') or '').upper(), record.get('centre_hz')) != (peer['call'].upper(), peer['centre_hz']):
        return False
    width = saved.get('bw_hz')
    return width is None or width == peer.get('bw_hz')


def mail_result(record, receipts):
    """Prefer completed mail transfers to the link verdict; receipts upgrade delivery."""
    from logbook_view import link
    from hfmodem.core.capture_identity import associated_transcripts
    from . import operator

    mids = {r['mid'] for r in receipts if r.get('arm') == record.get('arm') and r.get('mid')}
    if not record.get('directory'):
        return None
    provenance = Path(record['directory']) / 'provenance.json'
    accepted = set()
    sent, received = set(), set()
    try:
        for path in associated_transcripts(operator.data_root(), provenance, record):
            text = path.read_text(encoding='utf-8', errors='replace')
            # B2F status 'sent' only means body queued. The logbook parser
            # requires acceptance followed by the peer's next protocol turn.
            evidence = link.mail(text)
            sent.update(evidence['sent'])
            received.update(evidence['received'])
            accepted.update(re.findall(r'\bmail: (?:prepared|transmitted) (\w{12}) — accepted(?: and held by peer)? FS ', text))
    except (OSError, ValueError):
        return None
    delivered = mids & (accepted | sent)
    parts = []
    if delivered:
        parts.append('delivered ' + ', '.join(sorted(delivered)))
    if sent - delivered:
        parts.append('sent ' + ', '.join(sorted(sent - delivered)))
    if received:
        parts.append(f'received {len(received)}')
    return '; '.join(parts) or None


def channel_history(peer, records, receipts=()):
    from logbook_view import link
    matching = [r for r in records if same_channel(peer, r)]
    matching.sort(key=lambda r: r['started_utc'], reverse=True)
    rank = 3 if not matching else 2
    for record in matching:
        verdict = record.get('verdict') or {}
        reached = verdict.get('reached') or []
        if verdict.get('connected') or 'connect' in reached or 'connected' in reached:
            rank = min(rank, 1)
        moved = bool(record.get('sent'))
        path = Path(record.get('directory') or '') / 'arm.log'
        if path.is_file():
            evidence = link.mail(path.read_text(encoding='utf-8', errors='replace'))
            moved = moved or bool(evidence['sent'] or evidence['received'])
        if moved:
            rank = 0
    latest = matching[0] if matching else {}
    verdict = latest.get('verdict') or {}
    result = mail_result(latest, receipts) or verdict.get('line', 'running' if matching else 'never called')
    return rank, result, latest.get('started_utc', '')


def automatic_ok(mode, peer):
    from hfmodem.core.occupied import occupied_hz
    from hfmodem.core.regulatory import Emission
    from hfmodem.core.regulatory.part97 import AUTOMATIC_SEGMENTS
    # A listing's P-level is an advertisement, not a ceiling on our waveform.
    # Use the mode's unpinned bounds unless the channel carries a bandwidth.
    low, high = occupied_hz(mode.name, str(peer.get('bw_hz', '')))
    span = Emission(peer['dial_hz'] + peer.get('offset_hz', 0), low, high).span
    return any(segment.contains(*span) for segment in AUTOMATIC_SEGMENTS)


def selected_peers(mode, args, *, now=None, history=None):
    from . import logbook, operator
    now = now or datetime.now(timezone.utc)
    listing = load(mode)
    try:
        candidates, _ = locate(listing, args)
    except ValueError:
        if getattr(args, 'near', None) is not None:
            raise
        candidates = [dict(p) for p in listing['peers']]
        for peer in candidates:
            peer.pop('distance_km', None)
            peer.pop('distance_mi', None)
    near = getattr(args, 'near', None)
    if near is not None and (not math.isfinite(near) or near < 0):
        raise ValueError('--near must be finite, nonnegative miles.')
    best = getattr(args, 'best', None)
    if best is not None and best < 1:
        raise ValueError('--best must be positive.')
    level = getattr(args, 'level', None)
    if level:
        level = level.lower().removeprefix('p' if mode.name == 'pactor' else 'bw')
        if not level.isdigit() or (mode.name == 'pactor' and int(level) not in range(1, 5)):
            raise ValueError('Use P1–P4 for PACTOR or bandwidth in Hz for other modes.')
        level = int(level)
    records = logbook.records(mode) if history is None else history
    try:
        receipts = read_json(operator.data_root() / 'working' / 'winlink-delivered.json')
    except (OSError, ValueError):
        receipts = []
    selected = []
    for peer in candidates:
        if peer.get('inactive_since') and not getattr(args, 'all', False):
            continue
        if getattr(args, 'band', None) is not None and peer['band_m'] != args.band:
            continue
        if level and (level not in (advertised_levels(peer) or []) if mode.name == 'pactor'
                      else peer.get('bw_hz') != level):
            continue
        if getattr(args, 'open_now', False) and not hours_open(peer.get('hours', ''), now.hour)[0]:
            continue
        if near is not None and distance_km(peer) / 1.609344 > near:
            continue
        if getattr(args, 'auto_ok', False) and not automatic_ok(mode, peer):
            continue
        peer['history_rank'], peer['our_last_result'], peer['our_last_date'] = channel_history(peer, records, receipts)
        selected.append(peer)
    selected.sort(key=lambda p: (p['history_rank'], distance_km(p), p['id']))
    return selected[:best] if best else selected


def nothing(mode):
    if mode.name == 'modem73':
        return 'No MODEM73 peers saved. Use console modem73 fly CALL --dial HZ.'
    if mode.name == 'ohf2800':
        return 'No OHF 2800 peers saved. Use console ohf2800 fly CALL --dial HZ.'
    return f'No {mode.name} peers in {mode.roster}. Fetch the stations on the air now: console peers refresh'


def ago(then, now):
    """How long since an ISO time, in the one unit that says it."""
    try:
        then = datetime.fromisoformat(then)
    except (TypeError, ValueError):
        return '?'
    seconds = max(0, (now - then.replace(tzinfo=then.tzinfo or timezone.utc)).total_seconds())
    return (f'{seconds / 60:.0f} min' if seconds < 5400 else f'{seconds / 3600:.0f} h' if seconds < 172800
            else f'{seconds / 86400:.0f} days')


def provenance(mode, now=None):
    """Where a mode's list is, where it came from, and how old it is."""
    from .gateways import services
    now = now or datetime.now(timezone.utc)
    listing = load(mode)
    if not listing['peers']:
        return nothing(mode)
    gone = sum(bool(peer.get('inactive_since')) for peer in listing['peers'])
    when = listing.get('retrieved_utc') or listing.get('compiled_utc')
    said = (f'{mode.name}: {len(listing["peers"]) - gone} active'
            + (f', {gone} inactive' if gone else '')
            + f', from {listing.get("source") or "a saved list"}, '
            + (f'{ago(when, now)} old' if when else 'of unknown age') + f': {mode.roster}')
    if summary := services(listing['peers']):
        said += '\n  ' + summary
    if listing.get('copied_from'):
        said += f'\n  copied from {listing["copied_from"]}'
    return said


def burst_known():
    from hfmodem.besra.burst.known import Known
    from . import operator
    return Known.for_station(operator.data_root(), arms=operator.mode_root('ardop') / 'arms')


def spell_peers(mode, args=None):
    from types import SimpleNamespace
    from .gateways import service
    now = datetime.now(timezone.utc)
    ardop = mode.name == 'ardop'
    seen = burst_known().stations() if ardop else {}
    yield provenance(mode, now)
    if not peers(mode):
        return
    yield ('Channel ID\tBand\tDial Hz\tLevels / BW\tHours UTC\tMiles\tKind\tReported\tLast result\tDate'
           + '\tLast Burst link' * ardop)
    for peer in selected_peers(mode, args or SimpleNamespace()):
        levels = advertised_levels(peer) if mode.name == 'pactor' else None
        level = ','.join(f'P{n}' for n in levels) if levels else str(peer.get('bw_hz', '?'))
        distance = distance_km(peer) / 1.609344
        miles = f'{distance:.0f}' if math.isfinite(distance) else '?'
        kind = ', '.join(filter(None, (service(peer) or peer.get('kind', 'mail'),
                                       peer.get('bbs') and f'BBS {peer["bbs"]}')))
        if peer.get('scan_s'):
            kind += f', scan {peer["scan_s"]} s'
        reported = f'{ago(peer["reported_utc"], now)} ago' if peer.get('reported_utc') else '?'
        yield (f'{peer["id"]}\t{peer["band_m"]}\t{peer["dial_hz"]}\t{level}\t'
               f'{peer.get("hours", "?")}\t{miles}\t{kind}\t{reported}\t{peer["our_last_result"]}\t{peer["our_last_date"]}'
               + (f'\t{seen.get(peer["call"].upper().removesuffix("-0"), "-")[:10]}' if ardop else ''))
        if peer.get('inactive_since'):
            yield f'  inactive: no source lists it since {peer["inactive_since"][:10]}'
        if peer.get('offset_hz'):
            yield f'  centre {peer["centre_hz"]}{offset(peer)}; listed dial {peer["dial_hz"]}'
        if peer.get('warning'):
            yield f'  warning: {peer["warning"]}'
