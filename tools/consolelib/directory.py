# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which stations can be called, on what, and how lately each was there.

It reads the station lists `console peers refresh` keeps, what this station heard
since, and the stations it has talked to. It asks no site for anything. `known(call)` is the one lookup behind every command that calls a
station by name; `stations()` is every channel, the most worth trying first.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math

from hfmodem.contact.chat_channels import MODES
from hfmodem.contact.peer import Book
from hfmodem.core.band import DIAL_OFFSET_HZ

from . import gateways, modes, operator, roster
from .gateways import ACTIVE, BANDS, OWN, base

#: The bands a call can be ranked on; 60 m has its own channels and rules.
ORDER = [band for band in BANDS if band != 60]
RANKED = list(BANDS)
#: The dials most hubs of the packet forwarding network share.
SHARED_HZ = (3_596_000, 7_103_200, 10_147_000, 14_106_500)
MILE_KM = 1.609344
#: A report older than this says little about who is there now.
FRESH = timedelta(hours=48)


def likely_band(miles, now, longitude):
    """The band a path this long usually wants: a rule of thumb by daylight here, not a forecast."""
    day = 7 <= (now.hour + now.minute / 60 + longitude / 15) % 24 < 17
    return (40 if miles < 500 else 20) if day else (80 if miles < 500 else 40)


def stations(*, now=None, band=None, mode=None):
    """Every channel in the lists, the most worth trying first.

    Each is its list entry (`call`, `band_m`, `dial_hz`, `bw_hz` or None, `grid`,
    `sources`, `reported_utc`) with these added or filled in:

    `mode`      a name in `contact.chat_channels.MODES`
    `kind`      mail (a Winlink gateway), chat, or what the operator wrote
    `bbs`       the callsign its BBS answers to, or None
    `miles`     infinite where the grid is not known
    `talked_utc` when this station last talked with it there, or None
    `named_utc`  when the operator last gave this mode and frequency for it, or None
    `dialect`   what it was found to speak, a name in `contact.peer.DIALECTS`, or ''
    `warnings`  why it may not answer, or may not be yours to call; never a refusal
    """
    from hfcapture import grid_to_latlon
    from hfmodem.core import config
    now = now or datetime.now(timezone.utc)
    path = operator.station_file()
    cfg = config.load(path) if path.is_file() else None
    longitude = grid_to_latlon(cfg.station.grid)[1] if cfg and cfg.station.grid else 0
    found, talked = [], book()
    heard, boards = gateways.from_own_chat(since=now - ACTIVE)
    for name in MODES if mode is None else (mode,):
        permitted = roster.licensed(name, cfg)
        listed = gateways.merge_chat(roster.peers(modes.resolve(name)) if name in modes.KNOWN else [],
                                     [one for carried, one in heard if carried == name], boards, now)
        listed = with_ways(name, listed, talked)
        gateways.describe(name, listed, cfg.station if cfg else None)
        for peer in listed:
            if peer.get('service_code') or peer['band_m'] not in (RANKED if peer.get('kind') == 'talked' else ORDER) or \
                    band not in (None, peer['band_m']):
                continue
            miles, warnings = roster.distance_km(peer) / MILE_KM, []
            if not permitted(peer):
                warnings.append("outside your licence's segments")
            if not roster.hours_open(peer.get('hours') or '00-23', now.hour)[0]:
                warnings.append(f'outside its listed hours, {peer["hours"]} UTC')
            if gone := peer.get('inactive_since'):
                warnings.append(f'no source lists it since {gone[:10]}')
            try:
                stale = now - datetime.fromisoformat(peer['reported_utc']) > FRESH
            except (KeyError, TypeError, ValueError):
                stale = True
            # Each band away from the likely one counts as that distance over again.
            reach = miles * (1 + abs(RANKED.index(peer['band_m']) - RANKED.index(likely_band(miles, now, longitude))))
            found.append((
                (bool(gone), len(warnings), stale, reach, peer['dial_hz'] not in SHARED_HZ, list(MODES).index(name),
                 peer['dial_hz']),
                dict(peer, mode=name, kind=peer.get('kind') or 'mail', bbs=peer.get('bbs'), bw_hz=peer.get('bw_hz'),
                     miles=miles, warnings=warnings, talked_utc=peer.get('talked_utc'),
                     named_utc=peer.get('named_utc'),
                     dialect=talked.get(peer.get('bbs') or peer['call']).dialect)))
    return [one for _, one in sorted(found, key=lambda pair: pair[0])]


def book():
    """The stations talked to and what each was found to read; chat sessions write it."""
    return Book(operator.mode_root('vara-chat') / 'stations.json')


def with_ways(mode, peers, talked):
    """`peers` with the channels this station has talked on, listed or not."""
    peers = [dict(peer) for peer in peers]
    held = {(call, peer['dial_hz']): peer for peer in peers for call in (peer.get('bbs'), peer['call']) if call}
    for call, station in talked.stations.items():
        for way in station.ways:
            band = gateways.band_for(way['dial_hz'] + DIAL_OFFSET_HZ)
            if way['mode'] != mode or band is None:
                continue
            peer = held.get((call, way['dial_hz']))
            if peer is None:
                peer = dict(id=f'{call}-{way["dial_hz"]}-talk', call=call, kind='talked', band_m=band,
                            dial_hz=way['dial_hz'], centre_hz=way['dial_hz'] + DIAL_OFFSET_HZ,
                            bw_hz=way.get('bandwidth_hz'), grid=station.grid, sources=[OWN], reported_utc=way.get('utc'))
                peers.append(peer)
            peer['talked_utc'], peer['named_utc'] = way.get('utc'), way.get('named_utc')
    return peers


def known(call, **where):
    """The channels of one station, the best to call first; empty if no list has it.
    Those it was last talked to on, or the operator last named, come first, newest first.

    `call` is the station's own callsign or its BBS's. One without an SSID also
    finds the station's other SSIDs, after any exact match. `where` is what
    `stations` takes.
    """
    call = call.upper()
    found = [one for one in stations(**where) if base(call) in (base(one['call']), base(one['bbs'] or ''))]
    exact = [one for one in found if call in (one['call'].upper(), (one['bbs'] or '').upper())]
    exact.sort(key=lambda one: max(one['talked_utc'] or '', one['named_utc'] or ''), reverse=True)
    return exact + [one for one in found if one not in exact] if call == base(call) else exact


def bandwidth(one):
    return f'{one["mode"].upper()} {one["bw_hz"] or ""}'.rstrip()


def miles(one):
    return f'{one["miles"]:.0f}' if math.isfinite(one['miles']) else '?'
