# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console wspr monitor --hop` and `console wspr send --hop`: another band for each slot."""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone

from hfmodem.core import config, timecheck
from hfmodem.core.locator import GRID, distance_km, grid_to_latlon
from hfmodem.harrier import hopping
from hfmodem.harrier import station_runtime as air
from hfmodem.harrier.slot import WSPR

#: From here on a station counts as far.
FAR_KM = 3000
#: What it takes to open the station, before the first slot can begin.
OPENING_S = 20
PARTS = ('hop', 'hop_order', 'minutes', 'pskreporter', 'wsprnet')


def named(asked, every):
    return tuple(every) if not asked or 'all' in asked else tuple(b for b in every if b in asked)


def listed(which):
    return ', '.join(map(str, which)) + ' m' if which else 'no band'


def chosen(args, cfg, watts):
    """The dial of each band to listen on, and the bands to send on."""
    listen = named(args.hop, hopping.SCHEDULE)
    dials = {band: air.dial_for(WSPR, band, cfg, watts) for band in listen}
    if watts is None:
        return dials, ()
    if 'all' in args.hop and not args.tx:
        raise ValueError('Say which bands to send on: --tx BAND ..., or --tx all.')
    asked = args.tx or args.hop
    if outside := [b for b in asked if b != 'all' and b not in listen]:
        raise ValueError(f'--tx {" ".join(map(str, outside))}: not among the bands of --hop, {listed(listen)}.')
    send, refused = [], {}
    for band in named(asked, listen):
        if why := air.refusal(WSPR, dials[band], 1500, cfg, watts) or air.too_low(cfg, watts, dials[band]):
            refused[band] = why
        else:
            send.append(band)
    if refused and 'all' not in asked or not send:
        raise ValueError('; '.join(f'{band} m cannot be sent on: {why}' for band, why in refused.items()))
    for band, why in refused.items():
        print(f'{band} m is only listened to: {why}')
    return dials, tuple(send)


class Heard:
    """What was heard on each band, for the slots the schedule leaves free and for plans made afterwards."""

    def __init__(self, cfg, clock=time.time):
        from . import planner
        self.clock, self.grid, self.found = clock, cfg.station.grid if GRID.fullmatch(cfg.station.grid or '') else '', []
        self.home = grid_to_latlon(self.grid) if self.grid else None
        self.recent_s = planner.RECENT.total_seconds()
        self.before = planner.recent_reports(datetime.fromtimestamp(clock(), timezone.utc))

    def __call__(self, h):
        print(f'  {h.band_m or "?":>3} m  {air.spell(h)}', flush=True)
        self.found = [one for one in self.found if one.slot > h.slot - self.recent_s] + [h]

    def soundings(self):
        from . import sounding
        now = datetime.fromtimestamp(self.clock(), timezone.utc)
        return [sounding.Sounding(band, 'hear-wspr', now, we_heard=there) for band in hopping.SCHEDULE
                if (there := sounding.received(self.found, band, air))]

    def likely(self, at):
        """The bands that far stations were lately heard on, then the others by the sun."""
        far = {}
        for report in (*self.before, *(r for one in self.soundings() for r in one.reports())):
            if (self.home and report.place and 0 <= at - report.at.timestamp() < self.recent_s
                    and distance_km(self.home, report.place) >= FAR_KM):
                far.setdefault(report.band_m, set()).add(report.call)
        return hopping.likely(at, self.grid, {band: len(calls) for band, calls in far.items()})

    def file(self):
        from . import executor
        try:
            kept = executor.filed(self.soundings(), 'console wspr --hop', datetime.fromtimestamp(self.clock(), timezone.utc))
        except (OSError, ValueError) as error:
            print(f'  !! what was heard was not saved: {error}', flush=True)
        else:
            if kept:
                print(f'Plans made in the next three hours count this: {kept}', flush=True)


def planned(args, dials, send, heard, every=5):
    """The plan, the slot it begins in, and its lines for the screen."""
    first = math.ceil((time.time() + OPENING_S) / WSPR.slot_s)
    plan = hopping.Plan(tuple(dials), send, args.hop_order or 'with', every, heard.likely)
    print(f'WSPR on another band for each slot, {plan.order} the schedule' if plan.order != 'mixed' else
          'WSPR on another band for each slot: sends with the schedule, listens opposite it')
    print(f'  listens on {listed(plan.listen)}\n  sends on {listed(send)}')
    for slot, band, sends in plan.preview(first):
        print(f'  {datetime.fromtimestamp(slot * WSPR.slot_s, timezone.utc):%H:%M}  {band:3} m  '
              f'{"send" if sends else "listen"}')
    return plan, first


def send(args, cfg, path, *, prepare, messages, reports, fly):
    """`prepare`, `messages`, `reports` and `fly` are the console's own for a message sent on one dial."""
    if args.every < hopping.LEAST_EVERY:
        raise ValueError(f'--every is at least {hopping.LEAST_EVERY} with --hop')
    _, watts, hz = prepare(args, WSPR, cfg)
    dials, tx = chosen(args, cfg, watts)
    texts, heard = messages(args, WSPR, cfg, watts), Heard(cfg)
    plan, first = planned(args, dials, tx, heard, args.every)
    print(f'  {" / ".join(texts)}, {config.spell_power(watts)}, {hz:g} Hz audio\n'
          f'  at most one slot in {args.every}, '
          + (f'{args.times} transmissions' if args.times else 'until Ctrl-C')
          + f'\n  the antenna has to suit {"each of " if tx[1:] else ""}{listed(tx)}\n'
          f"  the radio's own time-out has to allow {WSPR.duration_s:.0f} s", flush=True)
    if args.dry_run:
        return 0

    def session(on):
        if not args.text:
            texts[:] = air.introductions(WSPR, on.call, cfg.station.grid, on.watts)
        heard.clock = on.clock
        with reports(args.pskreporter, cfg, to_wsprnet=args.wsprnet, clock=on.clock) as tell:
            hopping.run(on, plan, dials, texts, hz, first=first, times=args.times or 0, heard=taking(heard, tell))
    try:
        return fly(args, WSPR, cfg, path, session, dials[tx[0]], watts, hand_on=lambda found, stopped: False)
    finally:
        heard.file()


def monitor(args, unset, cfg, path, *, reports):
    """`unset` holds the monitor's options as they are when none is given."""
    from . import claim
    if other := [name for name, value in unset.items() if name not in PARTS and getattr(args, name) != value]:
        raise ValueError('--hop does not go with ' + ', '.join('--' + name.replace('_', '-') for name in other) + '.')
    dials, _ = chosen(args, cfg, None)
    heard = Heard(cfg)
    plan, first = planned(args, dials, (), heard)
    clock = air.Clock()
    clock.check(timecheck.SERVER)
    heard.clock = clock

    def session(on):
        until = on.clock() + args.minutes * 60 if args.minutes else math.inf
        with reports(args.pskreporter, cfg, to_wsprnet=args.wsprnet, clock=on.clock) as tell:
            hopping.run(on, plan, dials, [], 0, first=first, until=until, heard=taking(heard, tell))
    claim.release(path)
    try:
        return air.hear(cfg, path, WSPR, session, clock=clock, hand_on=lambda found, stopped: False)
    finally:
        heard.file()


def taking(*takers):
    def take(h):
        for taker in takers:
            taker(h)
    return take
