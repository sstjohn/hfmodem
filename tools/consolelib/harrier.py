# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console ft8` and `console wspr`: messages sent in their time slots from the station's radio."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import queue
import sys
import threading
from types import SimpleNamespace

from hfmodem.core import config, timecheck
from hfmodem.core.audio import AudioError, BurstInvalidated
from hfmodem.core.rig import RigError
from hfmodem.harrier import station_runtime as air
from hfmodem.harrier import terminal
from hfmodem.harrier.slot import MODES, WSPR, pack
from hfmodem.station.arbiter import Refused
from hfmodem.station import pskreporter
from hfmodem.shrike.pchat_unproto import parse
from hfmodem.station.overheard import pactor_spot
from hfmodem.station.pskreporter import Dialled, add_choice
from hfmodem.station.qsolog import QsoLog

from . import claim, operator, rtty


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('at least 1')
    return value


def watts(text):
    value = float(text)
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError(f'{text} W is not in (0, 100]')
    return value


def on_the_air(p):
    where = p.add_mutually_exclusive_group()
    where.add_argument('--band', type=int, metavar='M', help="tune to the mode's usual dial on this band")
    where.add_argument('--freq', type=float, metavar='KHZ', help='tune the USB dial here')
    p.add_argument('--offset', type=float, metavar='HZ',
                   help='audio frequency to send on (default: a random one in the usual range)')
    p.add_argument('--power', type=watts, metavar='W', help='set the rig to this power first')
    p.add_argument('--time-server', default=timecheck.SERVER, metavar='HOST',
                   help="checks this computer's clock before keying; `none` skips it (default %(default)s)")
    add_choice(p)


#: The monitors that hear stations PSKReporter has a name for the mode of.
REPORTED = ('ft8', 'wspr', 'pchat')


@contextlib.contextmanager
def offering(choice, cfg, *, make=None):
    """The reporter's `offer`, which does nothing when nothing is to be reported."""
    reporter = pskreporter.reporter(cfg, choice, make=make, say=lambda line: print(line, flush=True))
    if reporter is None:
        yield lambda spot: None
        return
    try:
        yield reporter.offer
    finally:
        ended = reporter.close()
        print(f"PSKReporter: {ended['submitted']} reports sent"
              + (f", {ended['unsent_at_shutdown']} not sent" if ended['unsent_at_shutdown'] else '')
              + (f"; {ended['error']}" if ended['error'] else ''), flush=True)


@contextlib.contextmanager
def reports(choice, cfg, *, make=None):
    """Takes each FT8 or WSPR message heard, and publishes who sent it if that is wanted."""
    with offering(choice, cfg, make=make) as offer:
        yield lambda h: (told := air.spot(h)) is not None and offer(told)


class Monitored(Dialled):
    """What a monitor of our own radio hears, offered on the dial it was heard on."""
    #: The longest a PACTOR chat beacon takes to send, repeats included.
    PACTOR_S = 30

    def __init__(self, offer, dial_hz, **clock):
        super().__init__(lambda spot_on, dial: (told := spot_on(dial)) is not None and offer(told), dial_hz, **clock)

    def heard(self, d):
        meta = d.monitor or {}
        if d.kind == 'MESSAGE' and 'slot' in meta:
            mode = MODES[d.modem]
            h = SimpleNamespace(mode=mode.name, message=d.text, call=d.station, offset_hz=d.centre_hz,
                                sure=d.grade == 'confirmed', **meta)
            self.hold(lambda dial: air.spot(SimpleNamespace(**vars(h), dial_hz=dial)), h.slot, h.slot + mode.slot_s)
        elif meta.get('event') == 'envelope':
            envelope = parse(bytes.fromhex(meta['raw']), d.wall, d.wall)
            self.hold(lambda dial: pactor_spot(envelope, dial, d.wall), d.wall - self.PACTOR_S, d.wall)


def parser(name='ft8'):
    mode = MODES[name]
    p = argparse.ArgumentParser(prog=f'console {name}', description=__doc__)
    verbs = p.add_subparsers(dest='action', required=True)
    send = verbs.add_parser('send', help='send one message, or a series that ends by itself')
    send.add_argument('text', nargs='*', metavar='TEXT',
                      help='default: ' + ('callsign, locator and power' if mode is WSPR else 'CQ, callsign and locator')
                           + ' from the station file')
    send.add_argument('--times', type=positive, default=1, help='how many to send (default %(default)s)')
    send.add_argument('--every', type=positive, default=5 if mode is WSPR else 2, metavar='N',
                      help='send in one of every N slots and listen in the others (default %(default)s)')
    on_the_air(send)
    go = send.add_mutually_exclusive_group(required=True)
    go.add_argument('--dry-run', action='store_true', help='print the plan and open nothing')
    go.add_argument('--execute', action='store_true', help='send it')
    if mode is not WSPR:
        qso = verbs.add_parser('qso', help='contacts by typing: you call CQ or pick whom to answer')
        qso.add_argument('--log', default=str(rtty.ADIF), metavar='FILE', help='the ADIF QSO log')
        qso.add_argument('--dry-run', action='store_true', help='print the plan and open nothing')
        on_the_air(qso)
    return p


def dial_of(args, mode, cfg, power_w):
    if args.freq is not None:
        return round(args.freq * 1000)
    return air.dial_for(mode, args.band, cfg, power_w) if args.band else None


def prepare(args, mode, cfg):
    """The dial, the power and the audio frequency, settled before anything opens."""
    power_w = cfg.declared_power_w
    if args.power is not None:
        power_w, warning = config.clamp_power(args.power, cfg.rig.power_clamp_w, '--power')
        if warning:
            print(warning)
    air.check(cfg, mode, power_w)
    dial, hz = dial_of(args, mode, cfg, power_w), args.offset or air.anywhere(mode)
    if not 200 <= hz <= 2900:
        raise ValueError('--offset is between 200 and 2900 Hz')
    if dial and (why := air.refusal(mode, dial, hz, cfg, power_w)):
        raise ValueError(f"the station's {cfg.profile.name} profile does not allow this: {why}")
    return dial, power_w, hz


def messages(args, mode, cfg, power_w):
    call, grid = cfg.station.mycall.upper(), cfg.station.grid
    texts = ([' '.join(args.text).upper()] if args.text else
             air.beacons(call, grid, power_w) if mode is WSPR else [air.cq(call, grid)])
    for text in texts:
        pack(mode, text)
    return texts


def send(args, mode, cfg, path):
    dial, power_w, hz = prepare(args, mode, cfg)
    texts = messages(args, mode, cfg, power_w)
    if len(texts) > args.times:
        print(f'{cfg.station.mycall} needs {len(texts)} messages to give its locator too: use --times {len(texts)}')
    where = f'dial {dial / 1e3:g} kHz USB, {(dial + hz) / 1e6:.6f} MHz' if dial else 'dial left where it is'
    many = (f'{args.times} transmissions of {mode.duration_s:.0f} s, one slot in {args.every}; about '
            f'{((args.times - 1) * args.every + 1) * mode.slot_s / 60:.0f} min in all'
            if args.times > 1 else f'one transmission of {mode.duration_s:.0f} s')
    print(f'{mode.name.upper()}: {" / ".join(texts)}\n  {where}, {hz:g} Hz audio'
          + (f', {power_w:g} W' if power_w else '') + f'\n  {many}', flush=True)
    if args.dry_run:
        return 0

    def session(on):
        say_where(on)
        if mode is WSPR and not args.text:
            texts[:] = air.beacons(on.call, cfg.station.grid, on.watts)

        def heard(h):
            print(air.spell(h), flush=True)
            tell(h)
        with reports(args.pskreporter, cfg) as tell:
            air.series(on, texts, hz, times=args.times, every=args.every, heard=heard)
    return fly(args, mode, cfg, path, session, dial, power_w)


def qso(args, mode, cfg, path):
    dial, power_w, _ = prepare(args, mode, cfg)
    call, grid = cfg.station.mycall.upper(), cfg.station.grid
    print(f'{mode.name.upper()} contacts as {call}: '
          f'{f"dial {dial / 1e3:g} kHz USB" if dial else "dial left where it is"}'
          + (f', {power_w:g} W' if power_w else '') + f'\n  log {args.log}', flush=True)
    if args.dry_run:
        return 0

    def session(on):
        say_where(on)
        lines = queue.Queue()
        threading.Thread(target=terminal.read, args=(sys.stdin, lines, on.halt), daemon=True).start()
        with reports(args.pskreporter, cfg) as tell:
            terminal.Terminal(on, QsoLog(args.log, call, grid=grid), lines, grid=grid, spell=air.spell,
                              cq=air.cq(call, grid), hz=args.offset, heard=tell,
                              say=lambda line: print(line, flush=True),
                              tune=lambda band: on.tune(air.dial_for(mode, band, cfg, power_w))).run()
    return fly(args, mode, cfg, path, session, dial, power_w)


def say_where(on):
    print(f'dial {on.dial_hz / 1e3:g} kHz, {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC', flush=True)
    if on.dial_hz not in on.mode.dials:
        print(f'note: not a usual {on.mode.name.upper()} dial, so few will be listening', flush=True)


def fly(args, mode, cfg, path, session, dial, power_w):
    clock = air.Clock()
    clock.check(None if args.time_server == 'none' else args.time_server)
    claim.release(path)
    return air.fly(cfg, path, mode, session, dial_hz=dial, watts=power_w if args.power else None, clock=clock)


def run(name, argv):
    args, mode, path = parser(name).parse_args(argv), MODES[name], operator.station_file()
    try:
        return (send if args.action == 'send' else qso)(args, mode, config.load(path), path)
    except (RigError, AudioError, BurstInvalidated, Refused, OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
