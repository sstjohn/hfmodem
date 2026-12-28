# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console ft8`, `console wspr` and `console ohfd`: messages sent from the station's radio."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import queue
import sys
import threading
import time
from types import SimpleNamespace

from hfmodem.core import config, timecheck
from hfmodem.core.audio import AudioError, BurstInvalidated
from hfmodem.core.rig import RigError
from hfmodem.harrier import station_runtime as air
from hfmodem.harrier import terminal
from hfmodem.harrier import ohfd_message
from hfmodem.harrier.hopping import ORDERS, SCHEDULE
from hfmodem.harrier.ohfd import SPEEDS
from hfmodem.harrier.slot import FT8, MODES, OHFD, OHFD_SPEED, pack
from hfmodem.station.arbiter import Refused
from hfmodem.station import ohfd_org, pskreporter, wsprnet
from hfmodem.shrike.pchat_unproto import parse
from hfmodem.station.overheard import pactor_spot
from hfmodem.station.pskreporter import Dialled, add_choice
from hfmodem.station.qsolog import QsoLog

from . import claim, hopping, operator, rtty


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


def on_the_air(p, mode):
    where = p.add_mutually_exclusive_group()
    where.add_argument('--band', type=int, metavar='M', help="tune to the mode's usual dial on this band")
    where.add_argument('--freq', type=float, metavar='KHZ', help='tune the USB dial here')
    p.add_argument('--offset', type=float, metavar='HZ',
                   help='audio frequency to send on (default: a random one in the usual range)')
    p.add_argument('--power', type=watts, metavar='W',
                   help='send at this power, such as 5 or 0.1, and put the setting back afterwards'
                        + ('' if mode is FT8 else ' (default: [rig] power_w, at most beacon_clamp_w)'))
    if mode.clocked:
        p.add_argument('--time-server', default=timecheck.SERVER, metavar='HOST',
                       help="checks this computer's clock before keying; `none` skips it (default %(default)s)")
    add_choice(p)
    return where


#: The monitors that hear stations PSKReporter has a name for the mode of.
REPORTED = ('ft8', 'wspr', 'ohfd', 'pchat')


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
def offering_wsprnet(choice, cfg, *, clock=time.time, make=None):
    """The same for WSPRnet. `clock` is the one that times the slots."""
    def say(line):
        print(line, flush=True)
    reporter = wsprnet.reporter(cfg, choice, clock=clock, say=say, make=make)
    if reporter is None:
        yield lambda spot: None
        return
    try:
        yield reporter.offer
    finally:
        say(reporter.close())


@contextlib.contextmanager
def on_ohfd_org(choice, cfg, *, make=None):
    """The reporter to ohfd.org, or None when nothing is to go there."""
    def say(line):
        print(line, flush=True)
    reporter = ohfd_org.reporter(cfg, OHFD[0].dials, choice, make=make, say=say)
    try:
        yield reporter
    finally:
        if reporter:
            say(reporter.close())


@contextlib.contextmanager
def reports(choice, cfg, *, make=None, directory=None, to_wsprnet=False, clock=time.time):
    """Takes each message heard, and publishes who sent it where that is wanted.

    `choice` is for PSKReporter and `to_wsprnet` for WSPRnet; None leaves either to the station
    file. `directory` is the reporter to ohfd.org, if there is one."""
    with offering(choice, cfg, make=make) as offer, offering_wsprnet(to_wsprnet, cfg, clock=clock) as offer_wsprnet:
        def tell(h):
            if (told := air.spot(h)) is not None:
                offer(told)
            if (told := wsprnet.spot(h)) is not None:
                offer_wsprnet(told)
            if directory and (told := air.ohfd_spot(h)) is not None:
                directory.offer(told)
        yield tell


class Monitored(Dialled):
    """What a monitor of our own radio hears, offered on the dial it was heard on."""
    #: The longest a PACTOR chat beacon takes to send, repeats included.
    PACTOR_S = 30

    def __init__(self, offer, dial_hz, *, offer_wsprnet=lambda spot: None, directory=None, listening=lambda: True,
                 centre_hz=None, **clock):
        def tell(spot_on, dial):
            told, taker = spot_on(dial)
            if told is not None:
                taker(told)
        super().__init__(tell, dial_hz, **clock)
        self.offer, self.offer_wsprnet, self.directory = offer, offer_wsprnet, directory
        self.listening, self.centre_hz = listening, centre_hz or ohfd_org.CENTRE_HZ

    def read(self, at, hz):
        super().read(at, hz)
        if self.directory and self.listening():
            self.directory.listening(lambda: hz, self.centre_hz)

    def heard(self, d):
        meta = d.monitor or {}
        if d.kind == 'MESSAGE' and 'slot' in meta:
            mode = MODES[d.modem]
            h = SimpleNamespace(mode=mode.name, message=d.text, call=d.station, offset_hz=d.centre_hz,
                                sure=d.grade == 'confirmed', **meta)
            takers = [(air.spot, self.offer), (wsprnet.spot, self.offer_wsprnet)]
            if self.directory:
                takers.append((air.ohfd_spot, self.directory.offer))
            for spot, taker in takers:
                self.hold(lambda dial, spot=spot, taker=taker: (spot(SimpleNamespace(**vars(h), dial_hz=dial)), taker),
                          h.slot, h.slot + mode.period_s)
        elif meta.get('event') == 'envelope':
            envelope = parse(bytes.fromhex(meta['raw']), d.wall, d.wall)
            self.hold(lambda dial: (pactor_spot(envelope, dial, d.wall), self.offer), d.wall - self.PACTOR_S, d.wall)


def add_hop_order(p):
    p.add_argument('--hop-order', choices=ORDERS,
                   help='with --hop: follow the schedule other hopping stations use, go opposite it, or send with it '
                        'and listen opposite it (default: with)')


def add_hopping(p, where):
    where.add_argument('--hop', action=operator.BandList, bands=SCHEDULE, every=True, nargs='+', metavar='BAND',
                       help='another band for each slot, out of these or `all`; until Ctrl-C, or --times')
    p.add_argument('--tx', action=operator.BandList, bands=SCHEDULE, every=True, nargs='+', metavar='BAND',
                   help='with --hop: send on these bands only, or on `all` of them (default: those --hop names)')
    add_hop_order(p)


def add_hopping_monitor(p):
    p.add_argument('--hop', action=operator.BandList, bands=SCHEDULE, every=True, nargs='*', metavar='BAND',
                   help='listen on another band for each slot, out of these, or all of them with none named')
    add_hop_order(p)


def parser(name='ft8'):
    mode = OHFD[0] if name == 'ohfd' else MODES[name]
    p = argparse.ArgumentParser(prog=f'console {name}', description=__doc__)
    verbs = p.add_subparsers(dest='action', required=True)
    send = verbs.add_parser('send', help='send one message, or a series that ends by itself')
    send.add_argument('text', nargs='*', metavar='TEXT',
                      help='default: ' + ('CQ, callsign and locator' if mode is FT8 else 'callsign, locator and power')
                           + ' from the station file')
    send.add_argument('--times', type=positive, help='how many to send (default: 1'
                      + (', or with --hop until Ctrl-C)' if name == 'wspr' else ')'))
    send.add_argument('--every', type=positive, default=2 if mode is FT8 else 5, metavar='N',
                      help='send in one of every N slots and listen in the others (default %(default)s)' if mode.clocked
                      else 'send for one part in N of the time and listen for the rest (default %(default)s)')
    if not mode.clocked:
        send.add_argument('--speed', type=int, choices=tuple(SPEEDS), default=OHFD_SPEED,
                          help='about how many seconds a transmission lasts; the longer, the weaker it is still '
                               'read (default %(default)s)')
    where = on_the_air(send, mode)
    if name == 'wspr':
        add_hopping(send, where)
        wsprnet.add_choice(send)
    if not mode.clocked:
        ohfd_org.add_choice(send)
    go = send.add_mutually_exclusive_group(required=True)
    go.add_argument('--dry-run', action='store_true', help='print the plan and open nothing')
    go.add_argument('--execute', action='store_true', help='send it')
    if mode is FT8:
        qso = verbs.add_parser('qso', help='contacts by typing: you call CQ or pick whom to answer')
        qso.add_argument('--log', default=str(rtty.ADIF), metavar='FILE', help='the ADIF QSO log')
        qso.add_argument('--dry-run', action='store_true', help='print the plan and open nothing')
        on_the_air(qso, mode)
    return p


def dial_of(args, mode, cfg, power_w):
    if args.freq is not None:
        return round(args.freq * 1000)
    return air.dial_for(mode, args.band, cfg, power_w) if args.band else None


def prepare(args, mode, cfg):
    """The dial, the power and the audio frequency, settled before anything opens."""
    power_w, warning = air.power_for(cfg, mode, args.power)
    if warning:
        print(warning)
    air.check(cfg, mode, power_w)
    dial, hz = dial_of(args, mode, cfg, power_w), args.offset or air.anywhere(mode)
    if not 200 <= hz <= 2900:
        raise ValueError('--offset is between 200 and 2900 Hz')
    if dial and (why := air.refusal(mode, dial, hz, cfg, power_w)):
        raise ValueError(f"the station's {cfg.profile.name} profile does not allow this: {why}")
    if dial and (why := air.too_low(cfg, power_w, dial)):
        raise ValueError(why)
    return dial, power_w, hz


def messages(args, mode, cfg, power_w):
    call, grid = cfg.station.mycall.upper(), cfg.station.grid
    text = ' '.join(args.text).upper()
    texts = (air.introductions(mode, call, grid, power_w) if not text else [text] if mode.clocked else
             ohfd_message.series(text))
    for text in texts:
        pack(mode, text)
    return texts


def send(args, mode, cfg, path):
    if getattr(args, 'hop', None):
        return hopping.send(args, cfg, path, prepare=prepare, messages=messages, reports=reports, fly=fly)
    if getattr(args, 'tx', None) or getattr(args, 'hop_order', None):
        raise ValueError('--tx and --hop-order go with --hop.')
    args.times = args.times or 1
    dial, power_w, hz = prepare(args, mode, cfg)
    texts = messages(args, mode, cfg, power_w)
    if len(texts) > args.times and mode.clocked:
        print(f'{cfg.station.mycall} needs {len(texts)} messages to give its locator too: use --times {len(texts)}')
    where = f'dial {dial / 1e3:g} kHz USB, {(dial + hz) / 1e6:.6f} MHz' if dial else 'dial left where it is'
    how_often = f'one slot in {args.every}' if mode.clocked else f'one every {args.every * mode.period_s:.0f} s'
    many = (f'{args.times} transmissions of {mode.duration_s:.0f} s, {how_often}; about '
            f'{((args.times - 1) * args.every + 1) * mode.period_s / 60:.0f} min in all'
            if args.times > 1 else f'one transmission of {mode.duration_s:.0f} s')
    print(f'{mode.name.upper()}: {" / ".join(texts) if mode.clocked else texts[0]}\n  {where}, {hz:g} Hz audio'
          + (f', {config.spell_power(power_w)}' if power_w else '') + f'\n  {many}', flush=True)
    if mode is not FT8:
        print(f"  the radio's own time-out has to allow {mode.duration_s:.0f} s", flush=True)
    if args.dry_run:
        return 0

    def session(on):
        say_where(on)
        if mode is not FT8 and not args.text:
            texts[:] = air.introductions(mode, on.call, cfg.station.grid, on.watts)

        def heard(h):
            print(air.spell(h), flush=True)
            tell(h)
        with (on_ohfd_org(False if mode.clocked else args.ohfd_org, cfg) as directory,
              reports(args.pskreporter, cfg, directory=directory, to_wsprnet=getattr(args, 'wsprnet', False),
                      clock=on.clock) as tell):
            if directory:
                on.listened = lambda: directory.listening(on.station.rig.dial)
            air.series(on, texts, hz, times=args.times,
                       every=args.every * round(mode.period_s / mode.slot_s), heard=heard)
    return fly(args, mode, cfg, path, session, dial, power_w)


def qso(args, mode, cfg, path):
    dial, power_w, _ = prepare(args, mode, cfg)
    call, grid = cfg.station.mycall.upper(), cfg.station.grid
    print(f'{mode.name.upper()} contacts as {call}: '
          f'{f"dial {dial / 1e3:g} kHz USB" if dial else "dial left where it is"}'
          + (f', {config.spell_power(power_w)}' if power_w else '') + f'\n  log {args.log}', flush=True)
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


def fly(args, mode, cfg, path, session, dial, power_w, hand_on=None):
    clock = air.Clock()
    if mode.clocked:
        clock.check(None if args.time_server == 'none' else args.time_server)
    claim.release(path)
    return air.fly(cfg, path, mode, session, dial_hz=dial, watts=power_w if args.power else None, clock=clock,
                   hand_on=hand_on)


def run(name, argv):
    args, path = parser(name).parse_args(argv), operator.station_file()
    mode = MODES[f'ohfd{args.speed}' if name == 'ohfd' else name]
    return told(lambda: (send if args.action == 'send' else qso)(args, mode, config.load(path), path))


def monitor_hopping(args, unset):
    """`console wspr monitor --hop`."""
    path = operator.station_file()
    return told(lambda: hopping.monitor(args, unset, config.load(path), path, reports=reports))


def told(work):
    try:
        return work()
    except (RigError, AudioError, BurstInvalidated, Refused, OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
