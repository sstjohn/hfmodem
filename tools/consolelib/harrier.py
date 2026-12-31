# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console ft8`, `console wspr` and `console ohfd`: messages sent from the station's radio."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import queue
import re
import signal
import sys
import threading
import time
from types import SimpleNamespace

from hfmodem.core import config, timecheck
from hfmodem.core.audio import AudioError, BurstInvalidated
from hfmodem.core.rig import RigError
from hfmodem.harrier import station_runtime as air
from hfmodem.harrier import terminal
from hfmodem.harrier import ohfd_message, ramp, wspr_message
from hfmodem.harrier.hopping import ORDERS, SCHEDULE
from hfmodem.harrier.ohfd import SPEEDS
from hfmodem.harrier.slot import FT8, MODES, OHFD, OHFD_SPEED, pack
from hfmodem.station.arbiter import Refused
from hfmodem.station import ohfd_org, ohfd_tally, pskreporter, wsprlive, wsprnet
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


def or_endless(text):
    return 0 if text == '0' else positive(text)


def watts(text):
    value = float(text)
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError(f'{text} W is not in (0, 100]')
    return value


class Power(argparse.Action):
    """`5` is a power, and `0.1,10` the turning points of a ramp, whose steps go to `ramp` and highest to `power`."""

    def __init__(self, *args, stated, **kw):
        super().__init__(*args, **kw)
        self.stated = stated

    def __call__(self, parser, namespace, value, option_string=None):
        try:
            points = [watts(point) for point in value.replace(',', ' ').split()]
            steps = ramp.steps(points, self.stated) if points[1:] else ()
        except (ValueError, argparse.ArgumentTypeError) as error:
            raise argparse.ArgumentError(self, str(error)) from None
        if not points:
            raise argparse.ArgumentError(self, 'give it in watts')
        namespace.power, namespace.ramp = max(points), steps


class Parser(argparse.ArgumentParser):
    """Takes the numbers after --power as one list, which leaves the words after them to the text."""

    def parse_known_args(self, args=None, namespace=None):
        words = []
        for word in sys.argv[1:] if args is None else args:
            if words and re.match(r'--power(=|$)', words[-1]) and re.fullmatch(r'[\d.,]+', word):
                words[-1] += (',' if '=' in words[-1] else '=') + word
            else:
                words.append(word)
        return super().parse_known_args(words, namespace)


def on_the_air(p, mode):
    where = p.add_mutually_exclusive_group()
    where.add_argument('--band', type=int, metavar='M', help="tune to the mode's usual dial on this band")
    where.add_argument('--freq', type=float, metavar='KHZ', help='tune the USB dial here')
    p.add_argument('--offset', type=float, metavar='HZ',
                   help='audio frequency to send on (default: a random one in the usual range)')
    said = 'send at this power, such as 5 or 0.1, and put the setting back afterwards'
    if mode is FT8:
        p.add_argument('--power', type=watts, metavar='W', help=said)
    else:
        p.add_argument('--power', action=Power, metavar='W',
                       stated=ohfd_message.POWERS_DBM if mode in OHFD else wspr_message.POWERS,
                       help=said + ' (default: [rig] power_w, at most beacon_clamp_w). Several are the turning points '
                                   'of a ramp, sent one step at a time and over and over: 0.1 10 climbs through 0.1, 0.2, '
                                   '0.5, 1, 2, 5 and 10 W, and 0.1 10 0.1 comes down again')
    p.set_defaults(ramp=())
    if mode.clocked:
        p.add_argument('--time-server', default=timecheck.SERVER, metavar='HOST',
                       help="checks this computer's clock before keying; `none` skips it (default %(default)s)")
    add_choice(p)
    return where


#: The monitors that hear stations PSKReporter has a name for the mode of.
REPORTED = ('ft8', 'wspr', 'ohfd', 'pchat', 'ohf2800')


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
        elif d.modem == 'ohf2800' and d.grade == 'confirmed':
            from hfmodem.contact.ohf2800_monitor import spot
            self.hold(lambda dial: (spot(d, dial), self.offer), d.wall, d.wall + meta['duration'])
        elif meta.get('event') == 'envelope':
            envelope = parse(bytes.fromhex(meta['raw']), d.wall, d.wall)
            self.hold(lambda dial: (pactor_spot(envelope, dial, d.wall), self.offer), d.wall - self.PACTOR_S, d.wall)


def add_hop_order(p):
    p.add_argument('--hop-order', choices=ORDERS,
                   help='with --hop: follow the schedule other hopping stations use, go opposite it, or send with it '
                        'and listen opposite it (default: with)')


def add_hopping(p, where, mode):
    where.add_argument('--hop', action=operator.BandList, bands=SCHEDULE, every=True, nargs='+', metavar='BAND',
                       help=('another band for each slot, out of these or `all`' if mode.clocked else
                             'these bands in turn, or `all`: send once on each and listen there as --every says')
                       + '; until Ctrl-C, or --times')
    p.add_argument('--tx', action=operator.BandList, bands=SCHEDULE, every=True, nargs='+', metavar='BAND',
                   help='with --hop: send on these bands only, or on `all` of them (default: those --hop names)')
    if mode.clocked:
        add_hop_order(p)


def add_hopping_monitor(p):
    p.add_argument('--hop', action=operator.BandList, bands=SCHEDULE, every=True, nargs='*', metavar='BAND',
                   help='listen on another band for each slot, out of these, or all of them with none named')
    add_hop_order(p)


def parser(name='ft8'):
    mode = OHFD[0] if name == 'ohfd' else MODES[name]
    p = Parser(prog=f'console {name}', description=__doc__)
    verbs = p.add_subparsers(dest='action', required=True)
    send = verbs.add_parser('send', help='send one message, or a series that ends by itself')
    send.add_argument('text', nargs='*', metavar='TEXT',
                      help='default: ' + ('CQ, callsign and locator' if mode is FT8 else 'callsign, locator and power')
                           + ' from the station file')
    send.add_argument('--times', type=positive if mode is FT8 else or_endless, metavar='N', help={
        'ft8': 'how many to send (default: 1)',
        'wspr': 'how many to send, or 0 to go on until Ctrl-C (default: 1, or with --hop or a ramp 0)',
        'ohfd': 'how many to send, or 0 to go on until Ctrl-C (default: 1, or every piece of --text once, or '
                'with --hop or a ramp 0)'}[name])
    send.add_argument('--every', type=positive, default=2 if mode is FT8 else 5, metavar='N',
                      help='send in one of every N slots and listen in the others (default %(default)s)' if mode.clocked
                      else 'send for one part in N of the time and listen for the rest (default %(default)s)')
    if not mode.clocked:
        send.add_argument('--speed', type=int, choices=tuple(SPEEDS), default=OHFD_SPEED,
                          help='about how many seconds a transmission lasts; the longer, the weaker it is still '
                               'read (default %(default)s)')
    where = on_the_air(send, mode)
    if mode is not FT8:
        add_hopping(send, where, mode)
    if name == 'wspr':
        wsprnet.add_choice(send)
    if not mode.clocked:
        send.add_argument('--text', dest='words', nargs='+', metavar='WORDS',
                          help='add this to your callsign, locator and power, 6 characters in each transmission; '
                               'longer texts and several ones are sent in turn')
        send.add_argument('--tag', metavar='WORD', help='add a tag of up to 5 characters to them')
        ohfd_org.add_choice(send)
    go = send.add_mutually_exclusive_group(required=True)
    go.add_argument('--dry-run', action='store_true', help='print the plan and open nothing')
    go.add_argument('--execute', action='store_true', help='send it')
    if mode is FT8:
        qso = verbs.add_parser('qso', help='contacts by typing: you call CQ or pick whom to answer')
        qso.add_argument('--log', default=str(rtty.ADIF), metavar='FILE', help='the ADIF QSO log')
        qso.add_argument('--dry-run', action='store_true', help='print the plan and open nothing')
        on_the_air(qso, mode)
    if name == 'wspr':
        add_heard(verbs.add_parser('heard', help='who has heard this station, or another, from the reports at wspr.live'))
    return p


def add_heard(p):
    p.add_argument('call', nargs='?', type=str.upper, metavar='CALL',
                   help='whose transmissions (default: mycall in the station file)')
    back = p.add_mutually_exclusive_group()
    back.add_argument('--hours', type=positive, default=24, metavar='N', help='how far back (default %(default)s)')
    back.add_argument('--days', type=positive, metavar='N', help='how far back, in days')
    p.add_argument('--band', type=int, choices=tuple(wsprlive.BANDS), metavar='M', help='this band only')
    p.add_argument('--rows', type=positive, default=40, metavar='N',
                   help='list this many of the newest reports (default %(default)s)')


def dial_of(args, mode, cfg, power_w):
    if args.freq is not None:
        return round(args.freq * 1000)
    return air.dial_for(mode, args.band, cfg, power_w) if args.band else None


def prepare(args, mode, cfg):
    """The dial, the power and the audio frequency, settled before anything opens."""
    if args.ramp and (why := air.over_limit(cfg, args.ramp)):
        raise ValueError(why)
    power_w, warning = air.power_for(cfg, mode, args.power)
    if warning:
        print(warning)
    air.check(cfg, mode, power_w)
    dial, hz = dial_of(args, mode, cfg, power_w), args.offset or air.anywhere(mode)
    if not 200 <= hz <= 2900:
        raise ValueError('--offset is between 200 and 2900 Hz')
    if dial and (why := air.refusal(mode, dial, hz, cfg, power_w)):
        raise ValueError(f"the station's {cfg.profile.name} profile does not allow this: {why}")
    if dial and (why := out_of_reach(args, cfg, power_w, dial)):
        raise ValueError(why)
    return dial, power_w, hz


def out_of_reach(args, cfg, power_w, dial):
    return air.unreachable(cfg, args.ramp, dial) if args.ramp else air.too_low(cfg, power_w, dial)


def payloads(args):
    """What --text and --tag add to the messages, one each."""
    words, tag = getattr(args, 'words', None), getattr(args, 'tag', None)
    if words is None and tag is None:
        return []
    if None not in (words, tag):
        raise ValueError('a message holds a text or a tag: leave out --text or --tag')
    if args.text:
        raise ValueError(f'{"--tag" if words is None else "--text"} goes with your callsign, locator and power from the '
                         f'station file: leave it out, or the message {" ".join(args.text)!r}')
    if found := ohfd_message.pieces(words or []):
        return [f'text={piece}' for piece in found]
    if not (tag or '').strip():
        raise ValueError('there is nothing to send in --text or --tag')
    return [f'tag={tag}']


def messages(args, mode, cfg, power_w):
    call, grid = cfg.station.mycall.upper(), cfg.station.grid
    text = ' '.join(args.text).upper()
    texts = (air.introductions(mode, call, grid, power_w, payloads(args)) if not text else
             air.stating(mode, text, power_w) if args.ramp else [text] if mode.clocked else ohfd_message.series(text))
    for text in texts:
        pack(mode, text)
    return texts


def send(args, mode, cfg, path):
    if getattr(args, 'hop', None):
        return hopping.send(args, mode, cfg, path)
    if other := [f'--{name.replace("_", "-")}' for name in ('tx', 'hop_order') if getattr(args, name, None)]:
        raise ValueError(f'{" and ".join(other)} can only go with --hop.')
    extra = payloads(args)
    if args.times is None:
        args.times = 0 if args.ramp else len(extra) or 1
    dial, power_w, hz = prepare(args, mode, cfg)
    texts = messages(args, mode, cfg, power_w)
    if len(texts) > args.times > 0 and mode.clocked:
        print(f'{cfg.station.mycall} needs {len(texts)} messages to give its locator too: use --times {len(texts)}')
    where = f'dial {dial / 1e3:g} kHz USB, {(dial + hz) / 1e6:.6f} MHz' if dial else 'dial left where it is'
    how_often = f'one slot in {args.every}' if mode.clocked else f'one every {args.every * mode.period_s:.0f} s'
    many = (f'{args.times} transmissions of {mode.duration_s:.0f} s, {how_often}; about '
            f'{((args.times - 1) * args.every + 1) * mode.period_s / 60:.0f} min in all'
            if args.times > 1 else f'transmissions of {mode.duration_s:.0f} s, {how_often}, until Ctrl-C'
            if not args.times else f'one transmission of {mode.duration_s:.0f} s')
    shown = messages(args, mode, cfg, args.ramp[0]) if args.ramp else texts
    print(f'{mode.name.upper()}: {" / ".join(shown) if mode.clocked else shown[0]}\n  {where}, {hz:g} Hz audio'
          + (f', {config.spell_power(power_w)}' if power_w and not args.ramp else '') + f'\n  {many}', flush=True)
    if args.ramp:
        say_ramp(args.ramp)
    say_pieces(extra)
    if mode is not FT8:
        print(f"  the radio's own time-out has to allow {mode.duration_s:.0f} s", flush=True)
    if args.dry_run:
        return 0

    def session(on, tell):
        say_where(on)

        def heard(h):
            print(air.spell(h), flush=True)
            tell(h)
        air.series(on, turns(args, mode, cfg, on, texts), hz, times=args.times or None,
                   every=args.every * round(mode.period_s / mode.slot_s), heard=heard)
    return published(args, mode, cfg, path, session, dial, power_w)


def published(args, mode, cfg, path, session, dial, power_w, hand_on=None):
    """Fly `session(on, tell)`, where `tell` publishes a message heard, and then say who reported us to ohfd.org."""
    listed = []

    def aboard(on):
        with (on_ohfd_org(False if mode.clocked else args.ohfd_org, cfg) as directory,
              reports(args.pskreporter, cfg, directory=directory, to_wsprnet=getattr(args, 'wsprnet', False),
                      clock=on.clock) as tell):
            if directory:
                listed.append(on)
                on.listened = lambda: directory.listening(on.station.rig.dial)
            session(on, tell)
    try:
        return fly(args, mode, cfg, path, aboard, dial, power_w, hand_on)
    finally:
        if listed:
            say_who_heard(listed[0].went, mode)


def turns(args, mode, cfg, on, texts):
    """The messages for the power that the radio is really on: for a ramp a function of it."""
    if args.ramp:
        return lambda power_w: messages(args, mode, cfg, power_w)
    return texts if mode is FT8 else messages(args, mode, cfg, on.watts)


def say_pieces(extra):
    if len(extra) > 1:
        print(f'  text, one after the other: {" | ".join(piece.partition("=")[2] for piece in extra)}', flush=True)


def say_ramp(steps, when='with each transmission'):
    print(f'  one step {when}: {", ".join(map(config.spell_power, steps))}, and over again', flush=True)


def say_who_heard(went, mode):
    """The reports ohfd.org has of the transmissions that `went` out. The radio is back by now."""
    sent = []
    for ended, hz, text in went:
        said = ohfd_message.unpack(ohfd_message.pack(text))
        sent.append(ohfd_tally.Sent(ended, hz, mode.name, said.call, said.power_dbm))
    # The station took the signal for itself, and Ctrl-C has to end the wait for the site.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    for line in ohfd_tally.lines(sent):
        print(line, flush=True)


def heard(args):
    """`console wspr heard`."""
    call = args.call or operator.identity().mycall.upper()
    count, unit = (args.days, 'day') if args.days else (args.hours, 'hour')
    where = f'{call} in the last {unit if count == 1 else f"{count} {unit}s"}' + (f' on {args.band} m' if args.band else '')
    try:
        reports = wsprlive.heard(call, count * (24 if args.days else 1), args.band)
    except OSError as error:
        raise OSError(f'wspr.live did not answer ({error})') from error
    if not reports:
        print(f'wspr.live has no reports of {where}')
        return 0
    many = f'{len(reports):,} report{"s" if len(reports) != 1 else ""}'
    print(f'wspr.live: {many} of {where}' + (f', the newest {args.rows} listed' if len(reports) > args.rows else ''))
    print('\n'.join(wsprlive.table(reports, args.rows)))
    if len(reports) == wsprlive.MOST:
        print(f'Only the newest {wsprlive.MOST:,} were asked for. A shorter time or one --band shows the rest.')
    return 0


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
        threading.Thread(target=terminal.read, args=(sys.stdin, lines, on.halt, on.clock), daemon=True).start()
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
                   hand_on=hand_on, ramp=args.ramp)


def run(name, argv):
    args, path = parser(name).parse_args(argv), operator.station_file()
    if args.action == 'heard':
        return told(lambda: heard(args))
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
