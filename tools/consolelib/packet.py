# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console packet`: APRS positions, status and messages sent over 300 baud HF packet."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import random
import sys

from hfmodem.ax25 import aprs, aprs_send
from hfmodem.ax25.channels import CHANNELS, usual
from hfmodem.ax25.frame import address
from hfmodem.core import config
from hfmodem.core.audio import AudioError, BurstInvalidated
from hfmodem.core.band import DIAL_OFFSET_HZ
from hfmodem.core.rig import RigError
from hfmodem.station import aprs as air
from hfmodem.station.arbiter import Refused

from . import claim, operator


def minutes(text):
    value = float(text)
    if not 10 <= value <= 1440:
        raise argparse.ArgumentTypeError('from 10 to 1440 minutes')
    return value


def parser():
    p = argparse.ArgumentParser(prog='console packet', description=__doc__,
                                epilog='`console packet monitor` listens and never sends.')
    verbs = p.add_subparsers(dest='action', required=True)

    def verb(name, summary, *, symbol=False):
        one = verbs.add_parser(name, help=summary, description=summary[0].upper() + summary[1:] + '.')
        where = one.add_mutually_exclusive_group()
        where.add_argument('--band', type=int, choices=tuple(CHANNELS), metavar='M',
                           help="the band's usual APRS frequency (default [aprs] band, 30)")
        where.add_argument('--freq', type=float, metavar='KHZ', help='tune the USB dial here')
        where.add_argument('--here', action='store_true', help='leave the dial where it is')
        one.add_argument('--path', metavar='CALL,CALL', help='digipeaters to go through (default [aprs] path); '
                                                             'none for none')
        if symbol:
            one.add_argument('--comment', help='default [aprs] comment')
            one.add_argument('--symbol', help='two characters, table and code (default [aprs] symbol, /- for a house)')
        go = one.add_mutually_exclusive_group()
        go.add_argument('--dry-run', action='store_true', help='show what would be sent and open nothing')
        go.add_argument('--execute', action='store_true', help='send without asking first')
        return one
    verb('position', "send this station's position once", symbol=True)
    verb('status', 'send one line of status').add_argument('text', nargs='+', help='what it says')
    told = verb('message', 'send a message to one station until it is acknowledged')
    told.add_argument('call', help='the station it is for')
    told.add_argument('text', nargs='+', help='what it says')
    verb('beacon', 'send the position again and again until stopped', symbol=True).add_argument(
        '--every', type=minutes, metavar='MINUTES', help='at least 10 (default [aprs] every_min, 30)')
    return p


def dial(args, cfg):
    if args.here:
        return None
    if args.freq is not None:
        return round(args.freq * 1000)
    band = args.band or cfg.aprs.band
    channel = usual(band, aprs=True)
    if channel is None:
        raise ValueError(f'no usual APRS frequency on {band} m; give --freq')
    return channel.centre_hz - DIAL_OFFSET_HZ


def digipeaters(args, cfg):
    path = cfg.aprs.path if args.path is None else () if args.path == 'none' else tuple(args.path.split(','))
    path = tuple(call.strip().upper() for call in path)
    for call in path:
        address(call)
    return path


def information(args, cfg):
    """What the frame says, and the number an acknowledgement would give."""
    if args.action == 'status':
        return aprs_send.status(' '.join(args.text)), ''
    if args.action == 'message':
        number = str(random.randrange(1, 100_000))
        return aprs_send.message(args.call, ' '.join(args.text), number), number
    st = cfg.station
    return aprs_send.position(cfg.aprs.comment if args.comment is None else args.comment, exact=st.exact, grid=st.grid,
                              symbol=args.symbol or cfg.aprs.symbol, messaging=args.action == 'beacon' and cfg.aprs.acknowledge), ''


def agreed():
    if not sys.stdin.isatty():
        print('Add --execute to send it.')
        return False
    return input('Send it? [y/N] ').strip().lower() in ('y', 'yes')


def fly(args, cfg, path):
    call = cfg.station.mycall.upper()
    if not call:
        raise ValueError('no callsign: set [station] mycall')
    dial_hz, via = dial(args, cfg), digipeaters(args, cfg)
    info, number = information(args, cfg)
    if dial_hz and (why := air.refusal(cfg, dial_hz)):
        raise ValueError(f"the station's {cfg.profile.name} profile does not allow this: {why}")
    every = (args.every or cfg.aprs.every_min) if args.action == 'beacon' else None
    where = f'dial {dial_hz / 1e3:g} kHz USB' if dial_hz else 'dial left where it is'
    print(f'{call}  {aprs.words(aprs.read(call, aprs_send.SOFTWARE, info))}\n'
          f'  as sent  {call}>{",".join((aprs_send.SOFTWARE, *via))}:{info.decode()}\n'
          f'  on       {where}, 300 baud packet' + (f'\n  every    {every:g} minutes until Ctrl-C' if every else ''),
          flush=True)
    if args.dry_run or not (args.execute or agreed()):
        return 0
    done = []

    def session(desk):
        if args.action == 'message':
            done.append(desk.message(args.call, ' '.join(args.text), number))
        elif every:
            desk.beacon(info, every * 60)
            done.append(True)
        else:
            done.append(desk.send(info))

    def say(line):
        print(f'{datetime.now(timezone.utc):%H:%M:%S}  {line}', flush=True)
    claim.release(path)
    code = air.fly(cfg, path, session, dial_hz=dial_hz, say=say, via=via, home=cfg.station.place,
                   acknowledge=cfg.aprs.acknowledge)
    return code or (0 if done == [True] else 1)


def run(argv):
    args, path = parser().parse_args(argv), operator.station_file()
    try:
        return fly(args, config.load(path), path)
    except (RigError, AudioError, BurstInvalidated, Refused, OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
