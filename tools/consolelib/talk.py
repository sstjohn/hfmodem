# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console talk CALL`: a conversation with any station, and `console talk` for who is around.

The mode, the dial and the bandwidth come from the last contact, then from what
was heard, then from the station lists. A station nobody knows is asked for once
and remembered. What the other end runs is worked out from what it sends.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import sys

from hfmodem.contact.chat_channels import widths
from hfmodem.contact.peer import DIALECTS
from hfmodem.contact.talk import Way, sought
from hfmodem.core.config import add_recognition, with_recognition

from . import directory, gateways, rigsource, roster

#: Ways offered for one station.
WAYS = 4


def parser():
    p = argparse.ArgumentParser(prog='console talk', description=__doc__.split('\n\n')[0])
    p.add_argument('call', nargs='?', type=str.upper, help='the station to call; without it, who is around')
    p.add_argument('--mode', choices=directory.MODES, help='in this mode')
    p.add_argument('--khz', type=float, help='on this USB dial')
    p.add_argument('--bw', type=int, choices=sorted({hz for mode in directory.MODES for hz in widths(mode)}),
                   help='bandwidth, in the modes that have a choice')
    p.add_argument('--band', type=int, choices=directory.ORDER, metavar='N', help='on this band, in metres')
    p.add_argument('--as', dest='dialect', choices=tuple(DIALECTS), help='what the other end runs, if you know')
    p.add_argument('--find', action='store_true',
                   help='probe its frequencies first; it must run hfmodem too, and is remembered')
    add_recognition(p)
    p.add_argument('--now', action='store_true', help='call without asking first')
    p.add_argument('--dry-run', action='store_true', help='print the plan and stop')
    return p


def around(now, *, band=None, mode=None, best=10):
    """Who was heard or talked to lately, newest first, and how to call each."""
    people = {}
    for one in directory.stations(now=now, band=band, mode=mode):
        seen = max(one.get('reported_utc') or '', one['talked_utc'] or '')
        if one['kind'] == 'mail' and not one['talked_utc'] or not seen:
            continue
        call = one['bbs'] or one['call']
        if call not in people or seen > people[call][0]:
            people[call] = seen, one
    if not people:
        yield 'Nobody heard in the last two days. Ask the internet: console peers refresh --spots'
    else:
        yield f'{"Call":<10}{"Heard":<12}{"Miles":>6}  {"On":<24}To call'
    for call, (seen, one) in sorted(people.items(), key=lambda item: item[1][0], reverse=True)[:best]:
        yield (f'{call:<10}{roster.ago(seen, now) + " ago":<12}{directory.miles(one):>6}  '
               f'{on(one):<24}console talk {call}'
               + ''.join(f'; {said}' for said in one['warnings']))
    yield 'BBSes: console bbs'


def on(one):
    return f'{directory.bandwidth(one)} {one["dial_hz"] / 1000:.1f} kHz'


def asked(text):
    """The way an operator types: `vara 7103.2`, with a bandwidth after it if they like."""
    words = text.lower().replace(',', ' ').replace('khz', ' ').split()
    try:
        mode = next(word for word in words if word in directory.MODES)
        numbers = [float(word) for word in words if word != mode]
        width = next((int(n) for n in numbers if n in widths(mode)), None)
        dial, = (n for n in numbers if n != width)
    except (StopIteration, ValueError):
        raise ValueError('type a mode and a frequency in kHz, such as: vara 7103.2') from None
    if gateways.band_for(round(dial * 1000)) is None:
        raise ValueError(f'{dial:g} kHz is outside the amateur bands')
    return Way(mode, round(dial * 1000), width)


def way(one, dialect=None):
    """A directory entry as a way to call."""
    width = one['bw_hz'] if one['bw_hz'] in widths(one['mode']) else None
    board = 'terminal' if one['bbs'] and one['kind'] == 'mail' else None
    return Way(one['mode'], one['dial_hz'], width, dialect or one['dialect'] or board)


def ways(args, now):
    """(call, its ways, the directory's entry for the first or None)."""
    if args.khz is not None:
        named = asked(f'{args.mode or "vara"} {args.khz} {args.bw or ""}')
        return args.call, [Way(named.mode, named.dial_hz, named.bandwidth_hz, args.dialect)], None
    found = directory.known(args.call, now=now, band=args.band, mode=args.mode)
    if not found:
        return args.call, [], None
    first = found[0]
    call = first['bbs'] if first['bbs'] and args.call != first['call'].upper() else first['call']
    distinct = {}
    for one in found:
        if call in (one['call'], one['bbs']):
            distinct.setdefault((one['mode'], one['dial_hz']), way(one, args.dialect))
    return call, list(distinct.values())[:WAYS], first


def remember(call, named, now):
    """Keep what the operator said, for the next call to need no question."""
    book = directory.book()
    peer = book.get(call)
    peer.dialect = named.dialect or peer.dialect
    before = next((one for one in peer.ways if (one['mode'], one['dial_hz']) == (named.mode, named.dial_hz)), {})
    book.met(peer, **{**before, 'mode': named.mode, 'dial_hz': named.dial_hz, 'named_utc': now.isoformat(),
                      'bandwidth_hz': named.bandwidth_hz or before.get('bandwidth_hz')})


def describe(call, how, one, now):
    if one is None or not (one['talked_utc'] or one.get('reported_utc')):
        return f'{call}: {how}'
    when = (f'last talked {roster.ago(one["talked_utc"], now)} ago' if one['talked_utc'] else
            f'{"heard" if one["kind"] == "chat" else "last report"} {roster.ago(one.get("reported_utc"), now)} ago')
    distance = directory.miles(one)
    return f'{call}: {how}, {when}' + (f', {distance} miles' if distance != '?' else '')


def looked_for(call, args):
    """Whether the call will start with a probe although `--find` was not given."""
    cfg = rigsource.station_config()
    mine = with_recognition(cfg, args).station if cfg else args
    return sought(directory.book().get(call), mine.recognize, mine.upgrade)


def place(call, found, one, args, now):
    """Say what the call will be, wait for the operator, and hold the conversation."""
    from . import capability, chat
    if args.find or looked_for(call, args):
        dials = ', '.join(f'{hz / 1000:.1f}' for hz in dict.fromkeys(way.dial_hz for way in found))
        print(f'{call}: looks for it on {dials} kHz first')
    else:
        print(describe(call, found[0], one, now))
    for said in one['warnings'] if one else ():
        print(f'warning: {said}')
    if one and one['kind'] == 'mail' and not one['bbs']:
        service = gateways.service(one) or 'mail'
        print(f'warning: this {service} gateway expects mail. Use console {one["mode"]} fly {one["id"]} --sense.')
    if not (args.now or args.dry_run):
        try:
            answer = input('Enter calls, q stops: ')
        except EOFError:
            answer = 'q'
        if answer.strip():
            return 0
    if one is None and not args.dry_run:
        remember(call, found[0], now)
    band = gateways.band_for(found[0].dial_hz)
    words = ['--band', str(band), '--dial', str(found[0].dial_hz)] + ['--dry-run'] * args.dry_run + chat.recognition_words(args)
    capability.flight('chat', chat.parser(None).parse_args(words))
    return chat.run(words, protocol=None, talk=(call, found, args.find))


def run(argv):
    args = parser().parse_args(argv)
    now = datetime.now(timezone.utc)
    if args.call is None:
        print('\n'.join(around(now, band=args.band, mode=args.mode)))
        return 0
    call, found, one = ways(args, now)
    if not found:
        if not sys.stdin.isatty():
            raise ValueError(f'nothing is known of {call}; add --mode and --khz')
        found = [asked(input(f'How is {call} reached? Mode and kHz, such as vara 7103.2: '))]
        if args.dialect:
            found = [Way(found[0].mode, found[0].dial_hz, found[0].bandwidth_hz, args.dialect)]
    return place(call, found, one, args, now)
