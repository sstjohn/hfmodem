# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console bbs`: the BBSes most worth trying now, and `console bbs CALL` to use one.

A call goes the way of `console talk`: a packet BBS as a terminal, a chat station's
BBS in chat, where `/bbs list` asks for its files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

from hfmodem.core.config import add_recognition

from . import directory, gateways, modes, roster, talk


def parser():
    p = argparse.ArgumentParser(prog='console bbs', description=__doc__.split('\n\n')[0]
                                + ' Refresh the list with `console peers refresh`.')
    p.add_argument('call', nargs='?', type=str.upper, help='the BBS to call now; without it, the list')
    p.add_argument('--band', type=int, choices=directory.ORDER, metavar='N', help='on this band, in metres')
    p.add_argument('--mode', choices=directory.MODES, help='in this mode')
    p.add_argument('--chat', action='store_true', help='list the chat stations too, BBS or not')
    p.add_argument('--best', type=int, default=10, metavar='N', help='list this many (default %(default)s)')
    p.add_argument('--refresh', action='store_true', help='first bring the lists up to date')
    p.add_argument('--now', action='store_true', help='with a call, call without asking first')
    add_recognition(p)
    p.set_defaults(find=False, khz=None)
    p.add_argument('--dry-run', action='store_true', help='with a call, print the plan and stop')
    return p


def spell(args, now):
    best = {}
    post = []
    for one in directory.stations(now=now, band=args.band, mode=args.mode):
        if not one.get('inactive_since') and gateways.RADIOPOST in one.get('sources', ()):
            post.append(one)
        if not one.get('inactive_since') and (one['bbs'] or args.chat and one['kind'] != 'mail'):
            best.setdefault(one['bbs'] or one['call'], one)
    if post:
        yield from post_list(post[:args.best])
    if not best:
        if post:
            return
        yield 'No BBS in the lists' + (f' on {args.band} m' if args.band else '') + '. Fetch them: console peers refresh'
        return
    yield f'{"Call":<10}{"Kind":<12}{"Mode":<12}{"Dial kHz":>9}{"Band":>6}{"Miles":>7}  Last report'
    for call, one in list(best.items())[:args.best]:
        kind = one['kind'] if not one['bbs'] else 'packet BBS' if one['kind'] == 'mail' else f'{one["kind"]} BBS'
        yield (f'{call:<10}{kind:<12}{directory.bandwidth(one):<12}'
               f'{one["dial_hz"] / 1000:>9.1f}{one["band_m"]:>4} m{directory.miles(one):>7}  '
               f'{roster.ago(one.get("reported_utc"), now)} ago {gateways.service(one)}'.rstrip()
               + ''.join(f'; {said}' for said in one['warnings']))
    if len(best) > args.best:
        yield f'{len(best) - args.best} more: --best {len(best)}'
    yield 'A packet BBS reports through its Winlink gateway; a chat station was heard. Call one: console bbs CALL'


def post_list(peers):
    yield 'Mail gateways: console rp mail call CALL'
    for one in peers:
        scan = f', scan {one["scan_s"]} s' if one.get('scan_s') else ''
        yield (f'{one["call"]:<12}{directory.bandwidth(one):<14}{one["dial_hz"] / 1000:>9.1f} kHz  '
               f'{gateways.service(one)}{scan}')


def ways(args, now):
    """(call, the ways to reach its BBS, the directory's entry for the first)."""
    found = [one for one in directory.known(args.call, now=now, band=args.band, mode=args.mode)
             if one['bbs'] or one['kind'] != 'mail']
    if not found:
        raise ValueError(f'no list has a BBS at {args.call}' + (f' on {args.band} m' if args.band else '')
                         + '. Refresh them with `console peers refresh`, or call it yourself: '
                         f'console talk {args.call} --as terminal --mode vara --khz KHZ')
    call = found[0]['bbs'] or found[0]['call']
    return call, [talk.way(one) for one in found if call in (one['bbs'], one['call'])][:talk.WAYS], found[0]


def run(argv):
    args = parser().parse_args(argv)
    now = datetime.now(timezone.utc)
    if args.refresh:
        from . import gateways
        print('\n'.join(gateways.refresh([name for name in directory.MODES if name in modes.KNOWN])), end='\n\n')
    if args.call is None:
        print('\n'.join(spell(args, now)))
        return 0
    return talk.place(*ways(args, now), args, now)
