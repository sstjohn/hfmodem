# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Explicit visits to stations heard on chat calling frequencies."""
from hfmodem.contact.mailgate import Book, CALL
from . import operator


def book():
    try:
        call = operator.identity().mycall
    except (ValueError, OSError):
        call = ''
    return Book(operator.data_root(), call)


def arguments(sub):
    parser = sub.add_parser('heard', help='list unsigned gateway reports or preview a call to one')
    parser.add_argument('call', nargs='?', type=str.upper, help='station to call, including any office SSID')
    parser.add_argument('--dial', type=int, metavar='HZ', help='the advertised USB dial, required to call')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--dry-run', action='store_true', help='show the plan without tuning (default)')
    action.add_argument('--execute', action='store_true', help='listen first and call once')


def run(args, system):
    from hfmodem.bateleur.ale.gateway import destination
    from . import ale_gateway as ale, capability, claim

    reports = book()
    if not args.call:
        if args.execute or args.dial:
            raise ValueError('name a station to call')
        if reports.show(print, system) == 0:
            print('No mail gateways heard this week.')
        return 0
    if not args.dial:
        raise ValueError('give the advertised USB dial with --dial HZ')
    peer = args.call.partition('-')[0]
    for item in reports.recent(system):
        n = item.notice
        if n.call == peer and args.dial in n.dials:
            break
    else:
        raise ValueError('no recent report for that station, mail system and dial')
    services = [s for s in n.services if s.partition('/')[0].lower() == system and destination(peer, s) == args.call]
    if len(services) != 1:
        raise ValueError('check the reported call and office SSID')
    plan = heard_plan(operator.station_file(), system, n, args.dial, services[0])
    move = plan.once
    print(item.display(plan.me))
    print(f'{plan.me} calls {args.call} for {move.service} on {move.dial} Hz USB '
          f'{move.mode.upper()}/{move.width} after a clear channel check.')
    if not args.execute:
        print('Nothing sent. Add --execute to call once.')
        return 0
    capability.flight('chat', args)
    claim.hardware.reserve()
    return ale.operate(plan)


def heard_plan(path, system, notice, dial, service):
    return fixed_plan(path, system, notice.call, dial, notice.pairs, service=service)


def fixed_plan(path, system, call, dial, pairs, *, service=None, cfg=None):
    from .ale_gateway import Fixed, Move, widths
    from hfmodem.core import config

    class Visit(Fixed):
        def __init__(self):
            self.path = path
            self.cfg = cfg or config.load(path)
            self.me = self.cfg.station.mycall.upper()

    plan = Visit()
    if not CALL.fullmatch(plan.me) or plan.me == call:
        raise ValueError('use a plain station call and name a different station')
    plan.folder = operator.data_root() / 'ale' / plan.me
    plan.working = [dial]
    plan.service = system.upper()
    plan.services = (plan.service,)
    if service is None:
        service = plan.service
        if system == 'rp' and '-' in call:
            call, _, ssid = call.partition('-')
            service += '/' + ssid
    for pair in pairs:
        name, value = pair.lower().split('/')
        move = Move(call, dial, name, int(value), True, service)
        protocol = plan.cfg.protocols.get(move.protocol)
        if not protocol or not protocol.enabled or not plan.fits(pair, call, service, True):
            continue
        plan.widths = [(move.width, move.mode)]
        if plan.widths[0] in widths(move.protocol, protocol) and pair in plan.allowed(move.dial):
            plan.once = move
            return plan
    raise ValueError('no advertised width fits the station file, calls and automatic control profile')


def monitor(reports, detection, dial, kind, say):
    from hfmodem.contact.mail_carriers import monitored
    report = monitored(detection)
    if not report:
        return
    mode, sender, body = report
    meta = detection.monitor
    reports.receive(sender, 'ALL', body, mode, dial, say, sn=meta.get('sn', meta.get('snr_db')),
                    quality=meta.get('quality'), live=kind in ('rig', 'kiwi'))
