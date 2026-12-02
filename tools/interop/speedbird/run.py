# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline Kestrel/SPEEDBIRD interop cases, and SPEEDBIRD beside the other peer kits; no radio or sound I/O."""
from types import SimpleNamespace

import paths
import interop_sessions as s
from interop_kit import load_kit, sha256

# The first numba compilation happens inside a STEP; allow it.
SPEEDBIRD = s.peer_station('SPEEDBIRD', 'speedbird', paths, env=paths.station_env, timeout=600)
KINDS = {'session': ('kestrel', 'speedbird'), 'control': ('a', 'b'), 'host': (),
         'pair': ('speedbird', 'opennms', 'xara')}


class Xara(s.Pipe):
    """The Xara kit's station adapter: its station API without a host server, so no host checks."""
    host_interface = False

    def __init__(self, probe, args, bw, trace, call, remote, log):
        super().__init__([probe, 'station', bw, call, remote, str(args.registered).lower(), args.compression], log)
        self.trace = trace

    def event(self, event):
        if event.startswith('STATE:'):
            return
        self.messages.append(event)
        self.trace(event)
        if event.startswith('DATA:'):
            self.got.extend(bytes.fromhex(event[5:]))

    def connected(self):
        return any(event.startswith('Host(Connected ') for event in self.messages)

    def disconnected(self):
        return 'Host(Disconnected)' in self.messages

    def command(self, line):
        self.request(line)


def opennms():
    kit = load_kit('opennms')
    return kit, s.peer_station('opennmsmodem', 'opennms', kit)


def xara():
    kit = load_kit('xara')

    def open_station(args, bw, trace, call, remote, log, resources):
        station = Xara(kit.PROBE, args, bw, trace, call, remote, log)
        resources.callback(station.close)
        return station
    files = ('run.py', 'paths.py', 'cli.py', 'prepare.py', 'check.sh', 'build.rs', 'Cargo.toml.in',
             'Cargo.lock', 'src/main.rs')
    identity = SimpleNamespace(
        KIT='xara', HERE=kit.HERE, HARNESS_FILES=files, validate=kit.validate_probe,
        provenance=lambda: dict(kit.selection(), probe_sha256=sha256(kit.PROBE)))
    return identity, s.Station('Xara', 'xara', open_station)


PARTNERS = {'opennms': opennms, 'xara': xara}


def parse_args(argv=None):
    p = s.parser(__doc__, KINDS, ['kestrel', 'speedbird', 'opennms', 'xara', 'a', 'b'])
    p.add_argument('--with', dest='partner', choices=list(PARTNERS),
                   help='pair: the other peer kit, set up on its own; host: also opennms')
    args = s.checked(p, KINDS, argv)
    if args.kind == 'pair' and not args.partner:
        p.error('pair needs --with opennms or --with xara')
    if args.kind == 'pair' and args.caller and not set(args.caller) <= {'speedbird', args.partner}:
        p.error(f'pair callers are speedbird and {args.partner}')
    if args.kind == 'host' and args.partner not in (None, 'opennms'):
        p.error('host compares host servers; Xara has none in its kit')
    if args.kind in ('session', 'control') and args.partner:
        p.error('--with applies to pair and host')
    return args


def main():
    args = parse_args()
    kits, stations = [paths], [SPEEDBIRD]
    if args.partner:
        kit, station = PARTNERS[args.partner]()
        kits.append(kit)
        stations.append(station)
    s.start(args, kits)
    if args.kind == 'host':
        return 0 if s.host_cases(args, [s.KESTREL, *stations]) else 1
    if args.kind == 'pair':
        return 0 if s.session_cases(args, 'pair', *stations) else 1
    a = SPEEDBIRD if args.kind == 'control' else s.KESTREL
    return 0 if s.session_cases(args, args.kind, a, SPEEDBIRD) else 1
