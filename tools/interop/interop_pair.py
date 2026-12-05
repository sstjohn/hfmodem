# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Compatibility tests between two open VARA implementations over generated PCM.

A pass shows that the selected implementations agree for the tested cases.
Prepare each external peer with its own kit's setup."""
from types import SimpleNamespace

import interop_sessions as s
from interop_kit import load_kit, sha256

LABELS = ('kestrel', 'speedbird', 'opennms', 'xara', 'xara-streisand')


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


def xara(label='xara'):
    kit = load_kit(label)

    def open_station(args, bw, trace, call, remote, log, resources):
        station = Xara(kit.PROBE, args, bw, trace, call, remote, log)
        resources.callback(station.close)
        return station
    if label == 'xara-streisand':
        return kit, s.Station('xara-streisand', label, open_station)
    files = ('run.py', 'paths.py', 'cli.py', 'prepare.py', 'check.sh', 'build.rs', 'Cargo.toml.in',
             'Cargo.lock', 'src/main.rs')
    identity = SimpleNamespace(
        KIT='xara', HERE=kit.HERE, HARNESS_FILES=files, validate=kit.validate_probe,
        provenance=lambda: dict(kit.selection(), probe_sha256=sha256(kit.PROBE)))
    return identity, s.Station('Xara', 'xara', open_station)


def station(label):
    """Resolve just the selected kit; loading never fetches or builds a peer."""
    if label == 'kestrel':
        return None, s.KESTREL
    if label in ('xara', 'xara-streisand'):
        return xara(label)
    if label == 'speedbird':
        kit = load_kit(label)
        return kit, s.peer_station('SPEEDBIRD', label, kit, env=kit.station_env, timeout=600)
    return opennms()


def parse_args(argv=None, default_a=None):
    kinds = {'pair': LABELS}
    p = s.parser(__doc__, kinds, LABELS)
    p.add_argument('--a', choices=LABELS, default=default_a, help='station A')
    p.add_argument('--b', '--with', dest='b', choices=LABELS, help='station B')
    args = s.checked(p, kinds, argv)
    if not args.a or not args.b:
        p.error('pair needs --a and --b (per-kit entries default --a to their kit)')
    if args.a == args.b:
        p.error('pair needs two different stations; use the kit control command for self-pairs')
    if args.caller and not set(args.caller) <= {args.a, args.b}:
        p.error(f'pair callers are {args.a} and {args.b}')
    return args


def main(argv=None, default_a=None):
    args = parse_args(argv, default_a)
    selected = [station(label) for label in (args.a, args.b)]
    s.start(args, [kit for kit, _ in selected if kit is not None])
    return 0 if s.session_cases(args, 'pair', *(peer for _, peer in selected)) else 1
