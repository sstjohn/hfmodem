# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA compatibility cases between SPEEDBIRD and other open implementations.

Stations exchange generated PCM. A pass shows agreement for the tested case."""
import sys

import paths
import interop_sessions as s
from interop_pair import opennms, xara, parse_args as pair_args, main as pair_main

# The first numba compilation happens inside a STEP; allow it.
SPEEDBIRD = s.peer_station('SPEEDBIRD', 'speedbird', paths, env=paths.station_env, timeout=600)
KINDS = {'session': ('kestrel', 'speedbird'), 'control': ('a', 'b'), 'host': ()}


PARTNERS = {'opennms': opennms, 'xara': xara}


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'pair':
        return pair_args(argv, default_a='speedbird')
    p = s.parser(__doc__, KINDS, ['kestrel', 'speedbird', 'opennms', 'xara', 'a', 'b'])
    p.add_argument('--with', dest='partner', choices=list(PARTNERS),
                   help='pair: the other peer kit, set up on its own; host: also opennms')
    args = s.checked(p, KINDS, argv)
    if args.kind == 'host' and args.partner not in (None, 'opennms'):
        p.error('host compares host servers; Xara has none in its kit')
    if args.kind in ('session', 'control') and args.partner:
        p.error('--with applies to pair and host')
    return args


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'pair':
        return pair_main(default_a='speedbird')
    args = parse_args()
    kits, stations = [paths], [SPEEDBIRD]
    if args.partner:
        kit, station = PARTNERS[args.partner]()
        kits.append(kit)
        stations.append(station)
    s.start(args, kits)
    if args.kind == 'host':
        return 0 if s.host_cases(args, [s.KESTREL, *stations]) else 1
    a = SPEEDBIRD if args.kind == 'control' else s.KESTREL
    return 0 if s.session_cases(args, args.kind, a, SPEEDBIRD) else 1
