# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA compatibility cases between Kestrel and opennmsmodem over generated PCM.

A pass shows agreement between the tested implementations for that case."""
import paths
import interop_sessions as s

OPENNMS = s.peer_station('opennmsmodem', 'opennms', paths)
KINDS = {'session': ('kestrel', 'opennms'), 'control': ('a', 'b'), 'host': ()}


def parse_args(argv=None):
    return s.checked(s.parser(__doc__, KINDS, ['kestrel', 'opennms', 'a', 'b']), KINDS, argv)


def main():
    args = parse_args()
    s.start(args, [paths])
    if args.kind == 'host':
        return 0 if s.host_cases(args, [s.KESTREL, OPENNMS]) else 1
    a = OPENNMS if args.kind == 'control' else s.KESTREL
    return 0 if s.session_cases(args, args.kind, a, OPENNMS) else 1
