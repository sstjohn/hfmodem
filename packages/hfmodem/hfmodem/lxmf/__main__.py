# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Back up an LXMF station database, including its identity and stamps."""
import argparse

from .store import backup


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(required=True).add_parser('backup')
    command.add_argument('source')
    command.add_argument('target')
    return parser


def main():
    args = build_parser().parse_args()
    backup(args.source, args.target)


if __name__ == '__main__':
    main()
