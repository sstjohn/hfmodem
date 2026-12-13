#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Timestamp and flush a launcher's transcript without changing terminal bytes."""
import argparse
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'packages/hfmodem'))
from hfmodem.core.session_transcript import copy_stream


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('transcript', help='append timestamped input to this UTF-8 file')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    # The launcher owns Ctrl-C and writes its teardown before closing this
    # pipe. Its transcript must survive the same foreground-group interrupt.
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with open(args.transcript, 'a', encoding='utf-8', newline='') as output:
            copy_stream(sys.stdin.buffer, output, sys.stdout.buffer)
    finally:
        signal.signal(signal.SIGINT, previous)


if __name__ == '__main__':
    main()
