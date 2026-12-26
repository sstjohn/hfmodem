# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`hfmodem report`: pack up a failed contact, or open somebody else's report."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def _station_environment():
    """Point at this station's records as the console would, with or without its tools."""
    from .. import bootstrap
    try:
        bootstrap.environment(*bootstrap.tools_root())
    except RuntimeError:
        pass


def lower_priority():
    """Give way to a modem on the same computer: packing or replaying a recording can wait."""
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), subprocess.IDLE_PRIORITY_CLASS)
    else:
        from ...core import childproc
        childproc.lower_priority(19)


def _open(argv):
    from .bundle import BadReport
    from .replay import open_report
    parser = argparse.ArgumentParser(prog='hfmodem report open',
                                     description='Check a report, unpack it and replay its recording.')
    parser.add_argument('file', type=Path)
    parser.add_argument('--into', type=Path, metavar='FOLDER', help='new folder to unpack into')
    parser.add_argument('--no-replay', action='store_true', help='unpack only')
    args = parser.parse_args(argv)
    try:
        return open_report(args.file, args.into, replay=not args.no_replay)
    except (BadReport, OSError) as error:
        print(f'This report cannot be opened: {error}', file=sys.stderr)
        return 1


def _pack(argv):
    parser = argparse.ArgumentParser(
        prog='hfmodem report', description='Pack a contact that went wrong into one file for the developers. '
        'Nothing is uploaded. `hfmodem report open FILE` opens one.')
    parser.add_argument('number', type=int, nargs='?', help='which contact, from the list (default: newest failed)')
    parser.add_argument('--list', action='store_true', help='list recent contacts and stop')
    parser.add_argument('--what', metavar='TEXT', help='what you expected and what happened')
    parser.add_argument('--drop', type=int, action='append', default=[], metavar='ITEM',
                        help='leave this item out, by its number in the contents')
    parser.add_argument('--text', action='store_true', help='include the log in full, with message texts and addresses')
    parser.add_argument('--small', action='store_true',
                        help='the only recording is what your radio heard during the contact itself')
    parser.add_argument('--yes', action='store_true', help='save without asking, at whatever size')
    parser.add_argument('--output', type=Path, metavar='FILE', help='where to save the report')
    parser.add_argument('--piped', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    _station_environment()
    from .contacts import recent, station_config
    from .dialogue import Dialogue, listing

    def say(line):
        print(line, flush=True)
    if args.list:
        contacts = recent(config=station_config())
        listing(contacts, say)
        if not contacts:
            say('No contacts are recorded on this computer.')
        return 0
    talk = Dialogue(say, number=args.number, output=args.output, small=args.small)
    try:
        if not talk.start():
            return 1
        if args.what is not None or args.yes:
            talk.said = args.what or ''
            talk.collect(args.text)
            for number in args.drop:
                talk.answer(str(number))
        if args.yes:
            if talk.save():
                say(f'To save that one: hfmodem report {talk.number} --small --yes')
            return 0
        while True:
            if args.piped:
                say(talk.prompt.strip())
                line = sys.stdin.readline()
                if not line:
                    return 1
            else:
                line = input(talk.prompt)
            if not talk.answer(line):
                return 0 if talk.saved else 1
    except (EOFError, KeyboardInterrupt):
        print('\nNothing was saved.', file=sys.stderr)
        return 130
    except OSError as error:
        print(f'The report was not saved: {error}', file=sys.stderr)
        return 1
    finally:
        talk.close()


def main(argv):
    lower_priority()
    return _open(argv[1:]) if argv[:1] == ['open'] else _pack(argv)
