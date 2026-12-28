# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Old spellings and defaults, each with the last minor version that takes it.

A row takes effect and ends by the version number alone. The parsers know only the new
spelling, so help never shows an old one, and past its last version it is an unknown word.
"""
import re
import sys
from typing import NamedTuple

from . import software


class Ending(NamedTuple):
    """`old` is read as `new` through `last`. With no `old`, `new` is what leaving it out means."""
    old: str
    new: str
    last: str
    verb: str = ''      # the verb an option belongs to; a command has none


TABLE = (
    Ending('winlink', 'wl mail', last='0.11'),
    Ending('--radiopost', '--mail rp', last='0.11', verb='fly'),
    Ending('', '--mail wl', last='0.11', verb='fly'),
)


def minor(version):
    """(major, minor), which a pre-release or development version shares with its release."""
    return tuple(map(int, re.match(r'(\d+)\.(\d+)', version).groups()))


def current():
    return [row for row in TABLE if minor(software.VERSION) <= minor(row.last)]


def after(row):
    major, least = minor(row.last)
    return f'{major}.{least + 1}'


def respelled(argv):
    """`argv` in the new spelling, with a line on stderr for each old one in it."""
    argv = list(argv)
    for row in current():
        reach = argv[:1] if not row.verb else argv[:argv.index('--')] if '--' in argv else argv
        if not row.old or row.old not in reach or row.verb and argv[1:2] != [row.verb]:
            continue
        name = '' if row.verb else 'hfmodem '
        print(f'{name}{row.old} is now {name}{row.new}. The old name works through {row.last}.', file=sys.stderr)
        at = argv.index(row.old)
        argv[at:at + 1] = row.new.split()
    return argv


def default(option):
    """The row that says what leaving `option` out still means, or None."""
    return next((row for row in current() if not row.old and row.new.split()[0] == option), None)
