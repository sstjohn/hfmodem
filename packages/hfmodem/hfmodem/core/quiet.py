# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A process that cannot key a transmitter.

`enforce` holds for the life of the process and for every child it starts, and
nothing undoes it. From then on the primitives that key refuse: no PTT port or
keying register opens, no audio output stream opens, and a CAT connection sends
only the commands named here, none of which keys a radio.
"""
from __future__ import annotations

import os
import re

ENV = 'HFMODEM_QUIET'
REFUSED = 'quiet session: nothing is transmitted'
LABEL = 'quiet: receive only'

_on = os.environ.get(ENV) == '1'

#: Kenwood's `TX;` keys, so only the driver of a Yaesu radio may ask it.
_YAESU = r'(?:FA\d{9}|MD0[0-9A-F]|SH0\d{2,3}|NA0[01]|RG0[0-9]{3}|RF0[0-9A-F]|IS0[0-9+-]+|PC\d{3})'
_YAESU_ASK = r'(?:FA|MD0|MD1|SH0|NA0|RG0|GT0|RF0|IS0|PC|ID|VS|AC)'
_SERIAL = re.compile(rf'(?:(?:{_YAESU}|{_YAESU_ASK}|FB|AI0?|TX0?|[RXF]T|(?:GT|PA|RA|RG|NR|BC|NB)0|CO00);)+')
_RIGCTLD = re.compile(
    r'[fmvst]|q|(?:[lu]|\\get_(?:level|func)) \w+|\\get_(?:freq|mode|vfo|split_vfo|ptt)|\\get_conf \w+'
    r'|\\power2mW 1\.0 \d+ [\w-]+|\\dump_caps|\\set_cache \d+|T 0|\\set_ptt 0'
    r'|(?:F|\\set_freq) \d+|(?:M|\\set_mode) [\w-]+ \d+|(?:V|\\set_vfo) VFO[AB]'
    r'|(?:L|\\set_level) (?:RF|RFPOWER|AGC|PREAMP|ATT) [\d.]+(?:e-?\d+)?'
    rf'|\\send_(?:raw(?: ;| 0)|cmd) (?:{_YAESU}|{_YAESU_ASK});', re.ASCII)


class QuietSession(RuntimeError):
    pass


def enforce():
    global _on
    _on = True
    os.environ[ENV] = '1'


def on():
    return _on


def check(error=QuietSession):
    """Called by whatever is about to key, or to open what keys."""
    if _on:
        raise error(REFUSED)


def check_serial(command, error=QuietSession):
    if _on and not _SERIAL.fullmatch(command) and not _asks_menu(command):
        raise error(f'{REFUSED} (CAT {command!r})')


def _asks_menu(command):
    """A menu setter is its question with the value run on, so only the questions the profiles ask pass."""
    from .rigs import RIGS
    return any(command == f'EX{item};' for profile in RIGS.values()
               for item in profile.get('readback', {}).get('menu_items', ()))


def check_rigctld(line, error=QuietSession):
    if _on and not _RIGCTLD.fullmatch(line):
        raise error(f'{REFUSED} (CAT {line!r})')
