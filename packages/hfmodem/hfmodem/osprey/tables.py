# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Inputs to the Mercury waveform constructors."""
from functools import cache
from pathlib import Path

from .sequences import marker_word, pilot_signs, reserved_tones


def short_frames():
    _, c5, c6 = Path(__file__).with_name("T2.txt").read_text(encoding="ascii").split("\n\n")
    return {k: groups((map(int, line.split()) for line in block.splitlines()), k)
            for k, block in ((9720, c5), (10800, c6))}


class Tables:
    def __init__(self, T1=None):
        self.mfsk = T1

    @cache
    def get(self, name):
        if name == "T1":
            if self.mfsk is not None:
                return groups(self.mfsk(), 800)
            from .t1 import load
            return load()
        if name == "T2":
            return short_frames()
        generate = {"T3": pilot_signs, "T4": marker_word, "T5": reserved_tones}
        return tuple(generate[name]())


def groups(rows, k):
    rows = tuple(tuple(r) for r in rows)
    count, total, modulus = {800: (16, 89, 800), 9720: (27, 162, 6480), 10800: (30, 120, 5400)}[k]
    if len(rows) != count or sum(map(len, rows)) != total or any(
            len(set(r)) != len(r) or not r or not all(type(x) is int and 0 <= x < modulus for x in r)
            for r in rows):
        raise ValueError(f"invalid Mercury parity groups for k={k}")
    return rows


TABLES = Tables()
