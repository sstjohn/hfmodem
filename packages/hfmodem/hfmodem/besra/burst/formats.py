# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The format table and the frame geometry that follows from it."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from hfmodem.core import occupied

SAMPLE_RATE = 12000
BODY = 512
GUARD = 60
SYMBOL = BODY + GUARD
CENTRE_BIN = 64

CARRIERS = {2400: 101, 2000: 85, 1000: 41, 500: 19}
WIDE_CARRIERS = 115

LONG_MASK = {21: 0x9d4b27, 23: 0x9d4b27, 24: 0x35e1c6, 37: 0xa27cbe, 42: 0xf1fd42}

CALL, CALL_SLOW, CALL_SYNCED = 20, 21, 38
CONTROL_STEPS = (16, 17, 18, 22, 23, 38)

# bits per cell, K, N, words per group, repeats at 2400 Hz, heading groups of four symbols
_OFDM = {
    0: (2, 1616, 6480, 3, 1, 4), 1: (2, 2160, 6480, 3, 1, 4),
    2: (2, 3240, 6480, 3, 1, 4), 3: (2, 4320, 6480, 3, 1, 2),
    4: (4, 2592, 6480, 6, 1, 2), 5: (4, 3240, 6480, 6, 1, 2),
    6: (4, 3888, 6480, 6, 1, 2), 7: (4, 4536, 6480, 6, 1, 2),
    8: (6, 3560, 6480, 9, 1, 2), 9: (6, 4208, 6480, 9, 1, 2),
    10: (6, 4856, 6480, 9, 1, 2), 11: (8, 4208, 6480, 12, 1, 2),
    12: (8, 4856, 6480, 12, 1, 2), 13: (8, 5504, 6480, 12, 1, 2),
    14: (2, 1616, 6480, 2, 2, 4), 15: (2, 1616, 6480, 1, 4, 8), 19: (2, 1616, 6480, 1, 8, 8),
    16: (2, 176, 704, 1, 1, 1), 17: (2, 176, 704, 1, 2, 4), 18: (2, 176, 704, 1, 4, 8),
    20: (2, 176, 704, 1, 4, 4), 21: (2, 176, 704, 1, 18, 6), 22: (2, 176, 704, 1, 8, 8),
    23: (2, 176, 704, 1, 18, 6), 24: (2, 624, 2496, 1, 16, 6), 42: (2, 1616, 6480, 1, None, 6),
}
_OFDM |= {fid: _OFDM[fid - 21] for fid in range(25, 32)}
_CONTROL = {16, 17, 18, 20, 21, 22, 23, 38}

# K, heading groups
_SHORT = {50: (400, 2), 51: (536, 2), 52: (808, 2), 54: (648, 1), 55: (808, 1),
          56: (968, 1), 57: (1128, 1), 58: (888, 1), 59: (1048, 1), 60: (1208, 1),
          61: (1048, 1), 62: (1208, 1), 63: (1376, 1)}
_OFDM |= {fid: (_OFDM[fid - 50][0], k, 1620, 4, 1, heads) for fid, (k, heads) in _SHORT.items()}

# (K, N) at 2000 and 2400, 1000, 500 Hz
_TONE = {
    32: ((3240, 6480), (2592, 5184), (1944, 3888)),
    33: ((3240, 6480), (2424, 4860), (1616, 3240)),
    34: ((4320, 6480), (3240, 4860), (2160, 3240)),
    35: ((4856, 6480), (3640, 4860), (2424, 3240)),
    36: ((5504, 6480), (4128, 4860), (2752, 3240)),
    37: ((3240, 6480), (2592, 5184), (1944, 3888)),
    38: ((176, 704), (176, 704), (176, 528)),
    39: ((3240, 6480), (2592, 5184), (1944, 3888)),
    40: ((4320, 6480), (3456, 5184), (2592, 3888)),
    41: ((4856, 6480), (3888, 5184), (2912, 3888)),
    42: ((5664, 6480),),
}
_TONE_HEADS = {32: 8, 33: 8, 34: 8, 35: 8, 36: 8, 37: 6}
_TONE_BITS = {33: (4, 3, 2), 34: (4, 3, 2), 35: (4, 3, 2), 36: (4, 3, 2)}


@dataclass(frozen=True)
class Format:
    id: int
    width: int
    bits: int
    k: int
    n: int
    group: int
    repeat: int
    heads: int
    control: bool = False
    tone: bool = False
    tones: int = 0
    tone_body: int = 0
    tone_guard: int = 0

    @property
    def long(self) -> bool:
        return self.id in LONG_MASK and not self.synced

    @property
    def synced(self) -> bool:
        return self.tone and self.id >= 38

    @property
    def long_word(self) -> bool:
        return not self.control and (self.long or self.synced)

    @property
    def carriers(self) -> int:
        return CARRIERS[self.width]

    @property
    def data_carriers(self) -> int:
        return WIDE_CARRIERS if 25 <= self.id <= 31 else self.carriers

    @property
    def head_symbols(self) -> int:
        return 4 * self.heads

    @property
    def payload(self) -> int:
        size = self.k // 8
        if self.long_word:
            return size - (11 if self.k >= 2128 else 10)
        return size - 14

    def rows(self, words: int) -> int:
        if self.tone:
            step = self.tone_body + self.tone_guard
            sync = 16 * step if self.synced else 0
            return (-(-self.n // self.bits) * step + sync + 595) // SYMBOL
        return grid(self.data_carriers, -(-self.n * words * self.repeat // self.bits)).rows

    def groups(self, words: int) -> list[int]:
        whole, rest = divmod(words, self.group)
        return [self.group] * whole + ([rest] if rest else [])

    def symbols(self, words: int) -> int:
        return self.head_symbols + sum(self.rows(g) for g in self.groups(words))

    def samples(self, words: int) -> int:
        return SYMBOL * self.symbols(words)

    def seconds(self, words: int) -> float:
        return self.samples(words) / SAMPLE_RATE

    @property
    def short(self) -> bool:
        return self.id in _SHORT

    @property
    def occupied(self) -> float:
        """Carrier bandwidth for signal reports, in Hz."""
        if self.tone:
            return self.tones * SAMPLE_RATE / self.tone_body
        return self.data_carriers * SAMPLE_RATE / BODY

    @property
    def emission_hz(self) -> int:
        if self.data_carriers == WIDE_CARRIERS:
            return occupied.BURST_WIDE_HZ
        if self.synced:
            return (occupied.BURST_TONE_HZ if self.id == 42
                    else occupied.BURST_SYNC_HZ[self.width])
        return occupied.BURST_OFDM_HZ[self.width]

    @property
    def modulation(self) -> str:
        if self.tone:
            return f'{self.tones}-FSK'
        return ('QPSK' if self.bits == 2 else f'{1 << self.bits}QAM') + ' OFDM'

    @property
    def coding(self) -> str:
        repeats = f' X{self.repeat}' if self.repeat > 1 else ''
        return f'LDPC {Fraction(self.k, self.n).limit_denominator(20)}{repeats}'

    def sn_3k(self, snr: float) -> float:
        """A receiver's `snr` for this format as a ratio to the noise in 3000 Hz."""
        return snr + 10 * float(np.log10((2000 if self.tone else self.occupied) / 3000))


@lru_cache(maxsize=None)
def format_at(fid: int, width: int) -> Format:
    if width not in CARRIERS:
        raise ValueError(f'no Burst width {width}')
    scale = CARRIERS[width]
    if fid in _TONE and (fid != 42 or width >= 2000):
        column = {2400: 0, 2000: 0, 1000: 1, 500: 2}[width]
        k, n = _TONE[fid][column]
        bits = _TONE_BITS.get(fid, (5, 4, 3))[column]
        body = 96 if 33 <= fid <= 36 else 192
        guard = 72 if fid >= 38 else body // 8
        return Format(fid, width, bits, k, n, 1, 1, _TONE_HEADS.get(fid, 0),
                      control=fid in _CONTROL, tone=True, tones=1 << bits,
                      tone_body=body, tone_guard=guard)
    if fid not in _OFDM or fid == 42 and width != 500:
        raise ValueError(f'no Burst format {fid} at {width} Hz')
    bits, k, n, group, full, heads = _OFDM[fid]
    repeat = 2 if fid == 42 else max(1, int(full * scale / 101 + .5))
    return Format(fid, width, bits, k, n, group, repeat, heads, control=fid in _CONTROL)


def format_ids(width: int) -> list[int]:
    return sorted(fid for fid in {**_OFDM, **_TONE} if fid != 42 or width != 1000)


def synced_ids(width: int) -> tuple[int, ...]:
    return tuple(f for f in format_ids(width) if format_at(f, width).synced)


class Grid:
    def __init__(self, count: int, cells: int) -> None:
        k = np.arange(count)
        pattern = np.stack([(4 * b + k) % 12 == 2 for b in range(3)])
        pattern[0, 0] = pattern[1, -1] = True
        free = [int((~row).sum()) for row in pattern]
        rows = got = 0
        while got < cells:
            got += free[rows % 3]
            rows += 1
        self.rows = rows + 1
        self.pilot = np.ones((self.rows, count), dtype=bool)
        self.pilot[:rows] = pattern[np.arange(rows) % 3]
        row, carrier = np.nonzero(~self.pilot)
        self.pilot[row[cells:], carrier[cells:]] = True
        self.row, self.carrier = row[:cells], carrier[:cells]


@lru_cache(maxsize=256)
def grid(count: int, cells: int) -> Grid:
    return Grid(count, cells)
