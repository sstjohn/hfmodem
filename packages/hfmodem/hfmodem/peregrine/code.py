# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""HFDL bursts as symbols: the eight modes, the known sequences, the code, the
interleaver and the scrambler."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from hfmodem.core.fec import ConvCode, viterbi_decode

BAUD = 1800
PREKEY = 448
SEQ = 127
PROBE = 15
UNKNOWN = 30
FRAME = UNKNOWN + PROBE
PREAMBLE = 3 * SEQ + 10 * PROBE
ROWS = 40
TAIL = 6

_CODE = ConvCode(7, (0o133, 0o171))


def _register(taps: tuple[int, ...], start: str, length: int) -> np.ndarray:
    """A shift register's bits as signs, 0 for +1: after ``start``, each bit is the
    sum, modulo 2, of the bits ``taps`` places before it."""
    bits = [int(b) for b in start]
    while len(bits) < length:
        bits.append(sum(bits[-t] for t in taps) % 2)
    return 1.0 - 2.0 * np.array(bits)


A = _register((1, 4, 6, 7), "0101101", SEQ)
M = _register((1, 2, 3, 7), "0111011", SEQ)
T = _register((3, 4), "0001", PROBE)
SCRAMBLE = _register((1, 15), "000100110001101", 120)


@dataclass(frozen=True)
class Mode:
    rate: int                         # bits a second
    slots: int                        # 1, or 2 for the long interleaver
    shift: int                        # of M, which names the mode on the air
    bits: int                         # a symbol
    repeat: int = 1                   # of each coded bit

    @property
    def frames(self) -> int:
        return 72 if self.slots == 1 else 168

    @property
    def coded(self) -> int:
        return self.frames * UNKNOWN * self.bits

    @property
    def octets(self) -> int:
        """What a burst carries, after the six bits that empty the encoder."""
        return (self.coded // (2 * self.repeat) - TAIL) // 8

    @property
    def symbols(self) -> int:
        return PREKEY + PREAMBLE + self.frames * FRAME

    @property
    def seconds(self) -> float:
        return self.symbols / BAUD

    def __str__(self) -> str:
        return f"{self.rate} bit/s {'single' if self.slots == 1 else 'double'}"


MODES = (Mode(300, 1, 72, 1, 2), Mode(600, 1, 82, 1), Mode(1200, 1, 113, 2), Mode(1800, 1, 123, 3),
         Mode(300, 2, 61, 1, 2), Mode(600, 2, 103, 1), Mode(1200, 2, 93, 2), Mode(1800, 2, 9, 3))
RATES = (300, 600, 1200, 1800)


def mode(rate: int, slots: int = 1) -> Mode:
    for m in MODES:
        if (m.rate, m.slots) == (rate, slots):
            return m
    raise ValueError(f"no HFDL mode of {rate} bit/s in {slots} slots")


@lru_cache(maxsize=None)
def _order(m: Mode) -> np.ndarray:
    """Which coded bit goes out in each place."""
    columns, step = m.coded // ROWS, 17 if m.slots == 1 else 23
    k = np.arange(m.coded)
    table = np.empty((ROWS, columns), dtype=np.intp)
    table[9 * k % ROWS, k // ROWS] = k
    column = (k // ROWS - step * k) % columns
    return table[k % ROWS, column]


@lru_cache(maxsize=None)
def constellation(bits: int) -> np.ndarray:
    """The point for each group of coded bits, the first sent the most significant."""
    n = np.arange(1 << bits)
    points = np.empty(n.size, dtype=complex)
    points[n ^ n >> 1] = np.exp(2j * np.pi * n / n.size)
    return points


@lru_cache(maxsize=None)
def preamble(m: Mode) -> np.ndarray:
    named = M[(np.arange(SEQ + PROBE) + m.shift) % SEQ]
    return np.concatenate((A, A, named, np.tile(T, 9)))


def scramble(m: Mode) -> np.ndarray:
    return np.tile(SCRAMBLE, m.frames * UNKNOWN // SCRAMBLE.size)


def map_symbols(coded: np.ndarray, m: Mode) -> np.ndarray:
    """The unknown symbols that carry these coded bits, scrambled."""
    sent = coded[_order(m)].reshape(-1, m.bits)
    return constellation(m.bits)[sent @ (1 << np.arange(m.bits)[::-1])] * scramble(m)


def encode_bits(bits: np.ndarray, m: Mode) -> np.ndarray:
    return map_symbols(np.repeat(_CODE.encode(bits, terminate=False), m.repeat), m)


def encode(data: bytes, m: Mode) -> np.ndarray:
    """Everything after the prekey, as one value a symbol."""
    if len(data) > m.octets:
        raise ValueError(f"{len(data)} octets do not fit {m}: at most {m.octets}")
    bits = np.zeros(m.coded // (2 * m.repeat), dtype=np.uint8)
    packed = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    bits[:packed.size] = packed
    return np.concatenate((preamble(m), frame(encode_bits(bits, m))))


def frame(unknown: np.ndarray) -> np.ndarray:
    rows = unknown.reshape(-1, UNKNOWN)
    return np.hstack((rows, np.tile(T, (rows.shape[0], 1)))).ravel()


def soft_bits(z: np.ndarray, noise: np.ndarray, m: Mode) -> np.ndarray:
    """Log-likelihoods, positive for 0, of equalized unknown symbols in sent order."""
    points = constellation(m.bits)
    near = -np.abs((z * scramble(m))[:, None] - points) ** 2 / noise[:, None]
    label = np.arange(points.size)
    out = [near[:, label >> b & 1 == 0].max(axis=1) - near[:, label >> b & 1 == 1].max(axis=1)
           for b in range(m.bits)[::-1]]
    return np.stack(out, axis=1).ravel()


def decode_bits(soft: np.ndarray, m: Mode) -> np.ndarray:
    back = np.empty(m.coded)
    back[_order(m)] = soft
    return viterbi_decode(back.reshape(-1, m.repeat).sum(axis=1), _CODE, terminated=False, pinned=True)


def octets(bits: np.ndarray) -> bytes:
    return np.packbits(bits[:bits.size // 8 * 8], bitorder="little").tobytes()
