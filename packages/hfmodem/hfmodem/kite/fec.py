# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The draft's coding chain (§5): CRC24A, 3GPP LDPC, rate matching, interleaver."""
from functools import lru_cache
from math import gcd

import numpy as np

from hfmodem.core import base_graphs
from .draft import CRC24A

_LIFT_SETS = (2, 3, 5, 7, 9, 11, 13, 15)
#: TS 38.212 table 5.4.2.1-2, in units of the lift.
_STARTS = {1: (0, 17, 33, 56), 2: (0, 13, 25, 43)}
#: Normalisation of the min-sum check update.
_NORM = .8


def crc24(bits):
    remainder = 0
    for bit in np.asarray(bits, int).tolist():
        remainder = (remainder << 1) ^ (CRC24A if (remainder >> 23 ^ bit) & 1 else 0)
        remainder &= 0xFFFFFF
    return (remainder >> np.arange(24)[::-1]) & 1


@lru_cache(maxsize=None)
def interleaver(size):
    # The coprime nearest the rounded ratio, the lower of two: 137 for 224 bits.
    target = round(size / ((1 + 5 ** .5) / 2))
    stride = next(p for p in sorted(range(1, size), key=lambda p: abs(p - target)) if gcd(p, size) == 1)
    return np.arange(size) * stride % size


class Code:
    """One lifted base graph: `lift` columns' worth of bits at a time."""

    def __init__(self, graph, lift):
        self.graph, self.lift = graph, lift
        self.information = {1: 22, 2: 10}[graph]
        odd = lift
        while odd % 2 == 0:
            odd //= 2
        lifting_set = _LIFT_SETS.index(next(s for s in _LIFT_SETS if s == odd or s == 2 and odd == 1))
        self.rows = []
        for number, line in enumerate((base_graphs.BG1, base_graphs.BG2)[graph - 1].splitlines()):
            entries = [entry.partition(':')[::2] for entry in line.split()]
            row = [(int(column), int(shifts.split(',')[lifting_set]) % lift) for column, shifts in entries]
            if number >= 4:
                row.append((self.information + number, 0))
            self.rows.append(row)
        self.columns = self.information + len(self.rows)
        turn = np.arange(lift)
        #: The bits each lifted check reads: (entries, lift) for each base row.
        self.checks = [np.array([column * lift + (turn + shift) % lift for column, shift in row])
                       for row in self.rows]

    def encode(self, information):
        """The whole codeword, the first two columns included."""
        k, z = self.information, self.lift
        word = np.zeros((self.columns, z), int)
        word[:k] = np.reshape(information, (k, z))

        def known(row, columns):
            total = np.zeros(z, int)
            for column, shift in self.rows[row]:
                if column in columns:
                    total ^= np.roll(word[column], -shift)
            return total
        done = set(range(k))
        # The first parity column's circulants cancel in pairs over the first
        # four rows, all but one.
        total = known(0, done) ^ known(1, done) ^ known(2, done) ^ known(3, done)
        shifts = [shift for row in self.rows[:4] for column, shift in row if column == k]
        left = next(shift for shift in shifts if shifts.count(shift) == 1)
        word[k] = np.roll(total, left)
        done.add(k)
        for _ in range(3):
            row, column, shift = next(
                (number, *missing[0]) for number, row in enumerate(self.rows[:4])
                if len(missing := [entry for entry in row if entry[0] not in done]) == 1)
            word[column] = np.roll(known(row, done), shift)
            done.add(column)
        for number in range(4, len(self.rows)):
            word[k + number] = known(number, done)
        return word.ravel()

    def decode(self, llr, iterations=40):
        """Layered min-sum; the word's hard bits, or None. Positive means 0."""
        z = self.lift
        belief = np.array(llr, float)
        # A row past the last bit received only computes that row's own parity.
        heard = np.flatnonzero(belief[(self.information + 4) * z:])
        rows = self.checks[:4 + (int(heard[-1]) // z + 1 if len(heard) else 0)]
        messages = [np.zeros(check.shape) for check in rows]
        columns = np.arange(z)
        for _ in range(iterations):
            for number, check in enumerate(rows):
                extrinsic = belief[check] - messages[number]
                size = np.abs(extrinsic)
                least = size.argmin(0)
                first = size[least, columns]
                size[least, columns] = np.inf
                sign = np.where(extrinsic < 0, -1., 1.)
                update = np.broadcast_to(first, size.shape).copy()
                update[least, columns] = size.min(0)
                update *= _NORM * sign * sign.prod(0)
                messages[number] = update
                belief[check] = extrinsic + update
            bits = belief < 0
            if not any(np.logical_xor.reduce(bits[check], 0).any() for check in rows):
                return bits.astype(int)
        return None


@lru_cache(maxsize=None)
def code(graph, lift):
    return Code(graph, lift)


@lru_cache(maxsize=None)
def _positions(graph, lift, information, coded, version):
    """The codeword bit each coded bit is, fillers skipped, round the buffer."""
    lifted = code(graph, lift)
    size = (lifted.columns - 2) * lift
    ring = (np.arange(size) + _STARTS[graph][version] * lift) % size + 2 * lift
    ring = ring[(ring < information) | (ring >= lifted.information * lift)]
    return np.resize(ring, coded)


def encode(kind, payload, version=0, *, coded=None):
    """A frame's coded bits, interleaved, ready for its tones or symbols."""
    coded = coded or kind.coded
    bits = np.unpackbits(np.frombuffer(payload, np.uint8)).astype(int)
    information = np.concatenate([bits, crc24(bits)])
    lifted = code(kind.graph, kind.lift)
    word = lifted.encode(np.pad(information, (0, lifted.information * kind.lift - len(information))))
    out = np.empty(coded, int)
    out[interleaver(coded)] = word[_positions(kind.graph, kind.lift, len(information), coded, version)]
    return out


class Soft:
    """One codeword's likelihoods, added up over the versions received of it."""

    def __init__(self, kind, payload=None):
        self.kind, self.payload = kind, payload or kind.payload
        self.code = code(kind.graph, kind.lift)
        self._information = 8 * self.payload + 24
        self._llr = np.zeros(self.code.columns * kind.lift)

    def add(self, llr, version):
        coded = len(llr)
        np.add.at(self._llr, _positions(self.kind.graph, self.kind.lift, self._information, coded, version),
                  np.asarray(llr)[interleaver(coded)])
        return self

    def plus(self, other):
        """Both words' likelihoods together."""
        both = Soft(self.kind, self.payload)
        both._llr = self._llr + other._llr
        return both

    def payload_bytes(self):
        """The payload, or None: the CRC must hold and the block not be all zeros."""
        llr = self._llr.copy()
        fillers = slice(self._information, self.code.information * self.kind.lift)
        llr[fillers] = 1e3
        bits = self.code.decode(llr)
        if bits is None:
            return None
        bits = bits[:self._information]
        if not bits.any() or (crc24(bits[:-24]) != bits[-24:]).any():
            return None
        return np.packbits(bits[:-24]).tobytes()
