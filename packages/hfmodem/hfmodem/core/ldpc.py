# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Systematic LDPC codes whose parity bits form an accumulator. Positive LLRs mean zero.

The functions after the code build Codec 2's check tables from MATLAB's default random stream.
"""
from __future__ import annotations

import numpy as np


class AccumulatorCode:
    """rows[i] lists the information bits of check i; parity bit i also joins check i + 1."""

    def __init__(self, k: int, rows) -> None:
        self.k, self.m = k, len(rows)
        self.n = k + self.m
        degree = np.fromiter(map(len, rows), np.intp, self.m)
        self._info_check = np.repeat(np.arange(self.m), degree)
        self._info_var = np.fromiter((v for row in rows for v in row), np.intp, degree.sum())
        chain = np.arange(self.m)
        check = np.r_[self._info_check, chain, chain[1:]]
        order = np.argsort(check, kind='stable')
        self._check = check[order]
        self._var = np.r_[self._info_var, k + chain, k + chain[:-1]][order]
        self._start = np.flatnonzero(np.r_[True, np.diff(self._check) > 0])

    def encode(self, bits) -> np.ndarray:
        bits = np.asarray(bits, np.uint8)
        if bits.shape != (self.k,):
            raise ValueError('wrong number of information bits')
        parity = np.bincount(self._info_check, bits[self._info_var], self.m).astype(np.int64) & 1
        return np.r_[bits, np.bitwise_xor.accumulate(parity).astype(np.uint8)]

    def agreement(self, llrs) -> np.ndarray:
        """How well each row of LLRs meets the checks: -1 to 1, about 0 for a wrong alignment."""
        soft = np.tanh(np.clip(np.asarray(llrs, np.float32), -30, 30) / 2)
        return np.multiply.reduceat(soft[:, self._var], self._start, axis=1).mean(1)

    def decode(self, llr, iterations: int = 60) -> np.ndarray | None:
        """Sum-product decoding: the information bits, or None if any check stays unmet."""
        channel = np.clip(np.nan_to_num(np.asarray(llr, np.float32)), -30, 30)
        if channel.shape != (self.n,):
            raise ValueError('wrong number of coded bits')
        var, check, start = self._var, self._check, self._start
        posterior, to_check = channel, channel[var]
        for step in range(iterations + 1):
            hard = posterior < 0
            unmet = np.bitwise_xor.reduceat(hard[var], start)
            if not unmet.any():
                return hard[:self.k].astype(np.uint8)
            if step == iterations or step == 12 and unmet.mean() > .4:
                return None
            log = np.log(np.maximum(np.tanh(np.abs(to_check) * .5), 1e-7))
            negative = to_check < 0
            sign = np.bitwise_xor.reduceat(negative, start)[check] ^ negative
            others = np.minimum(np.exp(np.add.reduceat(log, start)[check] - log), .9999999)
            message = np.log1p(others) - np.log1p(-others)
            message = np.where(sign, -message, message)
            posterior = channel + np.bincount(var, message, self.n).astype(np.float32)
            to_check = np.clip(posterior[var] - message, -30, 30)
        return None


def matlab_stream(start: int = 0):
    """MATLAB's default random stream from draw `start` on."""
    bits = np.random.MT19937()
    stream = np.random.RandomState(bits)
    stream.seed(5489)
    bits.random_raw(2 * start, output=False)
    return stream.random_sample


def circulant(draw, size: int, weight: int) -> list[list[int]]:
    """Check r joins the bits `weight` drawn shifts after r."""
    pool, shifts = list(range(1, size + 1)), []
    for _ in range(weight):
        i = int(draw() * len(pool))
        shifts.append(pool[i])
        pool[i] = pool[-1]
        pool.pop()
    return [[(r + shift) % size for shift in shifts] for r in range(size)]


def shuffled(draw, rows: list[list[int]], k: int) -> list[set[int]]:
    """The checks in a drawn order, over `k` information bits in another."""
    checks, bits = list(range(len(rows))), list(range(k))
    for order in (checks, bits, checks, checks):
        n = len(order)
        for a, b in (draw((n, 2)) * n).astype(int).tolist():
            order[a], order[b] = order[b], order[a]
    where = {bit: i for i, bit in enumerate(bits)}
    return [{where[bit] for bit in rows[check]} for check in checks]


def part_neighbours(rows: list[set[int]], distance=lambda: 3) -> None:
    """Move a check that shares a bit with the one before: with the accumulator they make a 4-cycle."""
    while any(a & b for a, b in zip(rows, rows[1:])):
        for i in range(len(rows) - 1):
            if rows[i] & rows[i + 1]:
                j = i + distance() if i < len(rows) // 2 else i - distance()
                rows[i + 1], rows[j] = rows[j], rows[i + 1]


def add_ones(draw, rows: list[set[int]], bit: int, count: int) -> None:
    """Join `bit` to `count` more drawn checks, making no 4-cycle."""
    holders = {r for r, row in enumerate(rows) if bit in row}
    for _ in range(count):
        r = int(draw() * len(rows))
        while r - 1 in holders or r + 1 in holders or any(rows[r] & rows[q] for q in holders):
            r = int(draw() * len(rows))
        rows[r].add(bit)
        holders.add(r)
