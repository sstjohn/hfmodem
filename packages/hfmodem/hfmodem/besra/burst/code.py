# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Error-correcting codes and pseudo-random sequences. Positive LLRs mean zero."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

_M32 = 0xffffffff


def _xorshift(state: int) -> int:
    state ^= state << 13 & _M32
    state ^= state >> 17
    return state ^ (state << 5 & _M32)


def _sequences():
    state = 0x7a3b91c5
    ref = np.empty(4096, dtype=complex)
    for i in range(4096):
        state = _xorshift(state)
        ref[i] = complex(-1 if state & 1 else 1, -1 if state & 2 else 1)
    scramble = np.empty(6000, dtype=np.uint8)
    for i in range(scramble.size):
        state = _xorshift(state)
        scramble[i] = state >> 7 & 1
    return ref / np.sqrt(2), scramble


REFERENCE, SCRAMBLE = _sequences()


class AccumulatorCode:
    def __init__(self, k: int, rows: list[list[int]]) -> None:
        self.k, self.m = k, len(rows)
        self.n = k + self.m
        self.rows = rows
        checks, variables = [], []
        for r, bits in enumerate(rows):
            members = [*bits, *([k + r - 1] if r else []), k + r]
            checks += [r] * len(members)
            variables += members
        self._check = np.asarray(checks)
        self._var = np.asarray(variables)
        self._start = np.r_[0, np.flatnonzero(np.diff(self._check)) + 1]
        info = self._var < k
        self._info_var = self._var[info]
        self._info_check = self._check[info]

    def encode(self, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8)
        if bits.shape != (self.k,):
            raise ValueError('wrong number of information bits')
        parity = np.bincount(self._info_check, weights=bits[self._info_var],
                             minlength=self.m).astype(np.int64) & 1
        return np.r_[bits, np.bitwise_xor.accumulate(parity).astype(np.uint8)]

    def decode(self, llr: np.ndarray, iterations: int = 60) -> np.ndarray | None:
        channel = np.clip(np.asarray(llr, dtype=np.float32), -30, 30)
        if channel.shape != (self.n,) or not np.all(np.isfinite(channel)):
            raise ValueError('invalid soft word')
        var, check, start = self._var, self._check, self._start
        posterior = channel
        to_check = channel[var]
        for step in range(iterations + 1):
            hard = posterior < 0
            unmet = np.bitwise_xor.reduceat(hard[var], start)
            if not unmet.any():
                return hard[:self.k].astype(np.uint8)
            if step == iterations or step == 12 and unmet.mean() > .4:
                return None
            t = np.tanh(np.abs(to_check) * .5)
            log = np.log(np.maximum(t, 1e-7))
            negative = to_check < 0
            sign = np.bitwise_xor.reduceat(negative, start)[check] ^ negative
            others = np.minimum(np.exp(np.add.reduceat(log, start)[check] - log), .9999999)
            message = np.log1p(others) - np.log1p(-others)
            message = np.where(sign, -message, message)
            posterior = channel + np.bincount(var, weights=message,
                                              minlength=self.n).astype(np.float32)
            to_check = np.clip(posterior[var] - message, -30, 30)
        return None


def _stream_rows(k: int, n: int) -> list[list[int]]:
    m = n - k
    rate = k / n
    for bound, degree, share in ((.30, 12, .33), (.45, 10, .38), (.55, 8, .38),
                                 (.63, 10, .32), (.72, 11, .14), (1., 11, .12)):
        if rate < bound:
            break
    high = int(share * k)
    limit = (degree * high + 3 * (k - high) + m - 1) // m
    if k < 400:
        degree = 8
    state = (n ^ (k * 0x9e3779b1 & _M32) ^ 0x2545f491) & _M32
    rows: list[list[int]] = [[] for _ in range(m)]
    for bit in range(k):
        chosen: list[int] = []
        for _ in range(degree if bit < high else 3):
            seen = {c for r in chosen for c in rows[r]}
            best, best_score = -1, 1 << 31
            for _ in range(24):
                state = _xorshift(state)
                r = state % m
                if r in chosen:
                    continue
                row = rows[r]
                score = 4 * len(row) + (200 if len(row) >= limit else 0)
                if score >= best_score:
                    continue
                if r - 1 in chosen or r + 1 in chosen:
                    score += 30
                if seen:
                    score += 60 * sum(c in seen for c in row)
                if score < best_score:
                    best, best_score = r, score
            if best < 0:
                best = next(r for r in range(m) if r not in chosen)
            chosen.append(best)
        for r in chosen:
            rows[r].append(bit)
    return rows


@lru_cache(maxsize=None)
def stream_code(k: int, n: int) -> AccumulatorCode:
    return AccumulatorCode(k, _stream_rows(k, n))


@lru_cache(maxsize=128)
def interleaver(length: int) -> np.ndarray:
    order = list(range(length))
    state = (length ^ 0x51ed270b) & _M32
    for n in range(length, 1, -1):
        state = _xorshift(state)
        j = state % n
        order[n - 1], order[j] = order[j], order[n - 1]
    return np.asarray(order)


class DotNetRandom:
    """.NET's seeded System.Random."""

    def __init__(self, seed: int) -> None:
        top = 0x7fffffff
        value = 161803398 - abs(seed)
        table = [0] * 56
        table[55] = value
        fill = 1
        for i in range(1, 55):
            slot = 21 * i % 55
            table[slot] = fill
            fill = value - fill
            if fill < 0:
                fill += top
            value = table[slot]
        for _ in range(4):
            for i in range(1, 56):
                table[i] -= table[1 + (i + 30) % 55]
                if table[i] < 0:
                    table[i] += top
        self._table, self._a, self._b = table, 0, 21

    def sample(self) -> float:
        top = 0x7fffffff
        self._a = self._a % 55 + 1
        self._b = self._b % 55 + 1
        value = self._table[self._a] - self._table[self._b]
        if value == top:
            value -= 1
        if value < 0:
            value += top
        self._table[self._a] = value
        return value * (1.0 / top)


def _discovery_rows(size: int = 256, weight: int = 4) -> list[list[int]]:
    """Reproduces Codec 2's published H_256_512_4: a circulant with shuffled rows and columns."""
    # Where the published code's draws begin in MATLAB's default stream.
    skip = 1650046
    draws = np.random.RandomState(5489).random_sample(skip + weight + 8 * size)[skip:]
    pool, shifts = list(range(1, size + 1)), []
    for draw in draws[:weight]:
        i = int(draw * len(pool))
        shifts.append(pool[i])
        pool[i] = pool[-1]
        pool.pop()
    rows, columns = list(range(size)), list(range(size))
    swaps = (draws[weight:] * size).astype(int).reshape(4, size, 2).tolist()
    for order, pairs in zip((rows, columns, rows, rows), swaps):
        for a, b in pairs:
            order[a], order[b] = order[b], order[a]
    where = {c: i for i, c in enumerate(columns)}
    table = [{where[(r + shift) % size] for shift in shifts} for r in rows]
    # Two adjacent rows that share a column make a 4-cycle with the accumulator.
    while any(a & b for a, b in zip(table, table[1:])):
        for i in range(size - 1):
            if table[i] & table[i + 1]:
                j = i + 3 if i < size // 2 else i - 3
                table[i + 1], table[j] = table[j], table[i + 1]
    return [sorted(row) for row in table]


@lru_cache(maxsize=1)
def discovery_code() -> AccumulatorCode:
    return AccumulatorCode(256, _discovery_rows())
