# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Besra-only sparse codes. Positive LLR means zero; no external code tables."""
from functools import lru_cache

import numpy as np


class PlaceholderIRA:
    # WHY: the published dimensions do not specify a graph; this generator is ours.
    def __init__(self, n: int, k: int):
        if not 0 < k <= n - 5:
            raise ValueError('invalid code dimensions')
        self.n, self.k = n, k
        m = n - k
        rows = [[] for _ in range(m)]
        state = 0xB357A
        for bit in range(k):
            degree = 5 if bit % 7 == 0 else 3
            used = set()
            while len(used) < degree:
                state = (1664525 * state + 1013904223) & 0xffffffff
                used.add(state % m)
            for row in sorted(used):
                rows[row].append(bit)
        self.rows = rows
        checks, variables = [], []
        for row, bits in enumerate(rows):
            neighbors = bits + [k + row] + ([k + row - 1] if row else [])
            checks.extend([row] * len(neighbors))
            variables.extend(neighbors)
        self.checks = np.asarray(checks)
        self.variables = np.asarray(variables)
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.checks)) + 1]
        self.counts = np.diff(np.r_[self.starts, len(checks)])

    def encode(self, bits):
        bits = np.asarray(bits, dtype=np.uint8)
        if bits.shape != (self.k,) or np.any(bits > 1):
            raise ValueError('invalid information bits')
        parity = np.array([np.bitwise_xor.reduce(bits[r], initial=0)
                           for r in self.rows], dtype=np.uint8)
        return np.r_[bits, np.bitwise_xor.accumulate(parity)]

    def decode(self, llr, iterations=50):
        llr = np.asarray(llr, dtype=float)
        if llr.shape != (self.n,) or not np.all(np.isfinite(llr)):
            raise ValueError('invalid soft word')
        channel = np.clip(llr, -50, 50)
        q = channel[self.variables].copy()
        posterior = channel.copy()
        for _ in range(iterations):
            hard = (posterior < 0).astype(np.uint8)
            if not np.any(np.bitwise_xor.reduceat(hard[self.variables], self.starts)):
                return hard[:self.k]
            negative = q < 0
            signs = np.bitwise_xor.reduceat(negative, self.starts)[self.checks] ^ negative
            magnitude = np.abs(q)
            first = np.minimum.reduceat(magnitude, self.starts)
            minimum = magnitude == first[self.checks]
            ties = np.add.reduceat(minimum.astype(int), self.starts)
            second = np.minimum.reduceat(np.where(minimum, np.inf, magnitude), self.starts)
            outgoing = np.where(minimum & (ties[self.checks] == 1),
                                second[self.checks], first[self.checks])
            outgoing = np.minimum(outgoing, 50.)
            r = .8 * outgoing * np.where(signs, -1., 1.)
            posterior = channel + np.bincount(self.variables, weights=r, minlength=self.n)
            q = np.clip(posterior[self.variables] - r, -50, 50)
        return None


@lru_cache(maxsize=8)
def data_code(rate=0):
    if rate not in range(4):
        raise ValueError('unknown local code rate')
    return PlaceholderIRA(6480, (1620, 2160, 3240, 4320)[rate])


@lru_cache(maxsize=1)
def control_code():
    return PlaceholderIRA(704, 176)
