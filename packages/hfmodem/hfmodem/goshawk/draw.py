# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Reproducible protocol draws from small integer seeds."""
from functools import cache
from math import exp, log, log1p, sqrt

import numpy as np

U32 = (1 << 32) - 1
U64 = (1 << 64) - 1


def splitmix(seed):
    while True:
        seed = (seed + 0x9e3779b97f4a7c15) & U64
        x = ((seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9) & U64
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & U64
        yield x ^ (x >> 31)


def _seed(seed):
    words = [seed] if isinstance(seed, int) else seed
    h = 0x43b0d7e5

    def mix(x, multiplier):
        nonlocal h
        x ^= h
        h = h * multiplier & U32
        x = x * h & U32
        return x ^ (x >> 16)

    pool = [mix(x, 0x931e8875) for x in words + [0] * (4 - len(words))]
    for i in range(4):
        for j in range(4):
            if i != j:
                x = (0xca01f9dd * pool[j] - 0x4973f715 * mix(pool[i], 0x931e8875)) & U32
                pool[j] = x ^ (x >> 16)
    h = 0x8b51f9dd
    a, b, c, d = [mix(pair[0], 0x58f38ded) | mix(pair[1], 0x58f38ded) << 32
                  for pair in (pool[:2], pool[2:]) * 2]
    return (a << 64) | b, (c << 64) | d


_R = 3.654152885361009


@cache
def _strips():
    area = 0.004928673233974655
    x = [0.] * 257
    x[255] = _R
    x[256] = area / exp(-_R**2 / 2)
    for i in range(254, 0, -1):
        x[i] = sqrt(-2 * log(area / x[i+1] + exp(-x[i+1]**2 / 2)))
    return x


class Draw:
    def __init__(self, seed):
        state, seq = _seed(seed)
        self.step = (2 * seq + 1) % (1 << 128)
        self.state = state + self.step
        self.half = None
        self.raw()

    def raw(self):
        self.state = (47026247687942121848144207491837523525 * self.state + self.step) % (1 << 128)
        r = self.state >> 122
        x = (self.state ^ (self.state >> 64)) & U64
        return (x >> r) | ((x << (64 - r)) & U64)

    def small(self):
        if self.half is None:
            x = self.raw()
            self.half = x >> 32
            return x & U32
        x, self.half = self.half, None
        return x

    def index(self, n):
        if n == 1:
            return 0
        while True:
            x = self.small() * n
            if (x & U32) >= (1 << 32) % n:
                return x >> 32

    def integers(self, n, count):
        return np.fromiter((self.index(n) for _ in range(count)), int, count)

    def permutation(self, n):
        items = list(range(n))
        for i in range(n-1, 0, -1):
            mask = (1 << i.bit_length()) - 1
            j = self.small() & mask
            while j > i:
                j = self.small() & mask
            items[i], items[j] = items[j], items[i]
        return np.array(items)

    def random(self):
        return (self.raw() >> 11) * 2.**-53

    def normal(self):
        edges = _strips()
        while True:
            word = self.raw()
            i = word & 255
            mag = (word >> 9) & ((1 << 52) - 1)
            x = mag * 2.**-52 * edges[i or 256]
            if x < edges[i-1 if i else 255]:
                return -x if word & 256 else x
            if not i:
                while True:
                    t = -log1p(-self.random()) / _R
                    if -2 * log1p(-self.random()) > t*t:
                        return -(_R+t) if mag & 256 else _R+t
            lo = exp(-edges[i]**2 / 2)
            if lo + (exp(-edges[i-1]**2 / 2) - lo)*self.random() < exp(-x*x / 2):
                return -x if word & 256 else x
