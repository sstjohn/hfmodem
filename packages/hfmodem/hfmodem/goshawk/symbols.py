# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Nonbinary tone codes with probability-domain check updates."""
from functools import cache
import numpy as np

from .draw import Draw
from .modes import bits, labels


@cache
def field(p):
    n = 1 << p
    product = np.zeros((n, n), int)
    x = np.arange(n)
    for j in range(p):
        product[(np.arange(n) >> j) & 1 != 0] ^= x
        x = np.where(x >= n//2, 2*x ^ (n + (5 if p == 5 else 3)), 2*x)
    return product, np.argmax(product == 1, axis=1)


def checks(p, k):
    h, seed = {(3, 320): (100, 1), (3, 480): (120, 1), (4, 320): (60, 2),
               (4, 480): (80, 1), (5, 320): (50, 1), (5, 480): (60, 1),
               (5, 640): (80, 1)}[p, k]
    rng = Draw(seed)
    n = 960//p
    m = n-(k+p-1)//p
    rows = [[] for _ in range(m)]
    neighbors = [set() for _ in rows]
    all_rows = set(range(m))
    for col in [*range(h, n), *range(h)]:
        chosen = set()
        for _ in range(4 if col < h else 2):
            ring = seen = chosen
            while ring:
                new = set().union(*(neighbors[i] for i in ring)) - seen
                if not new:
                    break
                ring = new
                seen = seen | new
            possible = all_rows - seen or ring - chosen or all_rows - chosen
            weight = min(len(rows[i]) for i in possible)
            ties = sorted(i for i in possible if len(rows[i]) == weight)
            r = ties[rng.index(len(ties))]
            rows[r].append(col)
            chosen.add(r)
        for i in chosen:
            neighbors[i].update(chosen)
    for row in rows:
        yield row, 1+rng.integers((1 << p)-1, len(row))
    rng_extra = Draw(seed+100)
    uses = np.zeros(n, int)
    for i in range(n, 6*k//p):
        pair = []
        for _ in range(2):
            allowed = np.arange(n) != (pair[0] if pair else -1)
            ties = np.flatnonzero(allowed & (uses == uses[allowed].min()))
            j = ties[rng_extra.index(len(ties))]
            uses[j] += 1
            pair.append(j)
        yield [*pair, i], 1+rng_extra.integers((1 << p)-1, 3)


class Symbols:
    def __init__(self, mode):
        self.p, self.k = p, k = mode.q, mode.k
        self.length = 6*k//p
        self.n = n = 960//p
        self.order = Draw(mode.seed).permutation(n)
        self.mul, self.inv = field(p)
        rows = list(checks(p, k))
        extra = self.length-n
        self.rows = rows
        self.base = len(rows)-extra
        matrix = np.zeros((self.base, n), int)
        for row, (cols, coeff) in zip(matrix, self.rows):
            row[cols] = coeff
        pivot = []
        for col in reversed(range(n)):
            r = len(pivot)
            candidates = np.flatnonzero(matrix[r:, col])
            if not len(candidates):
                continue
            i = r+candidates[0]
            matrix[[i, r]] = matrix[[r, i]]
            row = self.mul[matrix[r], self.inv[matrix[r, col]]]
            others = np.flatnonzero(matrix[:, col])
            matrix[others] ^= self.mul[matrix[others, col, None], row]
            matrix[r] = row
            pivot.append(col)
        self.pivot = pivot
        self.info = np.setdiff1d(np.arange(n), pivot)
        self.parity = matrix[:, self.info]
        self.extra = np.array([(*cols[:2], *self.mul[a[:2], self.inv[a[2]]])
                               for cols, a in rows[self.base:]]).T

    def positions(self, version):
        return (self.order+version*self.n) % self.length

    def encode(self, data, version):
        x = np.zeros(self.length, int)
        x[self.info] = labels(np.pad(data, (0, -len(data) % self.p)), self.p)
        x[self.pivot] = np.bitwise_xor.reduce(self.mul[self.parity, x[self.info]], axis=1)
        i, j, a, b = self.extra
        x[self.n:] = self.mul[a, x[i]] ^ self.mul[b, x[j]]
        return bits(x[self.positions(version)], self.p).ravel()

    def observe(self, soft, version):
        x = np.zeros((self.length, 1 << self.p))
        x[self.positions(version)] = soft
        return x

    def decode(self, x):
        q = 1 << self.p
        alphabet = np.arange(q)
        hadamard = 1. - 2*((bits(alphabet, self.p) @ bits(alphabet, self.p).T) % 2)
        rows = self.rows[:self.base] + [self.rows[self.base+i] for i in np.flatnonzero(x[self.n:].any(1))]
        degree = max(len(row) for row, _ in rows)
        r, j = np.where(np.arange(degree) < np.array([len(row) for row, _ in rows])[:, None])
        col = np.concatenate([row for row, _ in rows])
        coef = np.concatenate([a for _, a in rows])
        forward = self.mul[coef]
        inverse = self.mul[self.inv[coef]]
        index = np.arange(len(r))[:, None]
        transformed = np.ones((len(rows), degree, q))
        belief = x
        old = 0.
        for _ in range(35):
            hard = belief.argmax(axis=1)
            syndrome = np.zeros(len(rows), int)
            np.bitwise_xor.at(syndrome, r, self.mul[coef, hard[col]])
            if not syndrome.any():
                break
            logp = belief[col]-old
            prob = np.exp(np.maximum(logp-logp.max(axis=1, keepdims=True), -28))
            prob /= prob.sum(axis=1, keepdims=True)
            transformed[r, j] = prob[index, inverse] @ hadamard
            # Products excluding one edge, including when a transform is zero.
            prod = np.ones_like(transformed)
            prod[:, 1:] = np.cumprod(transformed[:, :-1], axis=1)
            prod[:, -2::-1] *= np.cumprod(transformed[:, :0:-1], axis=1)
            msg = (prod[r, j] @ hadamard)[index, forward]
            old = np.log(np.maximum(msg, 1e-12))
            belief = x.copy()
            np.add.at(belief, col, old)
        return bits(belief.argmax(axis=1)[self.info], self.p).ravel()[:self.k]
