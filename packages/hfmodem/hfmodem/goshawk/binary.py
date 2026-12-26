# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Punctured polar codes and lifted binary parity checks."""
from functools import cache
from math import ceil, exp, pi, sqrt

import numpy as np

if __package__ == 'goshawk':  # Isolated wheel build
    from core.base_graphs import BG1, BG2
else:
    from hfmodem.core.base_graphs import BG1, BG2
from .draw import Draw
from .modes import label_order


def _phi(x):
    if x < 10:
        return exp(-.4527*x**.86 + .0218)
    return sqrt(pi/x)*exp(-x/4)*(1-10/(7*x))


@cache
def _left(a, b):
    if min(a, b) <= 0:
        return 0.
    target = 1 - (1-_phi(a))*(1-_phi(b))
    lo, hi = 0., 1e4
    for _ in range(80):
        mid = (lo+hi)/2
        if _phi(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def _reliability(row):
    if len(row) == 1:
        return row
    h = len(row)//2
    pairs = list(zip(row[:h], row[h:]))
    return _reliability([_left(a, b) for a, b in pairs]) + _reliability([a+b for a, b in pairs])


def transform(x):
    width = 1
    while width < len(x):
        pair = x.reshape(-1, 2*width)
        pair[:, :width] ^= pair[:, width:]
        width *= 2
    return x


class Polar:
    def __init__(self, mode):
        self.length = 1 << (mode.n-1).bit_length()
        reverse = np.array([int(f'{i:0{(self.length-1).bit_length()}b}'[::-1], 2)
                            for i in range(self.length)])
        kept = np.flatnonzero(reverse >= self.length-mode.n)
        self.order = Draw(mode.seed).permutation(mode.n)
        self.places = kept[self.order]
        means = np.zeros(self.length)
        means[kept] = 4*10**(-.3)
        ranked = np.argsort(-np.array(_reliability(means.tolist())), kind='stable')[:mode.k]
        self.info = np.roll(ranked, -24)
        self.live = np.zeros(self.length, bool)
        self.live[self.info] = True

    def encode(self, data, version):
        x = np.zeros(self.length, 'B')
        x[self.info] = data
        return transform(x)[self.places]

    def observe(self, soft, version):
        x = np.zeros(self.length)
        x[self.places] = soft
        return x

    def decode(self, x):
        def visit(llr, live):
            if not live.any():
                return np.zeros(len(llr), 'B')
            if live.all():
                return (llr < 0).astype('B')
            h = len(llr)//2
            a, b = llr[:h], llr[h:]
            left = visit(np.logaddexp(0, a+b) - np.logaddexp(a, b), live[:h])
            right = visit(np.where(left, b-a, b+a), live[h:])
            return np.concatenate((left ^ right, right))

        return transform(visit(x, self.live))[self.info]


_SEEDS = {
    1: {36: 27, 72: 29, 104: 23, 144: 22, 160: 7},
    2: {26: 17, 32: 26, 40: 8, 44: 21, 48: 11, 60: 21, 64: 15, 72: 5,
        96: 30, 104: 15, 128: 2, 144: 0, 176: 4, 192: 30, 240: 9, 256: 0},
}


@cache
def shifts(graph, z):
    g, template = (22, BG1) if graph == 1 else (10, BG2)
    rng = Draw(_SEEDS[graph][z])
    long = graph == 2 and z in (44, 192, 240)
    rows = [{} for _ in template.splitlines()]
    cols = [{} for _ in range(g + len(rows))]
    free = []

    def insert(r, c, v):
        rows[r][c] = cols[c][r] = v

    for r, line in enumerate(template.splitlines()):
        if r >= 4:
            insert(r, g+r, 0)
        for entry in line.split():
            c = int(entry.split(':')[0])
            if r < 4 and c >= g:
                insert(r, c, int(c == g and r in (0, 3)))
            else:
                free.append((r, rng.random(), c))

    # A path between the endpoints determines the one shift that would close it.
    for r, _, c in sorted(free):
        cost = [rng.random()/2 for _ in range(z)]
        for a, ra in rows[r].items():
            for i, ia in cols[a].items():
                if i == r:
                    continue
                if c in rows[i]:
                    cost[(ra-ia+rows[i][c]) % z] += 1000000
                for b, ib in rows[i].items():
                    if b in (a, c):
                        continue
                    for j, jb in cols[b].items():
                        if j in (r, i):
                            continue
                        delta = ra-ia+ib-jb
                        if c in rows[j]:
                            cost[(delta+rows[j][c]) % z] += 4 if long else 1
                        if long:
                            for d, jd in rows[j].items():
                                if d in (a, b, c):
                                    continue
                                for k, kd in cols[d].items():
                                    if k not in (r, i, j) and c in rows[k]:
                                        cost[(delta+jd-kd+rows[k][c]) % z] += 1
        insert(r, c, cost.index(min(cost)))
    return np.array([[row.get(c, -1) for c in range(len(cols))] for row in rows])


class Parity:
    def __init__(self, mode):
        k, n = mode.k, mode.n
        graph = 2 if k <= 292 or k/n <= .67 else 1
        self.g = 22 if graph == 1 else 10
        need = 22 if graph == 1 else 10 if k > 640 else 9 if k > 560 else 8 if k > 192 else 6
        self.z = z = min(a*2**j for a in (2, 3, 5, 7, 9, 11, 13, 15) for j in range(8)
                         if need*a*2**j >= k)
        self.table = table = shifts(graph, z)
        self.length = table.shape[1]*z
        self.k = k
        self.mother = np.r_[2*z:k, self.g*z:self.length]
        used = max(4, ceil((n-k)/z)+2)
        weight = (table[:used] >= 0).sum(axis=0)[self.mother[:n]//z]
        rng = Draw(mode.seed)
        rank = np.lexsort(([rng.random() for _ in range(n)], -weight))
        self.order = np.empty((n//mode.q, mode.q), int)
        for group, bit in zip(np.split(rank, mode.q), label_order(mode.alphabet, k/n)):
            self.order[rng.permutation(len(group)), bit] = group
        self.order = self.order.ravel()
        r, c = np.where(table >= 0)
        self.starts = np.searchsorted(r, np.arange(len(table)))
        self.edges = c[:, None]*z + (np.arange(z)+table[r, c, None]) % z

    def positions(self, version):
        return self.mother[(self.order+version*len(self.order)) % len(self.mother)]

    def encode(self, data, version):
        x = np.zeros(self.length, 'B')
        x[:self.k] = data
        parity = x.reshape(-1, self.z)[self.g:]
        sums = np.bitwise_xor.reduceat(x[self.edges], self.starts, axis=0)
        parity[0] = np.bitwise_xor.reduce(sums[:4])
        for r in range(3):
            parity[r+1] = np.bitwise_xor.reduce(x[self.edges[self.starts[r]:self.starts[r+1]]], axis=0)
        parity[4:] = np.bitwise_xor.reduceat(x[self.edges], self.starts, axis=0)[4:]
        return x[self.positions(version)]

    def observe(self, soft, version):
        return np.bincount(self.positions(version), weights=soft, minlength=self.length)

    def decode(self, x):
        count = np.flatnonzero(x[self.g*self.z:])
        used = max(4, 1+count[-1]//self.z if count.size else 4)
        edges = self.edges[:self.starts[used] if used < len(self.starts) else None]
        starts = self.starts[:used]
        group = np.repeat(np.arange(used), np.diff(np.append(starts, len(edges))))
        prior = np.clip(x, -40, 40)
        prior[self.k:self.g*self.z] = 100
        belief = prior
        msg = 0.
        for _ in range(60):
            # Sum-product check update. Exclude the destination edge, including
            # when it is the only erasure in a punctured check.
            incoming = np.tanh(.5*(belief[edges]-msg))
            zero = incoming == 0
            incoming[zero] = 1
            product = np.multiply.reduceat(incoming, starts, axis=0)
            out = product[group]/incoming
            out[np.add.reduceat(zero, starts, axis=0)[group] > zero] = 0
            msg = 2*np.arctanh(np.clip(out, -1+1e-12, 1-1e-12))
            belief = prior + np.bincount(edges.ravel(), weights=msg.ravel(), minlength=self.length)
            if not np.logical_xor.reduceat(belief[edges] < 0, starts, axis=0).any():
                break
        return (belief[:self.k] < 0).astype('B')
