# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Cell order, phase rotation and tone pattern generators."""
from functools import cache
from itertools import islice
from math import isqrt
from random import Random

import numpy as np


def xor_stream(state, width=32):
    mask = (1 << width)-1
    down, up = (17, 5) if width == 32 else (7, 17)
    while True:
        state ^= (state << 13) & mask
        state ^= state >> down
        state ^= (state << up) & mask
        yield state


def split_stream(seed):
    mask = (1 << 64)-1
    x = 0x6D6572637572793A ^ seed
    while True:
        x = (x+0x9E3779B97F4A7C15) & mask
        z = ((x ^ (x >> 30))*0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27))*0x94D049BB133111EB) & mask
        yield z ^ (z >> 31)


@cache
def permutation(n):
    rng = xor_stream(0x9E3779B97F4A7C15, 64) if n == 1600 else xor_stream(0x2545F491 ^ n)
    order = list(range(n))
    for i in range(n-1, 0, -1):
        j = next(rng) % (i+1)
        order[i], order[j] = order[j], order[i]
    return np.array(order)


def gray(n):
    i = np.arange(n)
    return i ^ (i >> 1)


def labels(bits, w):
    return np.packbits(np.asarray(bits, np.uint8).reshape(-1, w), axis=1).ravel() >> (8-w)


@cache
def points(w):
    if w == 2:
        return np.array([1, 1j, -1j, -1])
    if w == 4:
        q = points(2).conj()
        sign = np.where(q.real == 0, -1j, 1j)
        return (q[:, None]*np.column_stack((np.ones(4), 2+sign, 2-sign, np.full(4, 3)))).ravel()/np.sqrt(5)
    axis = (np.argsort(gray(8))*2-7)/np.sqrt(42)
    return (axis[:, None]+1j*axis).ravel()


@cache
def phase_plan(mode):
    n, m = mode.carriers, mode.marker
    cover = np.empty((n, 3), int)
    data = np.ones((n, 3), bool)
    data[0] = False
    for c in range(3):
        rng = xor_stream(0x9E3779B9 ^ ((393 if m == 24 else 0)+7919*c+1))
        cover[:, c] = [x & 15 for x in islice(rng, n)]
        at = ((6*np.arange(m)+3+2*c)*(n-2)//(6*m)) % (n-2)
        data[2+at, c] = False
    return cover, data


@cache
def bookend(mode, closing=False):
    r = 3 if closing else 2
    sequence = []
    for _ in range(mode.carriers*(mode.rows-1)*mode.w):
        r = (1103515245*r+12345) % 32768
        sequence.append(r > 16384)
    return labels(sequence, mode.w)


@cache
def positions(mode):
    m = mode.marker//mode.w
    marker = (np.arange(m)+1)*(mode.carriers+1)//mode.w
    slots = np.delete(np.arange(mode.cells), marker)
    step = int(len(slots)/1.62)+1
    while any(step % i == 0 for i in range(2, isqrt(step)+1)):
        step += 1
    return marker, slots, np.arange(len(slots))*step % len(slots)


def markers(mode, tables):
    word = tables.get("T4")
    bits = np.zeros(mode.marker, np.uint8)
    bits[:24] = word[:mode.marker]
    if mode.name != "DATAC1" and "N" not in mode.name:
        bits[-24:] = word
    return labels(bits, mode.w)


def pilot_signs():
    a, b = 1, 1023 << 20
    for i in range(45):
        a = 40014*a % 2147483563
        b = 40692*b % 2147483399
        if i:
            yield 1 if (a-b-1) % 2147483562 < 1073741781 else -1


def marker_word():
    for half, cycles in ((2, 1), (1, 2), (4, 2)):
        yield from ([1]*half+[0]*half)*cycles


OPEN = 4+8*np.array([0, 2, 1, 3])
CLOSE = (OPEN+8) % 32


def pattern(tones):
    return (np.tile(tones, 2)+13*np.arange(16)) % 32


def agrees(a, b, limit):
    i, j = np.indices((16, 16))
    delta = a[:, None]-b
    mask = abs(delta) <= 4
    if a is b:
        mask &= i != j
    return np.bincount(((i-j+15)*9+delta+4)[mask]).max(initial=0) > limit


def fixed_patterns(rows):
    return [pattern(row) for row in rows]+[np.tile(x, 4) for x in (OPEN, CLOSE)]


def allowed(candidate, strict, others):
    return (not agrees(candidate, candidate, 3)
            and not any(agrees(candidate, other, 3) for other in strict)
            and not any(agrees(candidate, other, 4) for other in others))


@cache
def reserved_tones():
    rows = [tuple(2*(a*pow(g, j, 17) % 17-1) for j in range(8))
            for a, g in ((5, 5), (7, 7), (1, 6))]
    strict = fixed_patterns(rows)
    accepted = []
    rng = Random(20261005)
    while len(accepted) < 12:
        pool = list(range(32))
        row = []
        for size in range(32, 24, -1):
            while (index := rng.getrandbits(size.bit_length())) >= size:
                pass
            row.append(pool[index])
            pool[index] = pool[size-1]
        candidate = pattern(row)
        if allowed(candidate, strict, accepted):
            rows.append(tuple(row))
            accepted.append(candidate)
    return tuple(rows)


@cache
def patterns(seed, tables=None):
    if tables is None:
        from .tables import TABLES
        tables = TABLES
    rng = split_stream(seed)
    rows = tables.get("T5")
    strict = fixed_patterns(rows[:3])
    others = [pattern(row) for row in rows[3:]]
    accepted = []
    for _ in range(100000):
        pool = list(range(32))
        for i in range(8):
            j = i+next(rng) % (32-i)
            pool[i], pool[j] = pool[j], pool[i]
        candidate = pattern(pool[:8])
        if not allowed(candidate, strict, others):
            continue
        strict.append(candidate)
        accepted.append(candidate)
        if len(accepted) == 2:
            return tuple(accepted)
    raise ValueError("no Mercury tone pair found with this T5")
