# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Natural-order polar blocks with a reflected check and xorshift gather."""
from functools import cache
import math
import os

import numpy as np

try:
    from hfmodem.core._dsp import polar_list
except ImportError:
    polar_list = None

HEADER = 0xA8F4
DATA = 0x8F6E37A0
_DESIGN = {
    1024: (33, 34, 36, 39, 40),
    1368: (19, 20, 21, 23, 24),
    1536: (11, 12, 15, 15, 17),
    1704: (7, 8, 9, 11, 11),
    512: (50, 52, 54, 56, 58),
}


@cache
def positions(n, k):
    if n == 256:
        p = .5
    elif k in (288, 1408):
        p = math.exp(-1)
    else:
        p = _DESIGN[(k - 32) * 2048 // n][n.bit_length() - 12] / 100
    z = np.array([p])
    while z.size < n:
        z = np.stack((z * (2 - z), z * z), axis=1).ravel()
    return np.sort(z.argsort(kind="stable")[:k])


def _shifts(state, mask, a, b, c, count):
    for _ in range(count):
        state ^= (state << a) & mask
        state ^= state >> b
        state ^= (state << c) & mask
        yield state


@cache
def gather(n):
    b, c = ((1, 2), (3, 5), (1, 3), (3, 4), (1, 4), (1, 9), (5, 10), (1, 3))[n.bit_length()-9]
    return np.array([0, *_shifts(1, n - 1, 1, b, c, n - 1)])


@cache
def _mask(length):
    return bytes(x & 255 for x in _shifts(2463534242, 0xffffffff, 13, 17, 5, length))


def whiten(data):
    return (int.from_bytes(data, "little") ^ int.from_bytes(_mask(len(data)), "little")
            ).to_bytes(len(data), "little")


@cache
def _table(poly):
    table = []
    for value in range(256):
        for _ in range(8):
            value = (value >> 1) ^ (poly if value & 1 else 0)
        table.append(value)
    return table


def crc(data, poly):
    table = _table(poly)
    value = 0
    for b in data:
        value = (value >> 8) ^ table[(value ^ b) & 255]
    return value


def transform(bits):
    h = 1
    while h < bits.shape[-1]:
        pairs = bits.reshape(-1, 2, h)
        pairs[:, 0] ^= pairs[:, 1]
        h *= 2
    return bits


def encode(data, n):
    if n == 256:
        data += crc(data, HEADER).to_bytes(2, "little")
    else:
        data = whiten(data)
        data += crc(data, DATA).to_bytes(4, "little")
    bits = np.zeros(n, np.uint8)
    bits[positions(n, len(data) * 8)] = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    return transform(bits)[gather(n)]


def _paths(llr, frozen, cost, limit):
    """Return encoded decisions, their incoming path indices and total costs."""
    h = len(frozen) // 2
    if frozen.all():
        cost = cost - np.minimum(llr, 0).sum(axis=1)
        return np.zeros(llr.shape, np.int8), np.arange(len(cost)), cost
    if not h:
        x = llr[:, 0]
        both = np.r_[cost - np.minimum(x, 0), cost + np.maximum(x, 0)]
        best = both.argsort(kind="stable")[:limit]
        return (best[:, None] >= len(cost)).astype(np.int8), best % len(cost), both[best]
    a, b = llr[:, :h], llr[:, h:]
    left = np.copysign(np.minimum(abs(a), abs(b)), a*b)
    u, i, cost = _paths(left, frozen[:h], cost, limit)
    v, j, cost = _paths(b[i] + (1-2*u)*a[i], frozen[h:], cost, limit)
    return np.concatenate((u[j] ^ v, v), axis=1), i[j], cost


def decode(soft, size, limit=32, *, allow_zero=False):
    n = len(soft)
    header = n == 256
    check = 2 if header else 4
    idx = positions(n, (size + check) * 8)
    frozen = np.ones(n, bool)
    frozen[idx] = False
    llr = np.empty(n, np.float32)
    llr[gather(n)] = soft
    hard = transform((llr < 0).astype(np.uint8))

    def checked(candidates):
        for row in np.packbits(candidates[:, idx], axis=1, bitorder="little"):
            data = row.tobytes()
            if (header or allow_zero or any(data)) and not crc(data, HEADER if header else DATA):
                return data[:size] if header else whiten(data[:size])
        return None

    if not hard[frozen].any() and llr.all():
        return checked(hard[None])
    if polar_list and os.environ.get("HFMODEM_NATIVE") != "0":
        for count in (1, limit):
            raw = polar_list(llr, frozen.tobytes(), count)
            words = np.frombuffer(raw, np.uint8).copy().reshape(-1, n)
            result = checked(transform(words))
            if result is not None or limit == 1:
                return result
        return None
    words, _, cost = _paths(llr[None], frozen, np.zeros(1), limit)
    return checked(transform(words[cost.argsort()]))
