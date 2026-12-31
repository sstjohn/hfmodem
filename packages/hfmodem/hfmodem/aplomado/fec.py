# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Lifted parity checks and interleaving for a whole burst."""
from functools import cache, lru_cache
import json
from math import gcd
from pathlib import Path

import numpy as np

_CODES = {24 * c['k_blocks']: c for c in
          json.loads(Path(__file__).with_name('ldpc-shifts.json').read_bytes())['codes'].values()}


@lru_cache(48)
def order(size, tag):
    step = max(1, size * (383, 383, 293, 417, 239)[tag] // 1000)
    while gcd(step, size) != 1:
        step += 1
    return (np.arange(size) * step + 73 * size * tag // 256) % size


@cache
def filler(rv):
    state = 0x4a80 ^ (rv * 0x1357)
    bits = np.empty(96 * 7, np.uint8)
    for i in range(bits.size):
        bit = (state >> 14 ^ state >> 13) & 1
        bits[i] = bit
        state = state << 1 & 0x7fff | bit
    return bits


@cache
def _rows(k, rv):
    matrix = _CODES[k][('base', 'ext1', 'ext2')[rv]]
    return [np.array([24 * col + (np.arange(24) + shift) % 24
                      for col, shift in enumerate(row) if shift >= 0], dtype=int).reshape(-1, 24) for row in matrix]


def encode(info, rv=0):
    """One row per codeword."""
    rows = _rows(info.shape[1], rv if rv in (1, 2) else 0)
    sums = np.stack([np.bitwise_xor.reduce(info[:, row], axis=1) for row in rows], axis=1)
    if rv in (1, 2):
        return sums.reshape(len(info), 288)
    first = np.bitwise_xor.reduce(sums, axis=1)
    sums[:, 0] ^= np.roll(first, -1, axis=1)
    sums[:, len(rows) // 2] ^= first
    rest = np.bitwise_xor.accumulate(sums[:, :-1], axis=1)
    return np.hstack((info, first, rest.reshape(len(info), -1)))


@cache
def _graph(k, extensions):
    """Check edges sorted by check number. Extension bits have degree one."""
    rows = []
    p = np.arange(k, 576).reshape(-1, 24)
    m = len(p)
    for r, info in enumerate(_rows(k, 0)):
        parity = [p[r] if r else np.roll(p[0], -1),
                  p[r+1] if r < m-1 else np.roll(p[0], -1)]
        if r == m // 2:
            parity.append(p[0])
        rows.append(np.vstack([info, *parity]).T)
    for i, rv in enumerate(extensions):
        extra = np.arange(288).reshape(12, 24) + 576 + 288*i
        for info, parity in zip(_rows(k, rv), extra):
            rows.append(np.vstack((info, parity)).T)
    degree = np.repeat([row.shape[1] for row in rows], 24)
    index = np.repeat(np.arange(len(degree)), degree)
    return np.concatenate([r.ravel() for r in rows]), index, np.cumsum(degree) - degree


def decode(k, soft, extensions=()):
    """Positive LLRs favour zero. Return the best hard decision even on a failed check."""
    var, check, start = _graph(k, extensions)
    channel = np.clip(soft, -30., 30.)
    belief = channel
    message = 0.
    best, errors = None, len(start) + 1
    for _ in range(45):
        hard = belief < 0
        missed = np.count_nonzero(np.bitwise_xor.reduceat(hard[var], start))
        if missed < errors:
            errors, best = missed, hard[:k]
            if not missed:
                break
        # Product of the other edges' tanh(LLR/2) at each check.
        v = np.tanh(.5 * (belief[var] - message))
        v = np.where(abs(v) < 1e-10, 1e-10, v)
        other = np.multiply.reduceat(v, start)[check] / v
        message = 2 * np.arctanh(np.clip(other, -.99999999, .99999999))
        belief = channel + np.bincount(var, message, len(channel))
    return np.packbits(best).tobytes()


def undo(soft, tag):
    out = np.empty_like(soft)
    out[order(len(soft), tag)] = soft
    return out
