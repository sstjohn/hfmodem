# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Version 1 indexed randomness. No NumPy random-generator defaults.

Philox4x32-10: counter words are low/high uint32 of the signed int64
Box–Muller pair index (two's complement), then SHA-256 words 2 and 3.
The key is SHA-256 words 0 and 1. Digest words are little endian. Uniforms
are (word + 0.5)/2**32 from output words 0/1. Even normal indices use cosine,
odd indices sine. Negative indices supply stationary prehistory. All floating
operations are binary64; portable replay compares floats with tolerance.
"""
import hashlib
import json
import numpy as np

SCHEMA = 'hfinterop.channel/1'
MASK = np.uint64(0xffffffff)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('ascii')


def key_for(**fields):
    required = {'root_seed_hex', 'realization_group', 'replicate', 'direction', 'component', 'quadrature'}
    if set(fields) != required:
        raise ValueError('component key fields differ from channel/1')
    return hashlib.sha256(canonical(dict(schema=SCHEMA, **fields))).hexdigest()


def philox(counter, key):
    c = np.asarray(counter, dtype=np.uint64).copy()
    k0, k1 = map(int, key)
    for _ in range(10):
        a, b = c[..., 0] * np.uint64(0xd2511f53), c[..., 2] * np.uint64(0xcd9e8d57)
        c = np.stack(((b >> np.uint64(32)) ^ c[..., 1] ^ np.uint64(k0), b & MASK,
                      (a >> np.uint64(32)) ^ c[..., 3] ^ np.uint64(k1), a & MASK), axis=-1)
        k0, k1 = (k0 + 0x9e3779b9) & 0xffffffff, (k1 + 0xbb67ae85) & 0xffffffff
    return c


def normal(key, start, count):
    if count == 0:
        return np.empty(0)
    if count < 0 or not -(2**62) <= start < start + count < 2**62:
        raise ValueError('normal index outside signed counter domain')
    words = np.frombuffer(bytes.fromhex(key), dtype='<u4').astype(np.uint64)
    lo, hi = start // 2, (start + count + 1) // 2
    index = np.arange(lo, hi, dtype=np.int64).view(np.uint64)
    counters = np.stack((index & MASK, index >> np.uint64(32),
                         np.full(len(index), words[2]), np.full(len(index), words[3])), axis=-1)
    raw = philox(counters, words[:2])
    u = (raw[:, :2].astype(float) + .5) / 4294967296.
    radius, angle = np.sqrt(-2 * np.log(u[:, 0])), 2*np.pi*u[:, 1]
    pairs = np.column_stack((radius * np.cos(angle), radius * np.sin(angle))).ravel()
    return pairs[start - 2*lo:start - 2*lo + count]
