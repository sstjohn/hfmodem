# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Tables read from recordings that ship with the program: read the audio, keep the result."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import md5
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import paths

_DEPTH = {1: 8, 4: 16}      # a frame's code for its sample size


def flac(data: bytes) -> tuple[int, np.ndarray]:
    """Sample rate and samples of a mono FLAC file with verbatim blocks of one size, at most 128 of them."""
    try:
        return _flac(data)
    except (IndexError, KeyError) as exc:
        raise ValueError('damaged FLAC recording') from exc


def _flac(data: bytes) -> tuple[int, np.ndarray]:
    info = int.from_bytes(data[18:26], 'big')
    rate, channels, depth, length = info >> 44, (info >> 41 & 7) + 1, (info >> 36 & 31) + 1, info & (1 << 36) - 1
    if data[:8] != b'fLaC\x80\0\0\x22' or channels != 1 or depth not in _DEPTH.values():
        raise ValueError('not a mono FLAC recording of 8 or 16 bits')
    at, parts = 42, []
    while at < len(data):
        head = data[at:at + 5]
        size_code, rate_code = head[2] >> 4, head[2] & 15
        if (head[:2] != b'\xff\xf8' or size_code not in (6, 7) or rate_code > 12
                or _DEPTH[head[3] >> 1] != depth or head[4] > 127):
            raise ValueError('damaged FLAC recording')
        size = int.from_bytes(data[at + 5:at + size_code]) + 1
        at += size_code + (rate_code == 12)     # one or two bytes of size, and one of rate, after five fixed ones
        kind = data[at + 1]
        if kind & 0xfe != 2:
            raise ValueError('a FLAC block is not verbatim')
        at += 2
        spare = 9 - data[at].bit_length() if kind & 1 else 0        # low bits that are always zero, counted in unary
        width = depth - spare
        end = at + -(-(spare + size * width) // 8)
        bits = np.unpackbits(np.frombuffer(data[at:end], np.uint8))[spare:spare + size * width]
        if len(bits) != size * width:
            raise ValueError('damaged FLAC recording')
        values = bits.reshape(size, width) @ (1 << np.arange(width)[::-1])
        parts.append((values - ((values >> width - 1) << width)) << spare)
        at = end + 2
    samples = np.concatenate(parts or [np.zeros(0, int)]).astype(f'<i{depth // 8}')
    if len(samples) != length or md5(samples, usedforsecurity=False).digest() != data[26:42]:
        raise ValueError('damaged FLAC samples')
    return rate, samples


def kept(name: str, verified: Callable, work: Callable[[], list]):
    """The table in the user's cache, or read anew and put there. `verified` returns a table or raises."""
    target = paths.cache_dir() / name
    try:
        return verified(json.loads(target.read_bytes()))
    except (OSError, ValueError, TypeError):
        pass
    table = verified(work())
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile('w', dir=target.parent, delete_on_close=False) as file:
            json.dump(table, file)
            file.close()
            Path(file.name).replace(target)
    except OSError:
        pass
    return table
