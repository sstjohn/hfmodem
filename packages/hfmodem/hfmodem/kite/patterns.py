# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Aether tone sync patterns for wheel builds and source checkouts."""
from hashlib import sha256
from itertools import combinations
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

_DIGEST = '16e8c0d20a21b2fda258e1531619410d30e66a5140ec20c3e194598c0be93e7c'
_PACKAGED = Path(__file__).with_name('patterns.bin')

# Rejection sampling makes permutation batches consume varying numbers of draws.
# These are uint32 offsets from the seed for batches that accept at least one row.
_BATCH_OFFSETS = (
    0, 155556, 778464, 1401976, 2181209, 3272690, 4050817, 8255489,
    21809298, 50004665, 84582246, 88163123, 284760101, 351122938, 405797538,
)


def generate():
    """Keep Costas rows with at most two hits against any earlier shifted row."""
    accepted = []
    i, j, k = np.array(list(combinations(range(8), 3)), dtype=np.int32).T

    # Three hits at any time offset share two relative times and three tones.
    def triples(rows):
        a, b, c = (rows[:, index].astype(np.int32) for index in (i, j, k))
        return (((j - i) * 8 + k - i) * 16 + a) * 256 + b * 16 + c

    forbidden = np.zeros(64 * 16**3, dtype=bool)
    batch = np.broadcast_to(np.arange(16, dtype=np.int8), (8192, 16))
    for offset in _BATCH_OFFSETS:
        rng = np.random.Generator(np.random.PCG64(20260924).advance(offset // 2))
        if offset % 2:
            # Leave the upper half of the 64-bit word buffered.
            rng.integers(2**32, dtype=np.uint32)
        rows = rng.permuted(batch, axis=1)[:, :8]
        for lag in range(1, 7):
            delta = rows[:, lag:] - rows[:, :-lag]
            rows = rows[(np.diff(np.sort(delta, axis=1), axis=1) != 0).all(axis=1)]

        keys = triples(rows)
        for index in np.flatnonzero(~forbidden[keys].any(axis=1)):
            # An earlier acceptance in this batch may have ruled it out.
            if forbidden[keys[index]].any():
                continue
            row = rows[index]
            accepted.append(row.copy())
            if len(accepted) == 37:
                return np.array(accepted)
            shifted = row + np.arange(-8, 9)[:, None]
            valid = (shifted >= 0) & (shifted < 16)
            forbidden[triples(shifted)[valid[:, i] & valid[:, j] & valid[:, k]]] = True
    raise RuntimeError('Aether pattern search exhausted')


def _verified(data):
    if sha256(data).hexdigest() != _DIGEST:
        raise ValueError('Aether tone pattern digest mismatch')
    return np.frombuffer(data, dtype=np.int8).reshape(37, 8).astype(int)


def load():
    if _PACKAGED.is_file():
        return _verified(_PACKAGED.read_bytes())
    directory = Path(os.environ.get('HFMODEM_KITE_CACHE', Path.home() / '.cache/hfmodem/kite'))
    path = directory / f'{_DIGEST}.bin'
    try:
        return _verified(path.read_bytes())
    except (OSError, ValueError):
        pass

    data = generate().tobytes()
    patterns = _verified(data)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, delete_on_close=False) as temp:
            temp.write(data)
            temp.close()
            Path(temp.name).replace(path)
    except OSError:
        pass  # A read-only checkout can still use the in-memory table.
    return patterns


if __name__ == '__main__':
    import sys

    if len(sys.argv) == 1:
        load()
    else:
        data = generate().tobytes()
        _verified(data)
        Path(sys.argv[1]).write_bytes(data)
