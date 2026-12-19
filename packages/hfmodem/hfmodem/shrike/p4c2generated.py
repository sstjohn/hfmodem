# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Seed-only higher-LONG C2 construction with a persistent, validated cache.

Prewarm before time-sensitive use: ``python -m hfmodem.shrike.p4c2generated``.
Cold construction needs a C compiler and can take minutes. No permutation or
correction-swap resource is an input. Cache identity includes constructor source
and the complete ordered recipe; partial runs never publish a cache entry.
"""
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
import json
from numbers import Integral
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .c2proof.__main__ import HERE, RECIPES, compile_c, run_generator, values

PROPOSALS = {
    2484: (2086673504, 2933968110),
    4140: (76502223,),
    8280: (34201459,),
    12420: (34201459, 49674980),
    16560: (33968144,),
    20700: (34201459, 49674980, 180811634),
}
DEFAULT_SIZES = (4140, 8280, 12420, 16560, 20700)


@contextmanager
def _lock(path):
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.write(b'\0')
            stream.flush()
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(.1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _identity(size):
    seed, calls = RECIPES[size]
    return dict(seed=seed, calls=[list(c) for c in calls],
                source_sha256=sha256((HERE / 'cml/cml_generate.c').read_bytes()).hexdigest(),
                method='cached', format=1)


def _validate(record, size, identity):
    if record['identity'] != identity:
        raise ValueError('C2 cache recipe mismatch')
    raw = bytes.fromhex(record['u16le'])
    order = values(raw, size)
    if sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('C2 cache digest mismatch')
    stages = record['stages']
    if (len(stages) != len(identity['calls']) or any(
            r.get('status') != 'complete' or
            (r.get('n'), r.get('s'), r.get('swaps')) != tuple(call) or
            r.get('pairs') != pairs
            for r, call, pairs in zip(stages, identity['calls'], PROPOSALS[size]))):
        raise ValueError('C2 constructor did not complete the specified recipe')
    if size != 2484:
        from .p4c2 import TABLE_SHA256
        if record['sha256'] != TABLE_SHA256[size]:
            raise ValueError('generated C2 identity mismatch')
    return np.frombuffer(np.asarray(order, dtype=np.intp).tobytes(), dtype=np.intp)


def _entry(size):
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, Integral) or size not in PROPOSALS:
        raise ValueError('unsupported generated C2 size')
    size = int(size)
    identity = _identity(size)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(os.environ.get('HFMODEM_C2_CACHE',
                                    str(Path.home() / '.cache/hfmodem/c2')))
    target = directory / f'{size}-{key}.json'
    return identity, target


@cache
def _load(target, size):
    return _validate(json.loads(target.read_text()), size, _identity(size))


def cached(size):
    _, target = _entry(size)
    try:
        _load(target, int(size))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def generate(size, *, overwrite=False):
    """Load or construct one recipe; overwrite explicitly regenerates a cache."""
    identity, target = _entry(size)
    directory = target.parent
    directory.mkdir(parents=True, exist_ok=True)
    with _lock(target.with_suffix('.lock')):
        if target.exists() and not overwrite:
            return _validate(json.loads(target.read_text()), size, identity)
        with tempfile.TemporaryDirectory(prefix='generate-', dir=directory) as temp:
            binary = Path(temp) / ('cml_generate.exe' if os.name == 'nt' else 'cml_generate')
            compile_c(os.environ.get('CC', 'cc'), HERE / 'cml/cml_generate.c', binary)
            result, stages, seconds = run_generator(
                binary, 'cached', identity['seed'], identity['calls'], 0)
            if result.returncode:
                raise RuntimeError(f'C2 generation failed: {stages}')
            record = dict(identity=identity, stages=stages, seconds=seconds,
                          sha256=sha256(result.stdout).hexdigest(), u16le=result.stdout.hex())
            order = _validate(record, size, identity)
            pending = Path(temp) / 'complete.json'
            pending.write_text(json.dumps(record, sort_keys=True) + '\n')
            os.replace(pending, target)
            return order


def permutation(size):
    _, target = _entry(size)
    # Rule 1 / cache gate: construction during a link misses slots;
    # higher-level negotiation has no stock tape. Only the offline CLI builds.
    try:
        return _load(target, int(size))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f'C2 permutation {size} is not cached; prewarm offline') from error


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes', type=int, nargs='*', default=DEFAULT_SIZES)
    parser.add_argument('--overwrite', action='store_true', help='regenerate existing cache entries')
    parser.add_argument('--check', action='store_true', help='check cache entries without constructing')
    args = parser.parse_args()
    if args.check and args.overwrite:
        parser.error('--check cannot be combined with --overwrite')
    if any(size not in PROPOSALS for size in args.sizes):
        parser.error('unsupported generated C2 size')
    if args.check:
        ready = [cached(size) for size in args.sizes]
        for size, found in zip(args.sizes, ready):
            print(f'N={size} cached={"yes" if found else "no"}', flush=True)
        return 0 if all(ready) else 1
    for size in args.sizes:
        started = time.monotonic()
        order = generate(size, overwrite=args.overwrite)
        print(f'N={size} bijection={len(order)} seconds={time.monotonic()-started:.3f}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
