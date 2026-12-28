# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Seed-only higher-LONG C2 tables: packaged with a wheel, or cached from an offline build.

A wheel carries SL6-10, generated when it was built, and needs nothing more. A
source checkout prewarms with ``python -m hfmodem.shrike.p4c2generated``.
Construction needs a C compiler. No permutation or correction-swap resource is an
input. Table identity includes constructor source and the complete ordered
recipe; partial runs never publish a table.
"""
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
import json
from numbers import Integral
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

from .c2proof.__main__ import RECIPES, SOURCE, compile_c, run_generator, values

PROPOSALS = {
    2484: (2086673504, 2933968110),
    4140: (76502223,),
    8280: (34201459,),
    12420: (34201459, 49674980),
    16560: (33968144,),
    20700: (34201459, 49674980, 180811634),
}
DEFAULT_SIZES = (4140, 8280, 12420, 16560, 20700)
PACKAGED = Path(__file__).resolve().with_name('assets')
UNUSABLE = (OSError, ValueError, KeyError, TypeError, AttributeError)
NO_COMPILER = 3


class NoCompiler(RuntimeError):
    """The constructor could not be compiled here."""


class Unavailable(ValueError):
    """Neither the package nor the user cache has a usable table."""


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
                source_sha256=sha256(SOURCE.read_bytes()).hexdigest(), format=1)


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
    data = target.read_bytes()
    if target.suffix == '.z':
        try:
            data = zlib.decompress(data)
        except zlib.error as error:
            raise ValueError(f'C2 table does not inflate: {error}') from error
    return _validate(json.loads(data), size, _identity(size))


def _table(size, directory=None):
    return (PACKAGED if directory is None else Path(directory)) / f'c2-{size}.table.z'


def packaged(size, directory=None):
    """Why the packaged table cannot be used, or None when it can."""
    try:
        _load(_table(size, directory), size)
    except FileNotFoundError:
        return 'missing'
    except UNUSABLE as error:
        return f'damaged: {error}'
    return None


def cached(size):
    """Whether a table is available without constructing it: packaged, or in the user cache."""
    try:
        permutation(size)
    except Unavailable:
        return False
    return True


def package(directory, *, timeout=None):
    """Write the SL6-10 tables a wheel carries, generating those not already there."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    deadline = None if timeout is None else time.monotonic() + timeout
    for size in DEFAULT_SIZES:
        if packaged(size, directory) is None:
            continue
        table = _table(size, directory)
        table.unlink(missing_ok=True)
        generate(size, timeout=None if deadline is None else max(0, deadline - time.monotonic()))
        record = json.loads(_entry(size)[1].read_text())
        # Without the timings, one recipe always packs to the same record.
        record = dict({k: record[k] for k in ('identity', 'sha256', 'u16le')},
                      stages=[{k: r[k] for k in ('status', 'n', 's', 'swaps', 'pairs')}
                              for r in record['stages']])
        pending = table.with_suffix('.partial')
        pending.write_bytes(zlib.compress(json.dumps(record, sort_keys=True).encode(), 9))
        os.replace(pending, table)
        if problem := packaged(size, directory):
            raise ValueError(f'packaged C2 table {size} {problem}')


def generate(size, *, overwrite=False, timeout=None):
    """Load or construct one recipe; overwrite explicitly regenerates a cache.

    `timeout` bounds the constructor, in seconds."""
    identity, target = _entry(size)
    directory = target.parent
    directory.mkdir(parents=True, exist_ok=True)
    with _lock(target.with_suffix('.lock')):
        if target.exists() and not overwrite:
            return _validate(json.loads(target.read_text()), size, identity)
        with tempfile.TemporaryDirectory(prefix='generate-', dir=directory) as temp:
            binary = Path(temp) / ('s_random.exe' if os.name == 'nt' else 's_random')
            try:
                compile_c(os.environ.get('CC', 'cc'), binary)
            except (OSError, subprocess.CalledProcessError) as error:
                raise NoCompiler(f'C2 generation needs a working C compiler (cc, or CC): {error}') from error
            raw, stages = run_generator(binary, identity['seed'], identity['calls'], timeout=timeout)
            record = dict(identity=identity, stages=stages,
                          sha256=sha256(raw).hexdigest(), u16le=raw.hex())
            order = _validate(record, size, identity)
            pending = Path(temp) / 'complete.json'
            pending.write_text(json.dumps(record, sort_keys=True) + '\n')
            os.replace(pending, target)
            return order


def prepare():
    """Build the SL6-10 tables this install lacks, before a call would be held to SL5."""
    if all(map(cached, DEFAULT_SIZES)):
        return
    print('Building the PACTOR-4 speed tables. This happens once and takes about 15 seconds.',
          file=sys.stderr, flush=True)
    try:
        for size in DEFAULT_SIZES:
            if not cached(size):
                generate(size, overwrite=True, timeout=120)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f'PACTOR-4 is limited to SL5: {error}\nTo build the tables, run: '
              f'{sys.executable} -m hfmodem.shrike.p4c2generated', file=sys.stderr, flush=True)


def permutation(size):
    """The packaged table, else the user cache's."""
    _, target = _entry(size)
    size = int(size)
    # Rule 1 / cache gate: construction during a link misses slots;
    # higher-level negotiation has no stock tape. Only the offline CLI builds.
    try:
        return _load(_table(size), size)
    except UNUSABLE:
        pass
    try:
        return _load(target, size)
    except UNUSABLE as error:
        raise Unavailable(f'C2 permutation {size} is not cached; prewarm offline') from error


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes', type=int, nargs='*')
    parser.add_argument('--all', action='store_true', help='every recipe, including the research-only 2484')
    parser.add_argument('--overwrite', action='store_true', help='regenerate existing cache entries')
    parser.add_argument('--check', action='store_true', help='check cache entries without constructing')
    parser.add_argument('--package', type=Path, metavar='DIR',
                        help='write the SL6-10 tables a wheel carries into DIR; with --check, only validate them')
    parser.add_argument('--timeout', type=float, metavar='SECONDS',
                        help='give up when all sizes together take longer')
    args = parser.parse_args()
    if args.check and args.overwrite:
        parser.error('--check cannot be combined with --overwrite')
    if args.all and args.sizes:
        parser.error('choose explicit sizes or --all')
    if args.package and (args.all or args.sizes or args.overwrite):
        parser.error('--package always takes the SL6-10 sizes')
    args.sizes = args.sizes or (tuple(PROPOSALS) if args.all else DEFAULT_SIZES)
    if any(size not in PROPOSALS for size in args.sizes):
        parser.error('unsupported generated C2 size')
    if args.package:
        if not args.check:
            package(args.package, timeout=args.timeout)
        problems = [packaged(size, args.package) for size in args.sizes]
        for size, problem in zip(args.sizes, problems):
            print(f'N={size} packaged={problem or "yes"}', flush=True)
        return 1 if any(problems) else 0
    if args.check:
        ready = [cached(size) for size in args.sizes]
        for size, found in zip(args.sizes, ready):
            print(f'N={size} cached={"yes" if found else "no"}', flush=True)
        return 0 if all(ready) else 1
    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    for size in args.sizes:
        started = time.monotonic()
        order = generate(size, overwrite=args.overwrite,
                         timeout=None if deadline is None else max(0, deadline - started))
        print(f'N={size} bijection={len(order)} seconds={time.monotonic()-started:.3f}', flush=True)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except NoCompiler as error:
        print(error, file=sys.stderr)
        raise SystemExit(NO_COMPILER)
