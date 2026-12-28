# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF binary LDPC protograph and circulant shifts.

Generation uses a C11 compiler for the PEXIT iterations. Packaged and
cached integers are verified on every load.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from ctypes import CDLL, POINTER, c_double, c_int, c_char_p
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from math import copysign, floor, inf, sqrt
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock

import numpy as np

from . import draft

PARITY = (
    ((16, 1), (17, 0)),
    ((16, 0), (17, 0), (18, 0)),
    ((18, 0), (19, 0)),
    ((16, 1), (19, 0)),
) + tuple(((16+r, 0),) for r in range(4, 50))
DIGEST = 'd390dd77ed169f36cb27bfb4204ef410eeb23b1d8091a1a4788c02986de1e737'
PACKAGED = Path(__file__).with_name('assets') / 'tables.json'
_LOAD_LOCK = Lock()


class NoCompiler(RuntimeError):
    def __init__(self):
        super().__init__(f'Install an hfmodem release wheel or {"clang" if os.name == "nt" else "a C11 compiler"} to use Ion HF.')


def _compiler_command(library):
    source = Path(__file__).resolve().with_name('pexit.c')
    compiler = shlex.split(os.environ.get('CC', 'clang' if os.name == 'nt' else 'cc'))
    flags = ['-std=c11', '-O3', '-ffp-contract=off', '-shared']
    if os.name != 'nt':
        flags.append('-fPIC')
    return [*compiler, *flags, str(source), '-o', str(library)] + ([] if os.name == 'nt' else ['-lm'])


@contextmanager
def _kernel():
    with TemporaryDirectory() as folder:
        library = Path(folder) / ('pexit.dll' if os.name == 'nt' else 'pexit.so')
        try:
            subprocess.run(_compiler_command(library), check=True, cwd=folder, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise NoCompiler() from error
        kernel = CDLL(str(library))
        try:
            kernel.prepare.restype = None
            kernel.prepare()
            kernel.information.argtypes = (c_double,)
            kernel.information.restype = c_double
            kernel.decide.argtypes = (c_int, c_int, c_char_p, c_char_p, c_double, POINTER(c_double))
            yield kernel
        finally:
            if os.name == 'nt':
                from _ctypes import FreeLibrary
                FreeLibrary(kernel._handle)


def _sigma(db):
    return sqrt(8 * 10**(db / 10))


def _bin(db):
    return int(copysign(floor(abs(100*db) + .5), db))


def _edges(rows):
    cols = bytes(c for r, row in enumerate(rows) for c in (*row, *dict(PARITY[r])))
    indices = bytes(r for r, row in enumerate(rows) for _ in range(len(row) + len(PARITY[r])))
    return indices, cols


class _Search:
    def __init__(self, kernel):
        self.kernel = kernel
        self.gaps = []
        self.capacity_gap = self.rounding_gap = self.flip_gap = inf
        self.capacity_nonzero = inf

    def _limit(self, count):
        rate = 16 / (count + 14)
        lo, hi = -20., 20.
        for _ in range(60):
            mid = (lo + hi)/2
            capacity = self.kernel.information(_sigma(mid))
            gap = abs(capacity-rate)/rate
            self.capacity_gap = min(self.capacity_gap, gap)
            if gap:
                self.capacity_nonzero = min(self.capacity_nonzero, gap)
            if capacity < rate:
                lo = mid
            else:
                hi = mid
        return (lo + hi)/2

    def _new_gaps(self):
        self.gaps.append((c_double*2)(1, 1))
        return self.gaps[-1]

    def _score(self, limit, indices, cols, gaps, cutoff=None):
        count = indices[-1]+1

        def passes(db):
            s = _sigma(db)
            return self.kernel.decide(count, len(cols), indices, cols, s*s, gaps)

        lo, hi = limit, limit + (6 if count == 4 else 3)
        # A threshold above the last competitive bin cannot win.
        if cutoff is not None and not passes(cutoff):
            return inf
        if not passes(hi):
            return inf
        while hi-lo > .005:
            mid = (lo+hi)/2
            if passes(mid):
                hi = mid
            else:
                lo = mid
        return hi

    def core(self):
        limit = self._limit(4)
        gaps = self._new_gaps()
        rng = draft.SplitMix(0x4845524D45530001)
        minimum = [1, 1] + [3]*14
        best = inf
        for _ in range(4):
            score = inf
            while score == inf:
                matrix = [[bool(rng.next() % 4) for _ in minimum] for _ in range(4)]
                for c, needed in enumerate(minimum):
                    while sum(row[c] for row in matrix) < needed:
                        matrix[rng.next() % 4][c] = True
                rows = [[c for c, bit in enumerate(row) if bit] for row in matrix]
                score = self._score(limit, *_edges(rows), gaps)
            while True:
                degree = Counter(c for row in rows for c in row)
                lowest = inf
                for r, row in enumerate(rows):
                    for c, needed in enumerate(minimum):
                        if c in row and degree[c] == needed:
                            continue
                        trial = rows.copy()
                        trial[r] = sorted(set(row) ^ {c})
                        value = self._score(limit, *_edges(trial), gaps)
                        if value < lowest:
                            lowest, move = value, trial
                self.flip_gap = min(self.flip_gap, abs(lowest - (score-.002))/abs(score-.002))
                if lowest >= score - .002:
                    break
                score, rows = lowest, move
            if score < best:
                best, winner = score, rows
        return winner

    def extend(self, rows, candidates, pool, workers):
        limit = self._limit(len(rows)+1)
        # Pair limits and tie-break degrees count only stored edges.
        degree = Counter(c for row in rows for c in row)
        pairs = Counter(pair for row in rows for pair in combinations(row, 2))
        indices, cols = _edges(rows)
        r = len(rows)
        # Retain the last competitive endpoint of each scoring bin, using
        # the same midpoint arithmetic as the ten bisections in _score.
        grid = [limit, limit+3]
        for _ in range(10):
            grid = [v for a, b in zip(grid, grid[1:]) for v in (a, (a+b)/2)] + [grid[-1]]
        endpoints = {_bin(db): db for db in grid}
        for db in grid[1:]:
            distance = abs(100*db - floor(100*db) - .5)
            self.rounding_gap = min(self.rounding_gap, distance/abs(100*db))
        best = (inf,)
        lock = Lock()

        # The place in the list settles ties, so the order of the threads does not.
        def search(places):
            nonlocal best
            gaps = self._new_gaps()
            for place in places:
                row = candidates[place]
                if any(pairs[pair] >= (6 if pair == (0, 1) else 10) for pair in combinations(row, 2)):
                    continue
                secondary = len(row), sum(degree[c] for c in row), place
                cutoff, leader = None, best
                if leader != (inf,):
                    target = leader[0] - (secondary > leader[1:])
                    if target not in endpoints:
                        continue
                    cutoff = endpoints[target]
                score = self._score(limit, indices + bytes([r])*(len(row)+1),
                                    cols + bytes([*row, 16+r]), gaps, cutoff)
                if score == inf:
                    continue
                with lock:
                    best = min(best, (_bin(score), *secondary))

        list(pool.map(search, (range(i, len(candidates), workers) for i in range(workers))))
        rows.append(candidates[best[-1]])


def _candidates():
    for mask in range(4):
        prefix = [c for c in range(2) if mask & (1 << c)]
        for a in range(2, 20):
            yield prefix + [a]
            for b in range(a+1, 20):
                yield prefix + [a, b]
                for c in range(b+1, 20):
                    yield prefix + [a, b, c]


def _lift(base, size, seed):
    rows = [dict(row) for row in PARITY]
    columns = [{} for _ in range(66)]
    for r, row in enumerate(rows):
        for c, shift in row.items():
            columns[c][r] = shift

    draws = np.arange(sum(map(len, base)) * (size-1), dtype=np.uint64)
    words = draft.m64(seed + draws * np.uint64(0x9E3779B97F4A7C15))
    random = iter(words.tolist())
    order = list(range(size))
    cycles = [0, 0, 0]
    for r, row in enumerate(base):
        for c in row:
            four, six = [0]*size, [0]*size
            # Only assigned edges appear in the two adjacency maps.
            for a, ac in columns[c].items():
                for x, ax in rows[a].items():
                    if x == c:
                        continue
                    if x in rows[r]:
                        four[(ac-ax + rows[r][x]) % size] += 1
                    for b, bx in columns[x].items():
                        if b == a or b == r:
                            continue
                        for y, ry in rows[r].items():
                            if y != x and y in rows[b]:
                                six[(ac-ax + bx-rows[b][y] + ry) % size] += 1
            for i in range(size-1, 0, -1):
                j = next(random) % (i+1)
                order[i], order[j] = order[j], order[i]
            doubled = four[size//2:] + four[:size//2]
            shift = min(order, key=lambda v: (four[v], six[v]+doubled[v]))
            rows[r][c] = columns[c][r] = shift
            # Each cycle closes once, on its last assigned edge.
            cycles[0] += four[shift]
            cycles[1] += doubled[shift]
            cycles[2] += six[shift]
    return tuple(cycles), [[rows[r][c] for c in row] for r, row in enumerate(base)]


def generate():
    """Return the three integer tables and minimum relative decision margins."""
    workers = os.process_cpu_count() or 1
    with _kernel() as kernel, ThreadPoolExecutor(workers) as pool:
        search = _Search(kernel)
        base = search.core()
        candidates = list(_candidates())
        while len(base) < 50:
            search.extend(base, candidates, pool, workers)
        margins = dict(capacity=search.capacity_gap, capacity_nonzero=search.capacity_nonzero,
                       flip=search.flip_gap, rounding=search.rounding_gap,
                       success=min(gaps[0] for gaps in search.gaps) / (1-1e-6),
                       stall=min(gaps[1] for gaps in search.gaps) / 1e-9)
    tables = {'BASE': base}
    for size, seed in ((90, 0x4845524D4553107C), (16, 0x4845524D45531040)):
        tables[f'SHIFT_{size}'] = _lift(base, size, seed)[1]
    return tables, margins


def _verified(tables):
    data = json.dumps(tables, sort_keys=True, separators=(',', ':')).encode()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError('Ion HF LDPC table digest mismatch')
    return tables


def load():
    with _LOAD_LOCK:
        return _load()


@cache
def _load():
    from hfmodem.core.paths import cache_dir

    return _read(PACKAGED) or _read_or_generate(cache_dir() / 'kahu' / 'tables.json')


def _read(target):
    try:
        return _verified(json.loads(target.read_bytes()))
    except (OSError, ValueError, TypeError):
        return None


def _read_or_generate(target):
    if cached := _read(target):
        return cached
    tables = _verified(generate()[0])
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile('w', dir=target.parent, delete_on_close=False) as f:
            json.dump(tables, f)
            f.close()
            Path(f.name).replace(target)
    except OSError:
        pass
    return tables


def package(target, provided=None):
    data = _verified(json.loads(provided.read_bytes())) if provided else load()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, sort_keys=True, separators=(',', ':')), encoding='ascii')
    _verified(json.loads(target.read_bytes()))
