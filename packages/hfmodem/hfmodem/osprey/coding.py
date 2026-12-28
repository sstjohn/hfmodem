# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Systematic accumulator codes and soft parity constraints."""
from functools import cached_property
from hashlib import sha256
from itertools import chain, pairwise
import json
import multiprocessing
from pathlib import Path
import random
import signal
import sys
from tempfile import NamedTemporaryFile
from threading import Thread
from time import monotonic

import numpy as np

from .profile import MODES
from .tables import TABLES


def cyclic(n, k, groups):
    rows = [[] for _ in range(n-k)]
    length = k // len(groups)
    step = {800: 6, 9720: 18, 10800: 15}[k]
    for i, offsets in enumerate(groups):
        for j in range(length):
            for offset in offsets:
                rows[(offset + step*j) % len(rows)].append(i*length + j)
    return rows


def grow(n, k):
    choose = random.Random(1).choice
    m = n-k
    # Project the bipartite graph onto checks, preserving discovery order.
    adjacent = [[i-1, i+1] for i in range(m)]
    adjacent[0] = [1]
    adjacent[-1] = [m-2]
    rows = [[] for _ in range(m)]
    degree = [1] + [2]*(m-1)
    for bit in range(k):
        selected = []
        for _ in range(6 if n == 648 else 3):
            layer = selected or range(m)
            if selected:
                seen = [False]*m
                for i in selected:
                    seen[i] = True
                left = m-len(selected)
                while True:
                    fresh = []
                    for i in layer:
                        for other in adjacent[i]:
                            if not seen[other]:
                                seen[other] = True
                                fresh.append(other)
                    # Choose among the checks that discovered the final layer.
                    left -= len(fresh)
                    if not left:
                        break
                    layer = fresh
            least = min(map(degree.__getitem__, layer))
            row = choose([i for i in layer if degree[i] == least])
            selected.append(row)
            degree[row] += 1
            rows[row].append(bit)
        for i in selected:
            adjacent[i].extend(j for j in selected if i != j)
    return rows


def construct(k):
    engine = np.random.MT19937()
    engine.state = np.random.RandomState(5489).get_state()
    rng = np.random.Generator(engine)
    end = 0

    def draws(offset):
        nonlocal end
        # Each double uses two words. Count the whole block, including unused draws.
        engine.random_raw(2*(offset-end), output=False)
        end = offset
        while True:
            end += 8192
            yield from rng.random(8192).tolist()

    stream = draws({256: 287396327, 1024: 8202, 4096: 0}[k])

    def pick(count):
        return int(next(stream)*count)

    def mix(order):
        for _ in order:
            i, j = pick(len(order)), pick(len(order))
            order[i], order[j] = order[j], order[i]

    checks = []
    for turn in range(2 if k == 256 else 1):
        pool = list(range(k))
        shifts = []
        for _ in range({256: 2, 1024: 4, 4096: 3}[k]):
            i = pick(len(pool))
            shifts.append(turn-1-pool[i] if k == 256 else pool[i]+1)
            pool[i] = pool[-1]
            pool.pop()
        checks.extend({(i+s) % k for s in shifts} for i in range(k))

    m = len(checks)
    bits = list(range(k))
    for order in (checks, bits, checks, checks):
        mix(order)
    remap = np.argsort(bits).tolist()
    checks = [{remap[b] for b in row} for row in checks]
    changed = True
    while changed:
        changed = False
        for i in range(m-1):
            if not checks[i].isdisjoint(checks[i+1]):
                distance = 3 + (int(3*next(stream)+.5) if k == 1024 else 0)
                j = i + (distance if i < m//2 else -distance)
                checks[i+1], checks[j] = checks[j], checks[i+1]
                changed = True

    uses = [set() for _ in bits]
    for i, row in enumerate(checks):
        for b in row:
            uses[b].add(i)

    def add(start, stop, count):
        for b in range(start, stop):
            used = uses[b]
            neighbours = set().union(*(checks[i] for i in used))
            for _ in range(count):
                while True:
                    i = pick(m)
                    if i-1 not in used and i+1 not in used and checks[i].isdisjoint(neighbours):
                        break
                used.add(i)
                neighbours.update(checks[i])
                checks[i].add(b)

    if k == 1024:
        stream = draws(24784)
        add(0, 100, 10)
        stream = draws(359690204)
        add(100, 200, 10)
        add(200, 230, 20)
        stream = draws(585835108)
        add(229, 235, 30)
    elif k == 4096:
        stream = draws(183997602)
        add(0, 1, 5)
        add(1, 500, 10)
    return [sorted(row) for row in checks]


_BUILD_TIMEOUT = 20
_graphs = {}
BUILT = Path(__file__).with_name("graphs.dat")
# The JSON rows are positional, so their order is part of the generator identity.
_SLOW = sorted({(m.n, m.k) for m in MODES.values() if m.n not in (1600, 16200)})
_GENERATOR = sha256(Path(__file__).read_bytes() + repr(_SLOW).encode()).digest()


def _cache_path():
    from hfmodem.core.paths import cache_dir

    return cache_dir() / "osprey" / f"graphs-{_GENERATOR.hex()}.dat"


def _read(path):
    try:
        data = path.read_bytes()
        body = data[32:]
        if data[:32] != sha256(_GENERATOR + body).digest():
            return {}
        graphs = {}
        for (n, k), rows in zip(_SLOW, json.loads(body), strict=True):
            if len(rows) != n-k or not all(rows):
                return {}
            if any(type(bit) is not int or not 0 <= bit < k for row in rows for bit in row):
                return {}
            graphs[n, k, TABLES] = Code(k, rows)
        return graphs
    except (OSError, ValueError, TypeError, RecursionError):
        return {}


def _load():
    graphs = _read(BUILT) or _read(_cache_path())
    for key, graph in graphs.items():
        _graphs.setdefault(key, graph)
    return bool(graphs)


def _write(path, graphs):
    rows = [graphs[n, k, TABLES].rows for n, k in _SLOW]
    body = json.dumps(rows, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as f:
        f.write(sha256(_GENERATOR + body).digest() + body)
        f.close()
        Path(f.name).replace(path)


def _remember(graph, tables=TABLES):
    key = graph.n, graph.k, tables
    saved = _graphs.setdefault(key, graph)
    if saved is not graph or (graph.n, graph.k) not in _SLOW:
        return saved
    # The last graph may arrive from the child or be built by Session.prepare.
    if all((n, k, TABLES) in _graphs for n, k in _SLOW):
        try:
            _write(_cache_path(), _graphs)
        except OSError:
            pass
    return saved


def _build(pairs, pipe):
    from hfmodem.core import childproc

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    childproc.end_with_owner()
    try:
        childproc.lower_priority(19)
    except PermissionError:
        pass
    with pipe:
        for n, k in pairs:
            pipe.send(_generate(n, k))


def _start(child):
    from hfmodem.core import childproc

    if not hasattr(signal, "pthread_sigmask"):
        return childproc.start_single_threaded(child)
    # The child inherits the mask through imports, before _build can ignore SIGINT.
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGINT])
    try:
        childproc.start_single_threaded(child)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def _receive(reader):
    try:
        while True:
            _remember(reader.recv())
    except (EOFError, OSError):
        # Session.prepare builds any graph that did not arrive.
        pass


def prepare_graphs(waves, stopping):
    # T2 is cheap to expand. Custom T1 sources belong to the caller.
    pairs = []
    for wave in waves:
        n, k = wave.mode.n, wave.mode.k
        if n == 16200 or (n == 1600 and wave.tables is not TABLES):
            continue
        if (n, k, TABLES) not in _graphs and (n, k) not in pairs:
            pairs.append((n, k))
    if not pairs or stopping.is_set() or _load():
        return

    ctx = multiprocessing.get_context("spawn")
    try:
        reader, writer = ctx.Pipe(duplex=False)
    except OSError:
        return
    with reader, writer:
        child = ctx.Process(target=_build, args=(pairs, writer), daemon=True)
        try:
            _start(child)
        except (OSError, RuntimeError, AssertionError):
            child.close()
            return
        deadline = monotonic() + _BUILD_TIMEOUT
        writer.close()
        # A readable pipe may hold only part of a graph, leaving recv blocked.
        receiver = Thread(target=_receive, args=(reader,))
        try:
            receiver.start()
            while child.is_alive() and not stopping.is_set():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    child.kill()
                    break
                child.join(min(.05, remaining))
        finally:
            if stopping.is_set() and child.is_alive():
                child.terminate()
            child.join(.5)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()
            if receiver.is_alive():
                receiver.join()


def code(n, k, tables=TABLES):
    if n not in (1600, 16200):
        tables = TABLES
    key = n, k, tables
    if key in _graphs or ((n, k) in _SLOW and _load()):
        return _graphs[key]
    return _remember(_generate(n, k, tables), tables)


def _generate(n, k, tables=TABLES):
    if n == 1600:
        rows = cyclic(n, k, tables.get("T1"))
    elif n == 16200:
        rows = cyclic(n, k, tables.get("T2")[k])
    elif n in (768, 2048, 8192):
        rows = construct(k)
    else:
        rows = grow(n, k)
    return Code(k, rows)


class Code:
    def __init__(self, k, rows):
        self.k = k
        self.n = k+len(rows)
        self.bits = np.array(list(chain.from_iterable(rows)))
        self.start = np.cumsum([0] + list(map(len, rows[:-1])))
        full = [row + list(range(max(k, k+i-1), k+i+1)) for i, row in enumerate(rows)]
        self.edges = np.array(list(chain.from_iterable(full)))
        self.index = np.repeat(np.arange(len(rows)), list(map(len, full)))
        self.offset = np.cumsum([0] + list(map(len, full[:-1])))

    @cached_property
    def rows(self):
        bits = self.bits.tolist()
        starts = self.start.tolist() + [len(bits)]
        return [bits[i:j] for i, j in pairwise(starts)]

    def encode(self, info):
        padded = np.ones(self.n, np.uint8)
        padded[:len(info)] = info
        sums = np.bitwise_xor.reduceat(padded[self.bits], self.start)
        padded[self.k:] = np.bitwise_xor.accumulate(sums)
        return np.r_[info, padded[self.k:]]

    def decode(self, llr, iterations=32, hopeless=1.):
        """Positive log odds favour zero. Shortened variables are known ones.

        A word with more than `hopeless` of its checks unmet after 12 rounds is given up."""
        length = len(llr) - (self.n-self.k)
        prior = np.insert(np.asarray(llr, float).clip(-24, 24), length, [-100.]*(self.k-length))
        edges, rows, offsets = self.edges, self.index, self.offset
        posterior = prior
        old = 0.
        for step in range(iterations):
            hard = posterior < 0
            unmet = np.bitwise_xor.reduceat(hard[edges], offsets)
            if not unmet.any() or step == 12 and unmet.mean() > hopeless:
                break
            incoming = posterior[edges] - old
            signs = incoming < 0
            negative = signs ^ np.bitwise_xor.reduceat(signs, offsets)[rows]
            magnitude = abs(incoming)
            low = np.minimum.reduceat(magnitude, offsets)
            ties = magnitude == low[rows]
            unique = ties & (np.add.reduceat(ties, offsets)[rows] == 1)
            second = np.minimum.reduceat(np.where(unique, np.inf, magnitude), offsets)
            old = np.where(negative, -.82, .82) * np.where(unique, second[rows], low[rows])
            posterior = prior + np.bincount(edges, old, minlength=self.n)
        return np.packbits(posterior[:length] < 0).tobytes()


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else _cache_path()
    if len(sys.argv) > 1 or not _read(target):
        _write(target, {(n, k, TABLES): _generate(n, k) for n, k in _SLOW})
