# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The generator flavors of a constants description, each expanded to the
arrays a ``tables`` description holds.

A flavor is a stream of draws and the order the tables take them in. Both
streams here are counter-addressable, so a permutation or a phase grid is drawn
in batches and the stream rewound to the draw that completed it.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import cache, lru_cache
import json
import re
from typing import NamedTuple

import numpy as np

from .bank import (BANDWIDTHS, CQ_SLOT, GRID480_ROWS, PHASES, UNKNOWN_PHASE, WHITENER_SEED, _freeze, _integer, _plain,
                   builtin_psk, generate_other, layouts, phase_array, range_text, ranges)

GENERATOR_FLAVORS = ('vb6-rnd', 'xara-keygen-v1')
RECORD_ORDERS = ('chan,turbo,other', 'turbo,chan,other')
KEYGEN_PARTS = ('tables-500', 'tables-2300', 'tables-2750', 'psk', 'ofdm', 'seed-offset')
KEYGEN_REQUIRED = frozenset({'psk', 'ofdm', 'seed-offset'})
KEYGEN_LABEL = 'xara-keying/1/'
_NAME = re.compile(r'[A-Za-z0-9._-]{1,64}')
_SEGMENT = re.compile(r'(?:(500|2300|2750)/r(?:0[0-9]|1[0-6])|cq)')
_XOR = re.compile(r'xor:(?:[0-9]|[1-9][0-9]|1[01][0-9]|12[0-7])')
_FIELDS = {'vb6-rnd': {'heads', 'segments', 'record_order', 'construction', 'mapping', 'phase', 'post',
                       'row_add', 'known'},
           'xara-keygen-v1': {'name', 'parts'}}
_U64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


class Expansion(NamedTuple):
    """What a generator draws: per bandwidth seventeen records or ``None`` (BW500
    slot 14 always ``None``), the cq readings, both phase grids with their
    resolutions, and what the flavor draws beyond tables."""
    records: Mapping
    cq: tuple
    ofdm: np.ndarray
    psk: np.ndarray
    ofdm_res: np.ndarray
    psk_res: np.ndarray
    derived: Mapping


# --------------------------------------------------------------------------- #
# Streams.
class _Stream:
    def draw(self, m):
        return int(self.take(1, m)[0])


class RndStream(_Stream):
    """A 24-bit linear congruential generator initialized with ``state``.
    Each draw advances the state, then scales the output using binary32
    multiplication."""

    def __init__(self, state):
        self.state, self.position = state, 0

    def take(self, count, m):
        from hfmodem.kestrel.rx import tablegen as tg
        a, c = tg._permutation_jumps()
        out = np.empty(count, np.int64)
        s = np.uint64(tg.jump(self.state, self.position))
        for lo in range(0, count, len(a)):
            n = min(len(a), count - lo)
            states = (a[:n] * s + c[:n]) & np.uint64(tg.MASK)
            out[lo:lo + n] = tg.draws(states, m)
            s = states[-1]
        self.position += count
        return out


def splitmix_draws(states, m):
    """``floor(x * m / 2**64)`` of the SplitMix64 output ``x`` mixed from each
    of ``states`` (``uint64``), exact for ``m < 2**32``."""
    with np.errstate(over='ignore'):
        z = (states ^ (states >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
        m = np.uint64(m)
        # In two 32-bit halves, so no product leaves 64 bits.
        hi, lo = z >> np.uint64(32), z & np.uint64(0xFFFFFFFF)
        return ((hi * m + ((lo * m) >> np.uint64(32))) >> np.uint64(32)).astype(np.int64)


class SplitMixStream(_Stream):
    """SplitMix64 from ``seed``: output i, from 1, mixes ``seed + i * gamma``,
    and ``draw(m)`` is ``floor(x * m / 2**64)``."""

    def __init__(self, seed):
        self.seed, self.position = np.uint64(seed), 0

    def take(self, count, m):
        i = np.arange(self.position + 1, self.position + 1 + count, dtype=np.uint64)
        self.position += count
        with np.errstate(over='ignore'):
            return splitmix_draws(self.seed + i * np.uint64(_GAMMA), m)


def fnv1a64(data: bytes, h=0xCBF29CE484222325) -> int:
    """FNV-1a of ``data``, continued from the hash ``h`` of what came before."""
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & _U64
    return h


def part_seed(part, name):
    return fnv1a64(f'{KEYGEN_LABEL}{part}/{name}'.encode('ascii'))


def permutation(n, stream):
    """``draw(n)`` until every value is seen, first occurrences kept; the stream
    is left just past the draw that completed it."""
    out, seen, k = np.empty(n, np.int64), np.zeros(n, bool), 0
    batch = max(n, 1024)
    while k < n:
        values = stream.take(batch, n)
        _, first = np.unique(values, return_index=True)
        new = np.sort(first[~seen[values[first]]])[:n - k]
        out[k:k + len(new)] = values[new]
        seen[values[new]] = True
        k += len(new)
        if k == n:
            stream.position -= batch - 1 - int(new[-1])
    return out


def draw_record(bw, slot, stream, order='chan,turbo,other'):
    l = layouts()[bw][slot]
    first, second = (l.n, l.k) if order == 'chan,turbo,other' else (l.k, l.n)
    a, b = permutation(first, stream), permutation(second, stream)
    chan, turbo = (a, b) if order == 'chan,turbo,other' else (b, a)
    return chan, turbo, generate_other(bw, slot, stream.draw)


# --------------------------------------------------------------------------- #
# Validation of a [generator] table.
def _seed(value, label):
    if isinstance(value, Mapping):
        # Generator entries require explicit states.
        raise ValueError(f'{label}: the {{ randomize = n }} spelling is not supported; give the state')
    return _integer(value, 2**24, label)


def _rows(value, rows, label, check):
    if not isinstance(value, list) or len(value) != rows:
        raise ValueError(f'{label}: expected {rows} rows')
    return [check(v, f'{label}[{i}]') for i, v in enumerate(value)]


def validate(flavor, generator):
    """``generator`` with its defaults filled in, refused unless it is a complete
    ``[generator]`` table for ``flavor``."""
    label = 'bank.toml generator'
    if flavor not in _FIELDS:
        raise ValueError(f'bank.toml flavor {flavor!r}: unknown flavor')
    if not isinstance(generator, Mapping):
        raise ValueError(f'{label}: expected a table')
    g = _plain(generator)
    if extra := set(g) - _FIELDS[flavor]:
        raise ValueError(f'{label}: unknown fields {sorted(extra)}')
    if flavor == 'xara-keygen-v1':
        name, parts = g.get('name'), g.get('parts')
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f'{label}.name: expected 1 to 64 characters of [A-Za-z0-9._-]')
        if not isinstance(parts, list) or not all(isinstance(p, str) for p in parts) or len(set(parts)) != len(parts):
            raise ValueError(f'{label}.parts: expected a list of distinct part names')
        if unknown := set(parts) - set(KEYGEN_PARTS):
            raise ValueError(f'{label}.parts: unknown parts {sorted(unknown)}')
        if missing := KEYGEN_REQUIRED - set(parts):
            raise ValueError(f'{label}.parts: missing required parts {sorted(missing)}')
        return _freeze(dict(name=name, parts=sorted(parts, key=KEYGEN_PARTS.index)))
    if g.get('construction') != 'reject' or g.get('mapping') != 'int129-b32':
        raise ValueError(f'{label}: construction must be "reject" and mapping "int129-b32"')
    heads = g.get('heads')
    if not isinstance(heads, Mapping) or set(heads) != set(map(str, BANDWIDTHS)):
        raise ValueError(f'{label}.heads: expected 500, 2300, 2750')
    heads = {bw: _seed(heads[bw], f'{label}.heads {bw}') for bw in map(str, BANDWIDTHS)}
    segments, seen = [], set()
    if not isinstance(g.get('segments', []), list):
        raise ValueError(f'{label}.segments: expected a list')
    for segment in g.get('segments', []):
        part = segment.get('part', '') if isinstance(segment, Mapping) else ''
        if (not isinstance(segment, Mapping) or set(segment) != {'part', 'state'} or not isinstance(part, str)
                or not _SEGMENT.fullmatch(part) or part in seen):
            raise ValueError(f'{label}.segments {part!r}: invalid or duplicate')
        seen.add(part)
        segments.append(dict(part=part, state=_seed(segment['state'], f'{label}.segments {part}')))
    order = g.get('record_order', RECORD_ORDERS[0])
    if order not in RECORD_ORDERS:
        raise ValueError(f'{label}.record_order: expected one of {RECORD_ORDERS}')
    phase = g.get('phase')
    if not isinstance(phase, Mapping) or set(phase) != {'ofdm', 'psk', 'order'} or phase['order'] != 'row-major':
        raise ValueError(f'{label}.phase: expected ofdm, psk and order = "row-major"')
    post = g.get('post', [])
    if not isinstance(post, list) or any(op != 'reverse' and not (isinstance(op, str) and _XOR.fullmatch(op))
                                         for op in post):
        raise ValueError(f'{label}.post: unsupported {post!r}')
    out = dict(heads=heads, segments=segments, record_order=order, construction='reject', mapping='int129-b32',
               phase=dict(ofdm=_seed(phase['ofdm'], f'{label}.phase ofdm'),
                          psk=_seed(phase['psk'], f'{label}.phase psk'), order='row-major'),
               post=list(post))
    for key in ('row_add', 'known'):
        table = g.get(key, {})
        if not isinstance(table, Mapping) or set(table) - set(PHASES):
            raise ValueError(f'{label}.{key}: expected a table of psk and ofdm rows')
        if table:
            out[key] = {}
            for name in (n for n in PHASES if n in table):
                rows, cols, _ = PHASES[name]
                check = ((lambda v, at: _integer(v, 128, at)) if key == 'row_add' else
                         (lambda v, at, cols=cols: range_text(ranges(v, cols, at))))
                out[key][name] = _rows(table[name], rows, f'{label}.{key}.{name}', check)
    return _freeze(out)


# --------------------------------------------------------------------------- #
# Expansion.
def expand(flavor, generator, draw=frozenset(BANDWIDTHS)) -> Expansion:
    """Everything ``generator`` draws under ``flavor``, the records of the
    bandwidths in ``draw`` only: an undrawn bandwidth's records are ``None``."""
    g = validate(flavor, generator)
    return _expand(flavor, json.dumps(_plain(g), sort_keys=True), frozenset(draw))


@lru_cache(maxsize=16)
def _expand(flavor, encoded, draw):
    g = json.loads(encoded)
    result = (_expand_rnd if flavor == 'vb6-rnd' else _expand_keygen)(g, draw)
    for a in result[2:6]:
        a.flags.writeable = False
    return result


def _empty():
    return {bw: [None] * len(layouts()[bw]) for bw in BANDWIDTHS}


def _settle_cq(records):
    cq = records[500][CQ_SLOT]
    records[500][CQ_SLOT] = None
    return () if cq is None else (cq,)


def _expand_rnd(g, draw):
    records, segments = _empty(), {s['part']: s['state'] for s in g['segments']}
    for bw in draw:
        stream = RndStream(g['heads'][str(bw)])
        for r in range(len(layouts()[bw])):
            part = 'cq' if (bw, r) == (500, CQ_SLOT) else f'{bw}/r{r:02d}'
            if part in segments:
                stream = RndStream(segments[part])
            records[bw][r] = draw_record(bw, r, stream, g['record_order'])
    phases = {}
    for name, (rows, cols, _) in PHASES.items():
        # Drawn in file order, row-major within each block, as the built-in scramble is.
        raw = RndStream(g['phase'][name]).take(rows * cols, 129).astype(np.uint8)
        a = phase_array(raw.tobytes(), name, name)
        for op in g['post']:
            a = a[:, ::-1] if op == 'reverse' else (a % 128) ^ int(op[4:])
        if name in g.get('row_add', {}):
            # Rows given constants are lattice integers, so a drawn 128 reads as 0.
            a = ((a.astype(np.int64) + np.asarray(g['row_add'][name])[:, None]) % 128).astype(np.uint8)
        res = np.full((rows, cols), 128, np.uint8)
        for row, text in enumerate(g.get('known', {}).get(name, ())):
            unknown = np.setdiff1d(np.arange(cols), sorted(ranges(text, cols, name)))
            a[row, unknown], res[row, unknown] = UNKNOWN_PHASE, 0
        phases[name], phases[f'{name}_res'] = a, res
    cq = _settle_cq(records)
    return Expansion(records, cq, phases['ofdm'], phases['psk'], phases['ofdm_res'], phases['psk_res'], {})


def _expand_keygen(g, draw):
    # Unverified against the generator's own output: whether the name is
    # case-folded, the record shapes and the draw order within a part.
    name, records = g['name'], _empty()
    for bw in BANDWIDTHS:
        part = f'tables-{bw}'
        if part in g['parts'] and bw in draw:
            stream = SplitMixStream(part_seed(part, name))
            records[bw] = [draw_record(bw, r, stream) for r in range(len(layouts()[bw]))]
    phases = {}
    for part, (rows, cols, _) in PHASES.items():
        a = SplitMixStream(part_seed(part, name)).take(rows * cols, 129).reshape(rows, cols)
        phases[part] = a.astype(np.uint8)
    offset = 1024 + SplitMixStream(part_seed('seed-offset', name)).draw(31000)
    cq = _settle_cq(records)
    full = {k: np.full(PHASES[k][:2], 128, np.uint8) for k in PHASES}
    return Expansion(records, cq, phases['ofdm'], phases['psk'], full['ofdm'], full['psk'],
                     dict(seed_offset=offset))


@cache
def builtin_generator():
    """The built-in bank's 24-bit linear congruential generator. Its PSK row constants and known
    columns turn its drawn PSK rows into the rows the built-in bank keys from,
    checked here against them."""
    from hfmodem.kestrel.rx import cq, tablegen as tg
    g = dict(heads={str(bw): getattr(tg, f'BW{bw}')[0][0] for bw in BANDWIDTHS},
             segments=[dict(part='cq', state=cq.CQ.seed)], record_order=RECORD_ORDERS[0],
             construction='reject', mapping='int129-b32',
             phase=dict(ofdm=WHITENER_SEED, psk=WHITENER_SEED, order='row-major'), post=[])
    drawn = expand('vb6-rnd', g, draw=()).psk.astype(np.int64)
    rows, res = builtin_psk()
    add = [0] * GRID480_ROWS + [c for c, _ in tg._GRID_LAW.values()]
    known = []
    for row, c in enumerate(add):
        cols = np.flatnonzero(res[row])
        if np.any((drawn[row, cols] + c) % 128 != rows[row, cols]):
            raise ValueError(f'psk row {row}: the built-in row is not the drawn row plus its constant')
        known.append(range_text(cols))
    return _freeze(dict(g, row_add=dict(psk=add), known=dict(psk=known)))
