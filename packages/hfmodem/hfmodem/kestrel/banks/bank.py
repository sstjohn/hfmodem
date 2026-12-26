# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A constants description: every per-variant constant a VARA HF waveform
draws on, as one directory, in one of three flavors.

``bank.toml`` names the flavor. A ``tables`` description holds the tables in
binary form:

* ``records-500.bin``, ``records-2300.bin``, ``records-2750.bin``: seventeen
  records per bandwidth, each its channel permutation, its turbo permutation
  and its ``other`` placement values, then a CRC-16/GENIBUS. Slot 14 of the
  BW500 file is the ``cq`` record.
* ``ofdm-phase.bin`` and ``psk-phase.bin``: the OFDM cell scramble and the PSK
  de-rotation grid, one phase byte (``k`` of ``2*pi*k/128``) per cell.
* optional ``ofdm-phase.res`` and ``psk-phase.res``: per cell, the modulus a
  phase is known to (128 exact, 64/32/16 a residue, 0 unknown).
* optional ``cq-second.bin``: the cq record's second reading, while two
  readings both decode every frame heard.
* optional ``whitener.bin``: explicit whitener bits in place of a generator state.

A description using a 24-bit linear congruential generator or SplitMix64 holds
a ``[generator]`` table instead, expanded at load by :mod:`.flavors`. Every flavor carries
``[control]`` and may carry ``[headers]`` and ``[[vector]]`` test vectors,
whose audio lives under ``vectors/``. Every flavor expands to the same
:class:`Bank`, and its digest covers the expanded constants.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from hashlib import sha256
import binascii
import json
from pathlib import Path
import os
import re
import secrets
import struct
import shutil
import tempfile
from types import MappingProxyType
import tomllib

import numpy as np

FORMAT = 2
FLAVORS = ('tables', 'vb6-rnd', 'xara-keygen-v1')
CARRIES = ('fixed-50', 'whole-seed')
CALL_KEY = 'crc16-genibus+g'
CALL_KEYS = (CALL_KEY,)
BANDWIDTHS = (500, 2300, 2750)
SLOTS = 17
CQ_SLOT = 14
WHITENER_SEED = 29318
#: (rows, symbols, split) of each phase grid; a grid's file holds the columns
#: before ``split`` for every row, then the rest.
PHASES = {'ofdm': (128, 469, 409), 'psk': (13, 471, 411)}
RESOLUTIONS = (0, 16, 32, 64, 128)
#: The PSK rows the BW500 base level's grid480 reference is drawn from.
GRID480_ROWS = 2
PROVENANCE = ('measured', 'generated')
UNKNOWN_PHASE = 255
HEADER_KINDS = ('cq', 'beacon', 'ui1', 'ui4')
HEADER_TONES = frozenset({74} | {50 + 14 * p + 2 * d for p in (0, 1) for d in range(7)})


class Undecodable(ValueError):
    """A frame the bank in effect cannot decode: a table it needs is absent or
    not known exactly."""


def readonly(value, dtype=np.int32):
    # Backed by immutable bytes, so not even the owner can make it writeable.
    a = np.asarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _integer(value, limit, label):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError(f'{label} must be an integer in [0, {limit})')
    return value


def ranges(text, limit, label):
    """The indices a range list such as ``"0-3,5"`` names."""
    if not isinstance(text, str):
        raise ValueError(f'{label}: expected a range list')
    out = set()
    for token in text.split(',') if text.strip() else ():
        match = re.fullmatch(r'\s*(\d+)(?:-(\d+))?\s*', token)
        if not match:
            raise ValueError(f'{label}: invalid range {token!r}')
        lo, hi = int(match[1]), int(match[2] or match[1])
        if not 0 <= lo <= hi < limit:
            raise ValueError(f'{label}: range {token!r} out of bounds')
        out.update(range(lo, hi + 1))
    return out


def range_text(indices):
    runs, indices = [], sorted(indices)
    for i in indices:
        if runs and runs[-1][1] == i - 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return ','.join(str(a) if a == b else f'{a}-{b}' for a, b in runs)


# --------------------------------------------------------------------------- #
# Record layouts: what a slot's permutations and placement values describe.
@dataclass(frozen=True)
class Layout:
    n: int
    k: int
    kind: str           # 'fsk' index record, 'psk' tone record, 'ofdm' or 'qam'
    symbols: int
    carriers: int = 1
    markers: int = 24
    first: int = 0
    span: int = 0
    step: int = 1
    bps: int = 2

    @property
    def other_len(self):
        return (3 * (self.symbols - 1) + 24 if self.kind == 'fsk' else
                self.carriers * (self.markers + self.symbols - 1))

    @property
    def references(self):
        inc = np.float32(self.symbols - 2) / np.float32(24)
        acc, rows = np.float32(1), []
        for _ in range(24):
            acc = np.float32(acc + inc)
            rows.append(int(acc) - 2)
        return np.array(rows)


@cache
def layouts():
    from hfmodem.kestrel.rx import cq, tablegen as tg
    out = {}
    for bw in BANDWIDTHS:
        specs = [row[1:] for row in tg._SPECS[f'bw{bw}']]
        if bw == 500:
            specs += [(1724, 856), (cq.CQ.coded_bits, cq.CQ.information_bits), (2145, 1704), (2145, 1704)]
        elif bw == 2300:
            specs += [(2145, 1704)]
        rows = []
        for r, (n, k) in enumerate(specs):
            if r < (3 if bw == 500 else 4) or (bw, r) == (500, CQ_SLOT):
                symbols = (125, 229, 227 if bw == 500 else 229, 396)[r] if r < 4 else cq.CQ.columns + 1
                first, span = ({500: ((54, 21), (27, 11), (27, 11)),
                                2300: ((33, 64), (17, 32), (17, 32), (9, 16)),
                                2750: ((24, 80), (12, 40), (12, 40), (6, 20))}[bw][r]
                               if r < 4 else (54, 21))
                step = 1 if (bw == 500 and r in (1, 2)) or r == 3 else 2
                rows.append(Layout(n, k, 'fsk', symbols, first=first, span=span,
                                   step=step, bps=4 if bw != 500 and r in (2, 3) else 3))
            elif (f'bw{bw}', r) in tg._TONE or (bw, r) == (500, 13):
                nc, markers, cols = tg._TONE.get((f'bw{bw}', r), (2, 18, 449))
                rows.append(Layout(n, k, 'psk', cols + 2, nc, markers))
            else:
                extra = (bw == 500 and r >= 15) or (bw, r) == (2300, 16)
                first, nc, markers = (27, 11, 4) if extra else {
                    500: (27, 11, 4), 2300: (8, 49, 1), 2750: (3, 59, 1)}[bw]
                qam = extra or r >= {500: 11, 2300: 14, 2750: 15}[bw]
                rows.append(Layout(n, k, 'qam' if qam else 'ofdm',
                                   51 if extra else 155 if qam else 150, nc, markers, first))
        out[bw] = tuple(rows)
    return MappingProxyType(out)


@cache
def top(bw):
    """The highest host level kestrel renders at ``bw``: one record per level."""
    from hfmodem.kestrel.rx import tablegen as tg
    return len(tg._SPECS[f'bw{bw}'])


def tables_to_other(bw, slot, tables):
    l = layouts()[bw][slot]
    if l.kind == 'fsk':
        bases = np.asarray(tables['hop_bases'])
        classes = np.asarray(tables['reference_classes'])
        flags = np.zeros((l.symbols - 1, 2), dtype=np.int32)
        flags[l.references, 0] = 1
        flags[l.references, 1] = classes * (2**l.bps // 8)
        return readonly(np.concatenate((bases, l.references + 2, flags.ravel())))
    rows = np.asarray(tables['marker_rows'])
    mask = np.zeros((l.carriers, l.symbols - 1), dtype=np.int32)
    for c, row in enumerate(rows):
        mask[c, row - 2] = 1
    return readonly(np.concatenate((rows.ravel(), mask.ravel())))


def other_to_tables(bw, slot, other, label=None):
    """The placement tables a record's ``other`` values encode, checked for
    every redundancy the layout carries. ``label`` names the record in errors."""
    l = layouts()[bw][slot]
    label = f'{label or f"{bw}/r{slot:02d}"} other'
    other = np.asarray(other)
    if other.dtype.kind not in 'iu' or other.shape != (l.other_len,):
        raise ValueError(f'{label}: expected {l.other_len} values')
    if l.kind == 'fsk':
        size = l.symbols - 1
        bases, refs = other[:size], l.references
        q = bases - l.first - ((np.arange(size) + 1) % 2 if l.step > 1 else 0)
        m = l.span // l.step + 1 if l.step > 1 else l.span
        bad = np.flatnonzero((q < 0) | (q % l.step != 0) | (q // l.step >= m))
        if len(bad):
            raise ValueError(f'{label}: hop base cell {bad[0]} outside generation range')
        flags = other[size + 24:].reshape(size, 2)
        scale = 2**l.bps // 8
        classes = flags[refs, 1] // scale
        if np.any((classes < 0) | (classes > 7)):
            raise ValueError(f'{label}: reference class outside 0..7')
        result = dict(hop_bases=bases, reference_classes=classes)
        allocation = l.first + (bases - l.first) % l.span
        reference_bins = l.first + (bases[refs] - l.first + l.step * scale * classes) % l.span
        base_bins = allocation.copy()
        base_bins[refs] = reference_bins
        result.update(allocation=allocation, references=refs, reference_bins=reference_bins,
                      base_bins=base_bins, map1=flags[:, 0], map2=flags[:, 1])
    else:
        rows = other[:l.carriers * l.markers].reshape(l.carriers, l.markers)
        for c, row in enumerate(rows):
            if l.kind == 'qam':
                q = row - 3 - (l.first + c) % 2
                good = (q >= 0) & (q % 8 == 0) & (q // 8 < (l.symbols - 3) // 8)
            else:
                good = (row >= 5) & (row < l.symbols - 3)
            if not good.all() or len(set(map(int, row))) != l.markers:
                raise ValueError(f'{label}: marker row {c} violates lattice/minimum gap')
        result = dict(marker_rows=rows)
        if l.kind == 'psk':
            result['tone_pilots'] = np.sort(rows, axis=1)
        else:
            result['gap_cells'] = ((rows - 3 - (l.first + np.arange(l.carriers)[:, None]) % 2) // 8
                                   if l.kind == 'qam' else rows + 2)
    bad = np.flatnonzero(other != tables_to_other(bw, slot, result))
    if len(bad):
        raise ValueError(f'{label}: redundant marker/mask cell {bad[0]}')
    return MappingProxyType({key: readonly(value) for key, value in result.items()})


def generate_other(bw, slot, draw):
    l = layouts()[bw][slot]
    if l.kind == 'fsk':
        m = l.span // l.step + 1 if l.step > 1 else l.span
        bases = [l.first + int(l.step > 1 and i % 2 == 0) + l.step * draw(m)
                 for i in range(l.symbols - 1)]
        return tables_to_other(bw, slot, dict(hop_bases=bases,
                                             reference_classes=[draw(8) for _ in range(24)]))
    rows = []
    for c in range(l.carriers):
        row = []
        while len(row) < l.markers:
            v = (3 + (l.first + c) % 2 + 8 * draw((l.symbols - 3) // 8)
                 if l.kind == 'qam' else 5 + draw(l.symbols - 8))
            if v not in row:
                row.append(v)
        rows.append(row)
    return tables_to_other(bw, slot, dict(marker_rows=rows))


# --------------------------------------------------------------------------- #
# Binary form.
def _crc(body):
    return (binascii.crc_hqx(body, 0xffff) ^ 0xffff).to_bytes(2, 'big')


def _perm_bytes(p):
    if len(p) <= 65536:
        return np.asarray(p, dtype='>u2').tobytes()
    return np.asarray(p, dtype='>u4').view(np.uint8).reshape(-1, 4)[:, 1:].tobytes()


def records_bytes(records, layouts_):
    body = bytearray()
    for record, l in zip(records, layouts_):
        chan, turbo, other = record if record is not None else (
            np.arange(l.n), np.arange(l.k), np.zeros(l.other_len))
        body += _perm_bytes(turbo) + _perm_bytes(chan) + np.asarray(other, dtype='>u2').tobytes()
    return bytes(body) + _crc(bytes(body))


def _check_perm(p, n, label):
    if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError(f'{label}: not a permutation of 0..{n - 1}')


def read_records(data, layouts_, label):
    width = lambda n: 3 if n > 65536 else 2
    size = 2 + sum(l.n * width(l.n) + l.k * width(l.k) + 2 * l.other_len for l in layouts_)
    if len(data) != size:
        raise ValueError(f'{label}: expected {size} bytes, got {len(data)}')
    if _crc(data[:-2]) != data[-2:]:
        raise ValueError(f'{label}: CRC-16/GENIBUS mismatch')
    pos, records = 0, []
    for r, l in enumerate(layouts_):
        arrays = []
        for name, n in (('turbo', l.k), ('chan', l.n), ('other', l.other_len)):
            w = 2 if name == 'other' else width(n)
            raw = data[pos:pos + w * n]
            pos += w * n
            p = (np.frombuffer(raw, '>u2').astype(np.int32) if w == 2 else
                 np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32) @ np.array([65536, 256, 1]))
            if name != 'other':
                _check_perm(p, n, f'{label} r{r:02d} {name}')
            arrays.append(p)
        records.append((arrays[1], arrays[0], arrays[2]))
    return records


def phase_bytes(array, split):
    return array[:, :split].tobytes() + array[:, split:].tobytes()


def phase_array(data, name, label):
    rows, cols, split = PHASES[name]
    if len(data) != rows * cols:
        raise ValueError(f'{label}: expected {rows * cols} bytes, got {len(data)}')
    a = np.frombuffer(data, np.uint8)
    return np.concatenate((a[:rows * split].reshape(rows, split),
                           a[rows * split:].reshape(rows, cols - split)), axis=1)


# --------------------------------------------------------------------------- #
def builtin_psk():
    """The PSK phase rows the built-in bank keys from, and their resolutions:
    the measured grid480 cells and tails in rows 0 and 1, the drawn rows 2 to
    12 after them, each as long as a level keys it and unknown beyond."""
    from hfmodem.kestrel.rx import tablegen as tg
    rows, cols, _ = PHASES['psk']
    a, res = np.full((rows, cols), UNKNOWN_PHASE, np.uint8), np.zeros((rows, cols), np.uint8)
    cells = np.array(tg._GRID480_CELLS)
    a.reshape(-1)[cells[:, 0]], res.reshape(-1)[cells[:, 0]] = cells[:, 1], 128
    for row, tail in tg._GRID480_TAIL.items():
        col = int(np.flatnonzero(res[row])[-1]) + 1
        a[row, col], res[row, col] = tail, 128
    for row in tg._GRID_LAW:
        values = tg._drawn_row(row)
        a[row, :len(values)], res[row, :len(values)] = values, 128
    return readonly(a, np.uint8), readonly(res, np.uint8)


def _whitener_bits(value, label='bank.toml whitener'):
    """``(bits, state)``: a 24-bit linear congruential generator's sequence,
    or the bits given."""
    from hfmodem.kestrel.rx import tablegen as tg
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        state = _integer(int(value), 2**24, f'{label} state')
        return _builtin_whitener() if state == WHITENER_SEED else _rnd_whitener(state), state
    bits = np.asarray(value)
    if bits.shape != (tg._INFO_BITS,) or bits.dtype.kind not in 'iub' or np.any((bits != 0) & (bits != 1)):
        raise ValueError(f'{label}: expected {tg._INFO_BITS} bits')
    return readonly(bits, np.uint8), None


def _rnd_whitener(state):
    """A 24-bit linear congruential whitener: bit i is the top bit of state i + 1."""
    from hfmodem.kestrel.rx import tablegen as tg
    from .flavors import RndStream
    return readonly(RndStream(state).take(tg._INFO_BITS, 2), np.uint8)


@cache
def _builtin_whitener():
    return _rnd_whitener(WHITENER_SEED)


def _grid480_keyed(value):
    """Which cells of PSK rows 0 and 1 the BW500 base level's reference keys
    (at every frame advance); the rest it keys as zero. ``None`` is every cell:
    the reference reads the rows whole."""
    cols = PHASES['psk'][1]
    if value is None:
        return readonly(np.ones((GRID480_ROWS, cols), bool), bool)
    if isinstance(value, np.ndarray):
        if value.shape != (GRID480_ROWS, cols) or value.dtype != bool:
            raise ValueError(f'grid480 keyed: expected a ({GRID480_ROWS}, {cols}) mask')
        return readonly(value, bool)
    if not isinstance(value, (list, tuple)) or len(value) != GRID480_ROWS:
        raise ValueError(f'bank.toml grid480.keyed: expected {GRID480_ROWS} range lists')
    keyed = np.zeros((GRID480_ROWS, cols), bool)
    for row, text in enumerate(value):
        keyed[row, sorted(ranges(text, cols, f'bank.toml grid480.keyed[{row}]'))] = True
    return readonly(keyed, bool)


def header_from_seed(seed, offset):
    """The 32 header tones drawn from base seed ``seed`` under control offset ``offset``."""
    from hfmodem.kestrel.vara import vara_frames as vf
    return readonly((74, *map(int, vf.header_tones(vf.seed_state(seed + offset)))), np.int64)


# --------------------------------------------------------------------------- #
class Bank:
    """One complete or partial set of constants, immutable, compared by content.

    Every flavor of description expands to one of these; consumers never learn
    which flavor made it."""

    def __init__(self, revision, records, cq, ofdm_phase, psk_phase, *, ofdm_res=None, psk_res=None,
                 whitener=WHITENER_SEED, control_offset=0, control_carry='whole-seed', call_key=CALL_KEY,
                 headers=None, header_seeds=None, provenance=None, flavor='tables', generator=None,
                 vectors=(), vector_files=None, grid480=None):
        self._settle(revision, whitener, control_offset, control_carry, call_key, provenance, flavor,
                     generator, vectors, vector_files)
        self.__dict__['grid480_keyed'] = _grid480_keyed(grid480)
        self._settle_headers(headers or {}, header_seeds or {})
        content = _validated(records, cq, ofdm_phase, psk_phase, ofdm_res, psk_res)
        if generator is not None:
            from .flavors import expand
            drawn = expand('vb6-rnd' if flavor == 'tables' else flavor, generator, draw=_drawn(content))
            _check_generated(content, drawn)
            if flavor == 'xara-keygen-v1':
                _check_keygen_fixed(self, drawn.derived['seed_offset'])
        self.__dict__['_content'] = content

    def _settle(self, revision, whitener, control_offset, control_carry, call_key, provenance, flavor,
                generator, vectors, vector_files):
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError('bank.toml revision must be a nonempty string')
        if flavor not in FLAVORS:
            raise ValueError(f'bank.toml flavor {flavor!r}: unknown flavor')
        bits, state = _whitener_bits(whitener)
        _integer(control_offset, 2**31, 'bank.toml control.seed_offset')
        if control_carry not in CARRIES:
            raise ValueError(f'bank.toml control.carry {control_carry!r}: expected one of {CARRIES}')
        if control_carry == 'fixed-50' and control_offset:
            raise ValueError('bank.toml control.carry "fixed-50" is defined at seed_offset 0 only')
        if call_key not in CALL_KEYS:
            raise ValueError(f'bank.toml control.call_key {call_key!r}: no such rule; expected one of {CALL_KEYS}')
        provenance = dict(provenance or {})
        for part, value in provenance.items():
            # A part may carry its evidence as a table beside its source.
            source = value.get('source') if isinstance(value, Mapping) else value
            if not isinstance(part, str) or source not in PROVENANCE:
                raise ValueError(f'bank.toml provenance {part!r}: expected one of {PROVENANCE}')
        if generator is not None:
            from .flavors import validate
            generator = validate('vb6-rnd' if flavor == 'tables' else flavor, generator)
        elif flavor != 'tables':
            raise ValueError(f'bank.toml flavor {flavor}: requires a [generator] table')
        for name, value in (('revision', revision), ('flavor', flavor), ('whitener', bits),
                            ('whitener_state', state), ('control_offset', control_offset),
                            ('control_carry', control_carry), ('call_key', call_key),
                            ('provenance', _freeze(provenance)), ('generator', generator),
                            ('vectors', _freeze(_plain(list(vectors)))),
                            ('vector_files', MappingProxyType(dict(vector_files or {})))):
            self.__dict__[name] = value

    def _settle_headers(self, literals, seeds):
        literals = _headers(literals)
        if not isinstance(seeds, Mapping) or set(seeds) - set(HEADER_KINDS):
            raise ValueError(f'bank.toml control.header_seeds: expected kinds of {HEADER_KINDS}')
        seeds = {kind: _integer(seeds[kind], 2**31, f'bank.toml control.header_seeds {kind}')
                 for kind in HEADER_KINDS if kind in seeds}
        headers = dict(literals)
        for kind, seed in seeds.items():
            drawn = header_from_seed(seed, self.control_offset)
            if kind in literals and not np.array_equal(literals[kind], drawn):
                raise ValueError(f'header {kind}: the literal and the base seed {seed} disagree')
            headers[kind] = drawn
        self.__dict__.update(headers=MappingProxyType({k: headers[k] for k in HEADER_KINDS if k in headers}),
                             header_seeds=MappingProxyType(seeds), _literals=literals)

    def __setattr__(self, name, value):
        raise AttributeError('a bank is immutable')

    @classmethod
    def from_generator(cls, revision, flavor, generator, *, coverage=None, **metadata):
        """The bank ``generator`` draws under ``flavor``, keeping only the
        records ``coverage`` names (``{bw: "ranges", "cq": readings}``; every
        drawn record by default)."""
        from .flavors import expand, validate
        g = validate(flavor, generator)
        if flavor == 'xara-keygen-v1':
            if 'whitener' in metadata:
                raise ValueError('bank.toml whitener: xara-keygen-v1 keys the built-in whitener')
            if 'control_offset' in metadata:
                raise ValueError('bank.toml control.seed_offset: xara-keygen-v1 draws it')
            drawn = {bw for bw in BANDWIDTHS if f'tables-{bw}' in g['parts']}
        else:
            drawn = set(BANDWIDTHS)
        if coverage is not None:
            covered = {bw: ranges(coverage.get(str(bw), ''), SLOTS, f'coverage {bw}') for bw in BANDWIDTHS}
            readings = coverage.get('cq', 1)
            used = {bw for bw in BANDWIDTHS if covered[bw] or (bw == 500 and readings)}
            if missing := used - drawn:
                bw = min(missing)
                raise ValueError(f'bank.toml coverage {bw if covered[bw] else "cq"}: '
                                 f'generator part tables-{bw} is not drawn')
            drawn = used
        expansion = expand(flavor, g, draw=frozenset(drawn))
        records = {bw: list(rows) for bw, rows in expansion.records.items()}
        cq = expansion.cq
        if coverage is not None:
            for bw in BANDWIDTHS:
                records[bw] = [row if r in covered[bw] else None for r, row in enumerate(records[bw])]
            if readings > len(cq):
                raise ValueError(f'coverage cq = {readings}: the generator draws {len(cq)} reading(s)')
            cq = cq[:readings]
        if 'seed_offset' in expansion.derived:
            metadata['control_offset'] = expansion.derived['seed_offset']
        return cls(revision, records, cq, expansion.ofdm, expansion.psk, ofdm_res=expansion.ofdm_res,
                   psk_res=expansion.psk_res, flavor=flavor, generator=g, **metadata)

    def replace(self, **changes):
        """This bank with ``changes`` to its constructor arguments."""
        values = dict(revision=self.revision, records=self.records, cq=self.cq_readings,
                      ofdm_phase=self.ofdm_phase, psk_phase=self.psk_phase, ofdm_res=self.ofdm_res,
                      psk_res=self.psk_res, whitener=self.whitener if self.whitener_state is None
                      else self.whitener_state, control_offset=self.control_offset,
                      control_carry=self.control_carry, call_key=self.call_key, headers=self._literals,
                      header_seeds=self.header_seeds, provenance=self.provenance, flavor=self.flavor,
                      generator=self.generator, vectors=self.vectors, vector_files=self.vector_files,
                      grid480=self.grid480_keyed)
        values.update(changes)
        return Bank(**values)

    @property
    def records(self) -> Mapping:
        """Per bandwidth, seventeen ``(chan, turbo, other)`` records or ``None``
        where absent. BW500 slot 14 is always ``None``: that is ``cq``."""
        return self._content['records']

    @property
    def cq_readings(self) -> tuple:
        """The cq record: no reading, one, or two that every frame heard so far
        leaves unsettled."""
        return self._content['cq']

    @property
    def cq(self):
        readings = self.cq_readings
        if not readings:
            raise Undecodable('cq: record is absent')
        if len(readings) > 1:
            raise Undecodable('cq: two readings are unsettled')
        return readings[0]

    @property
    def cq_tables(self) -> Mapping:
        self.cq
        return self._content['cq_tables'][0]

    @property
    def cq_reading_tables(self) -> tuple:
        """The decoded ``other`` of each cq reading, in reading order."""
        return self._content['cq_tables']

    def settle_cq(self, reading):
        """This bank with cq reading ``reading`` (0 or 1) as its only one."""
        if not 0 <= reading < len(self.cq_readings):
            raise ValueError(f'cq: no reading {reading + 1}')
        return self.replace(cq=(self.cq_readings[reading],))

    def header(self, kind):
        """The 32 tones header ``kind`` keys under this bank."""
        if kind not in HEADER_KINDS:
            raise ValueError(f'unknown header kind {kind!r}')
        if kind not in self.headers:
            raise Undecodable(f'header {kind}: not known under this bank')
        return self.headers[kind]

    ofdm_phase = property(lambda self: self._content['ofdm'])
    psk_phase = property(lambda self: self._content['psk'])
    ofdm_res = property(lambda self: self._content['ofdm_res'])
    psk_res = property(lambda self: self._content['psk_res'])

    @cached_property
    def ofdm_known(self):
        return readonly(self.ofdm_res == 128, bool)

    @cached_property
    def psk_known(self):
        return readonly(self.psk_res == 128, bool)

    def record(self, bw, slot):
        if (bw, slot) == (500, CQ_SLOT):
            raise ValueError('500/r14 is the cq record')
        result = self.records[bw][slot]
        if result is None:
            raise Undecodable(f'{bw}/r{slot:02d}: record is absent')
        return result

    def tables(self, bw, slot) -> Mapping:
        self.record(bw, slot)
        return self._content['tables'][bw][slot]

    def references(self, bw, slot):
        """``(columns, bins)``: the reference columns of index record ``slot``
        and the bin each lights."""
        if layouts()[bw][slot].kind != 'fsk':
            raise ValueError(f'{bw}/r{slot:02d} is not an index record')
        tables = self.tables(bw, slot)
        return tables['references'], tables['reference_bins']

    @cached_property
    def _covered(self):
        return {bw: frozenset(r for r, row in enumerate(self.records[bw]) if row is not None)
                for bw in BANDWIDTHS}

    def covers(self, bw, level) -> bool:
        """Whether host level ``level`` has the tables required for on-air use."""
        bw = int(bw)
        if not (1 <= level <= top(bw) and level - 1 in self._covered[bw]):
            return False
        if (bw, level) == (500, 4):
            # L4 must receive and transmit the second frame of a paired over.
            # Keep base-only records accessible for offline recovery.
            columns = layouts()[500][3].symbols
            return bool((self.psk_known[:2, :columns]
                         | ~self.grid480_keyed[:, :columns]).all())
        return True

    def ceiling(self, bw) -> int:
        """The highest host level at ``bw`` below which every level is covered."""
        return next((level - 1 for level in range(1, top(int(bw)) + 1)
                     if not self.covers(bw, level)), top(int(bw)))

    @property
    def coverage(self) -> Mapping:
        out = {str(bw): range_text(self._covered[bw]) for bw in BANDWIDTHS}
        out['cq'] = len(self.cq_readings)
        for name in PHASES:
            known = getattr(self, f'{name}_known')
            out[f'{name}-phase'] = f'{int(known.sum())}/{known.size}'
        return MappingProxyType(out)

    @property
    def unproven(self) -> tuple:
        """The covered bandwidths and level classes no frame vector exercises."""
        proven = {(int(v['bw']), level_class(int(v['bw']), int(v['level']))) for v in self.vectors
                  if v['kind'] == 'frame'}
        return tuple(f'{bw}/{c}' for bw in BANDWIDTHS for c in LEVEL_CLASSES
                     if (bw, c) not in proven and any(level_class(bw, r + 1) == c for r in self._covered[bw]))

    @cached_property
    def digest(self) -> str:
        """SHA-256 of the expanded constants, the same whichever flavor described
        them: what is keyed or read, and nothing else."""
        h = sha256(b'kestrel-constants/2')
        h.update(struct.pack('<I', self.control_offset))
        for text in (self.control_carry, self.call_key):
            h.update(struct.pack('<I', len(text)) + text.encode('ascii'))
        h.update(np.packbits(self.whitener).tobytes())

        def record(row):
            return b'absent' if row is None else b''.join(np.asarray(a, '<i4').tobytes() for a in row)
        for bw in BANDWIDTHS:
            for row in self.records[bw]:
                h.update(record(row))
        h.update(struct.pack('<I', len(self.cq_readings)))
        for row in self.cq_readings:
            h.update(record(row))
        for kind in HEADER_KINDS:
            h.update(np.asarray(self.headers[kind], '<i4').tobytes() if kind in self.headers else b'absent')
        for name in ('ofdm', 'psk'):
            res = self._content[f'{name}_res']
            # Phase 0 and 128 are one rotation; an unknown cell is its mask alone.
            k = np.where(res > 0, self._content[name] % np.maximum(res, 1), 0)
            h.update(np.stack((res, k), axis=-1).astype(np.uint8).tobytes())
        h.update(np.packbits(self.grid480_keyed).tobytes())
        return h.hexdigest()

    def __eq__(self, other):
        return isinstance(other, Bank) and not isinstance(other, _Builtin) and self.digest == other.digest

    def __hash__(self):
        return hash(self.digest)

    def __repr__(self):
        return f'Bank({self.revision!r}, digest={self.digest[:12]})'


class _Builtin(Bank):
    @cached_property
    def generator(self):
        from .flavors import builtin_generator
        return builtin_generator()

    @cached_property
    def headers(self):
        # The measured literals themselves, so a caller holding one sees the same object.
        from hfmodem.kestrel.rx.cq_stream import HEADERS
        return MappingProxyType(dict(HEADERS))

    _literals = property(lambda self: self.headers)

    @cached_property
    def whitener(self):
        return _builtin_whitener()

    @cached_property
    def grid480_keyed(self):
        from hfmodem.kestrel.rx import tablegen as tg
        keyed = np.zeros((GRID480_ROWS, PHASES['psk'][1]), bool)
        keyed.reshape(-1)[np.array(tg._GRID480_CELLS)[:, 0]] = True
        return readonly(keyed, bool)

    @cached_property
    def _content(self):
        # Drawn on first use.
        from .flavors import expand
        drawn = expand('vb6-rnd', self.generator)
        return _validated(drawn.records, drawn.cq, drawn.ofdm, drawn.psk, drawn.ofdm_res, drawn.psk_res)

    def __init__(self):
        self.__dict__.update(revision='built-in', flavor='vb6-rnd', whitener_state=WHITENER_SEED,
                             control_offset=0, control_carry='fixed-50', call_key=CALL_KEY,
                             provenance=MappingProxyType({}), vectors=(), vector_files=MappingProxyType({}),
                             header_seeds=MappingProxyType({}))
        # Coverage is known without drawing a single table.
        self.__dict__['_covered'] = {bw: frozenset(range(SLOTS)) - ({CQ_SLOT} if bw == 500 else set())
                                     for bw in BANDWIDTHS}

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__

    def __repr__(self):
        return 'BUILTIN'


#: The tables kestrel generates itself. Under it every table accessor takes
#: its generator path, and nothing here is drawn unless asked for.
BUILTIN = _Builtin()


LEVEL_CLASSES = ('index', 'psk', 'ofdm')


def level_class(bw, level):
    kind = layouts()[bw][level - 1].kind
    return 'index' if kind == 'fsk' else 'psk' if kind == 'psk' else 'ofdm'


def _drawn(content):
    return frozenset(bw for bw in BANDWIDTHS if any(row is not None for row in content['records'][bw])
                     or (bw == 500 and content['cq']))


def _validated(records, cq, ofdm, psk, ofdm_res, psk_res):
    phases, resolutions = {}, {}
    for name, a, res in (('ofdm', ofdm, ofdm_res), ('psk', psk, psk_res)):
        rows, cols, _ = PHASES[name]
        a = np.asarray(a)
        res = np.full((rows, cols), 128, np.uint8) if res is None else np.asarray(res)
        if a.shape != (rows, cols) or res.shape != (rows, cols):
            raise ValueError(f'{name}-phase: expected shape {(rows, cols)}')
        if a.dtype.kind not in 'iu' or res.dtype.kind not in 'iu':
            raise ValueError(f'{name}-phase: phase and resolution cells must be integers')
        bad = np.argwhere(~np.isin(res, RESOLUTIONS))
        if len(bad):
            raise ValueError(f'{name}-phase.res cell {tuple(map(int, bad[0]))}: invalid resolution')
        bad = np.argwhere(~(((a >= 0) & (a <= 128)) | ((a == UNKNOWN_PHASE) & (res == 0))))
        if len(bad):
            raise ValueError(f'{name}-phase cell {tuple(map(int, bad[0]))}: invalid phase byte')
        phases[name], resolutions[name] = readonly(a, np.uint8), readonly(res, np.uint8)
    if set(records) != set(BANDWIDTHS):
        raise ValueError('records: expected 500, 2300 and 2750')
    frozen, tables = {}, {}
    for bw in BANDWIDTHS:
        if len(records[bw]) != SLOTS:
            raise ValueError(f'records-{bw}: expected {SLOTS} records')
        rows, converted = [], []
        for r, (record, l) in enumerate(zip(records[bw], layouts()[bw])):
            label = f'{bw}/r{r:02d}'
            if (bw, r) == (500, CQ_SLOT) and record is not None:
                raise ValueError('500/r14 is the cq record: pass it as cq')
            if record is None:
                rows.append(None)
                converted.append(None)
                continue
            row, table = _record(bw, r, record, label)
            # A record above the top level is never keyed, so nothing reads its phase cells.
            if l.kind != 'fsk' and r < top(bw):
                _check_phase_cells(l, resolutions, label)
            rows.append(row)
            converted.append(table)
        frozen[bw], tables[bw] = tuple(rows), tuple(converted)
    cq = tuple(cq)
    if len(cq) > 2:
        raise ValueError('cq: at most two readings')
    cq_rows = [_record(500, CQ_SLOT, record, f'cq reading {i + 1}') for i, record in enumerate(cq)]
    return MappingProxyType(dict(
        records=MappingProxyType(frozen), tables=MappingProxyType(tables),
        cq=tuple(row for row, _ in cq_rows), cq_tables=tuple(t for _, t in cq_rows),
        ofdm=phases['ofdm'], psk=phases['psk'],
        ofdm_res=resolutions['ofdm'], psk_res=resolutions['psk']))


def _record(bw, slot, record, label):
    l = layouts()[bw][slot]
    chan, turbo, other = map(np.asarray, record)
    _check_perm(chan, l.n, label + ' chan')
    _check_perm(turbo, l.k, label + ' turbo')
    table = other_to_tables(bw, slot, other, label)
    return tuple(readonly(a) for a in (chan, turbo, other)), table


def _check_phase_cells(l, resolutions, label):
    name = 'psk' if l.kind == 'psk' else 'ofdm'
    start = 0 if name == 'psk' else l.first
    cells = resolutions[name][start:start + l.carriers, :l.symbols - 1]
    bad = np.argwhere(cells != 128)
    if len(bad):
        cell = (int(bad[0, 0]) + start, int(bad[0, 1]))
        raise ValueError(f'{label}: {name}-phase cell {cell} not known exactly')


def _check_keygen_fixed(bank, offset):
    """Refuse what xara-keygen-v1 fixes or draws set to anything else."""
    if bank.control_offset != offset:
        raise ValueError(f'control.seed_offset: xara-keygen-v1 draws {offset}, not {bank.control_offset}')
    if bank.control_carry != 'whole-seed':
        raise ValueError('control.carry: xara-keygen-v1 takes "whole-seed" only')
    if bank.whitener_state != WHITENER_SEED:
        raise ValueError('whitener: xara-keygen-v1 keys the built-in whitener')


def _check_generated(content, generated):
    for bw in BANDWIDTHS:
        for r, (row, gen) in enumerate(zip(content['records'][bw], generated.records[bw])):
            if row is None:
                continue
            if gen is None:
                raise ValueError(f'{bw}/r{r:02d}: the generator does not draw this record')
            for name, a, b in zip(('chan', 'turbo', 'other'), row, gen):
                if not np.array_equal(a, b):
                    raise ValueError(f'{bw}/r{r:02d} {name}: generator mismatch')
    if len(content['cq']) > len(generated.cq):
        raise ValueError(f'cq reading {len(generated.cq) + 1}: the generator draws {len(generated.cq)} reading(s)')
    for i, (row, gen) in enumerate(zip(content['cq'], generated.cq)):
        for name, a, b in zip(('chan', 'turbo', 'other'), row, gen):
            if not np.array_equal(a, b):
                raise ValueError(f'cq reading {i + 1} {name}: generator mismatch')
    for name in PHASES:
        a, res = content[name].astype(int), content[f'{name}_res']
        gen, gen_res = getattr(generated, name).astype(int), getattr(generated, f'{name}_res')
        for row in range(len(a)):
            known = np.flatnonzero((res[row] > 0) & (gen_res[row] > 0))
            if not len(known):
                continue
            # A residue row may sit at any constant phase from the generated one;
            # a row known exactly is the generator's row, its constant included.
            anchor = known[np.argmax(res[row, known])]
            delta = a[row, anchor] - gen[row, anchor] if np.any(res[row, known] < 128) else 0
            bad = known[(a[row, known] - gen[row, known] - delta) % res[row, known] != 0]
            if len(bad):
                raise ValueError(f'{name}-phase cell ({row}, {bad[0]}): generator mismatch (row constant)')


def _headers(headers):
    out = {}
    if not isinstance(headers, Mapping):
        raise ValueError('bank.toml headers: expected a table')
    for kind in HEADER_KINDS:
        if kind not in headers:
            continue
        tones = np.asarray(headers[kind])
        if (tones.dtype.kind not in 'iu' or tones.shape != (32,) or tones[0] != 74
                or not set(tones.tolist()) <= HEADER_TONES):
            raise ValueError(f'header {kind}: expected 32 header tones, the first 74')
        out[kind] = readonly(tones, np.int64)
    if extra := set(headers) - set(HEADER_KINDS):
        raise ValueError(f'headers: unknown kinds {sorted(extra)}')
    return MappingProxyType(out)


# --------------------------------------------------------------------------- #
# The directory.
def _segment(bw, slot):
    return 'cq' if (bw, slot) == (500, CQ_SLOT) else f'{bw}/r{slot:02d}'


def _files(bank, partial):
    files = {}
    for bw in BANDWIDTHS:
        records = list(bank.records[bw])
        if bw == 500 and bank.cq_readings:
            records[CQ_SLOT] = bank.cq_readings[0]
        if not partial and any(row is None for row in records):
            r = next(r for r, row in enumerate(records) if row is None)
            raise ValueError(f'records-{bw}.bin {_segment(bw, r)}: record is absent (write partial=True)')
        files[f'records-{bw}.bin'] = records_bytes(records, layouts()[bw])
    if len(bank.cq_readings) == 2:
        files['cq-second.bin'] = records_bytes([bank.cq_readings[1]], [layouts()[500][CQ_SLOT]])
    for name, (_, _, split) in PHASES.items():
        # Every cell a covered record reads is exact; one no record reads may be unknown.
        res = getattr(bank, f'{name}_res')
        files[f'{name}-phase.bin'] = phase_bytes(getattr(bank, f'{name}_phase'), split)
        if np.any(res != 128):
            files[f'{name}-phase.res'] = phase_bytes(res, split)
    if bank.whitener_state is None:
        files['whitener.bin'] = np.packbits(bank.whitener).tobytes()
    return files


def _toml(value):
    if isinstance(value, Mapping):
        return '{ ' + ', '.join(f'{json.dumps(str(k))} = {_toml(v)}' for k, v in value.items()) + ' }'
    if isinstance(value, (tuple, list)):
        return '[' + ', '.join(map(_toml, value)) + ']'
    return json.dumps(value, ensure_ascii=False)


def vacant(path):
    """Refuse unless ``path`` can take a new bank: absent or an empty directory,
    in a directory this process can write. Returns where the bank goes: a
    symlink's target, so the link keeps naming it."""
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f'{path}: bank output directory must be empty')
    path = path.resolve() if path.is_symlink() else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=path.parent):
        pass
    return path


def _durable(path, data):
    path.parent.mkdir(exist_ok=True)
    with open(path, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path):
    if os.name == 'nt':
        return
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _manifest(bank, files, tables):
    flavor = 'tables' if tables else bank.flavor
    lines = [f'format = {FORMAT}', f'revision = {_toml(bank.revision)}', f'flavor = {_toml(flavor)}']
    sections = dict(coverage={str(bw): range_text(bank._covered[bw]) for bw in BANDWIDTHS}
                    | {'cq': len(bank.cq_readings)})
    if bank.generator is not None and (flavor != 'tables' or bank.flavor == 'tables'):
        sections['generator'] = _plain(bank.generator)
    if flavor != 'xara-keygen-v1':
        sections['whitener'] = ({'file': 'whitener.bin'} if bank.whitener_state is None
                                else {'state': bank.whitener_state})
    control = {} if flavor == 'xara-keygen-v1' else {'seed_offset': bank.control_offset}
    sections['control'] = control | {'carry': bank.control_carry, 'call_key': bank.call_key}
    if bank.header_seeds:
        sections['control.header_seeds'] = dict(bank.header_seeds)
    literals = {kind: np.asarray(tones).tolist() for kind, tones in bank._literals.items()}
    if literals:
        sections['headers'] = literals
    if not bank.grid480_keyed.all():
        sections['grid480'] = {'keyed': [range_text(np.flatnonzero(row)) for row in bank.grid480_keyed]}
    if bank.provenance:
        sections['provenance'] = _plain(bank.provenance)
    sections['digest'] = {'constants': bank.digest} | {name: sha256(raw).hexdigest() for name, raw in files.items()}
    for name, table in sections.items():
        lines += ['', f'[{name}]', *(f'{json.dumps(str(k))} = {_toml(v)}' for k, v in table.items())]
    for vector in bank.vectors:
        lines += ['', '[[vector]]', *(f'{k} = {_toml(v)}' for k, v in _plain(vector).items())]
    return ('\n'.join(lines) + '\n').encode()


def write(bank, path, *, partial=False, tables=False):
    """Write ``bank`` as a new description directory, built beside it and
    renamed into place: in its own flavor, or with ``tables`` its expanded
    constants as a ``tables`` description. ``partial`` admits absent records,
    for a checkpoint of work in progress; an expansion is written as it is."""
    as_tables = tables or bank.flavor == 'tables'
    files = _files(bank, partial or tables) if as_tables else {}
    files |= dict(bank.vector_files)
    raw = _manifest(bank, files, as_tables)
    named, path = Path(path), vacant(path)
    # mkdir, unlike mkdtemp, gives the bank the umask's permissions.
    staging = path.with_name(f'.{path.name}.{secrets.token_hex(4)}')
    staging.mkdir()
    try:
        for name, data in files.items():
            _durable(staging / name, data)
        _durable(staging / 'bank.toml', raw)
        if any('/' in name for name in files):
            _sync_directory(staging / 'vectors')
        _sync_directory(staging)
        if path.exists():
            path.rmdir()
        staging.rename(path)
        _sync_directory(path.parent)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return named


TABLE_FILES = (*(f'records-{bw}.bin' for bw in BANDWIDTHS), 'ofdm-phase.bin', 'psk-phase.bin')
OPTIONAL_FILES = ('ofdm-phase.res', 'psk-phase.res', 'cq-second.bin', 'whitener.bin')
_TOP_KEYS = {'format', 'revision', 'flavor', 'notes', 'coverage', 'generator', 'whitener', 'control',
             'headers', 'digest', 'vector', 'provenance', 'grid480'}
_CONTROL_KEYS = {'seed_offset', 'carry', 'call_key', 'header_seeds'}


def _present(path):
    """Every file of the description but ``bank.toml``, by relative path."""
    present = set()
    for p in path.iterdir():
        if p.name == 'bank.toml' or p.name.startswith('.'):
            continue
        if p.is_dir():
            if p.name != 'vectors':
                raise ValueError(f'{path}: unexpected subdirectory {p.name}')
            for q in p.iterdir():
                if not q.is_file() or q.is_symlink():
                    raise ValueError(f'{path}/vectors: {q.name} is not a plain file')
                present.add(f'vectors/{q.name}')
        else:
            present.add(p.name)
    return present


def load(path) -> Bank:
    """The description in directory ``path``, expanded, validated in full and
    proved by its vectors."""
    path = Path(path)
    label = f'{path}/bank.toml'
    with (path / 'bank.toml').open('rb') as stream:
        doc = tomllib.load(stream)
    if type(doc.get('format')) is not int or doc['format'] != FORMAT:
        raise ValueError(f'{label}: format must be {FORMAT}')
    if missing := {'revision', 'flavor', 'coverage', 'control'} - doc.keys():
        raise ValueError(f'{label}: missing fields {sorted(missing)}')
    if extra := doc.keys() - _TOP_KEYS:
        raise ValueError(f'{label}: unknown fields {sorted(extra)}')
    flavor = doc['flavor']
    if flavor not in FLAVORS:
        raise ValueError(f'{label} flavor {flavor!r}: unknown flavor')
    for name in ('coverage', 'digest', 'provenance', 'generator', 'headers', 'whitener', 'control'):
        if name in doc and not isinstance(doc[name], dict):
            raise ValueError(f'{label} {name}: expected a table')
    coverage = doc['coverage']
    if set(coverage) != {*map(str, BANDWIDTHS), 'cq'}:
        raise ValueError(f'{label} coverage: expected 500, 2300, 2750 and cq')
    covered = {bw: ranges(coverage[str(bw)], SLOTS, f'bank.toml coverage {bw}') for bw in BANDWIDTHS}
    if CQ_SLOT in covered[500]:
        raise ValueError(f'{label} coverage 500: slot 14 is the cq record')
    readings = _integer(coverage['cq'], 3, 'bank.toml coverage cq')

    control = doc['control']
    if extra := control.keys() - _CONTROL_KEYS:
        raise ValueError(f'{label} control: unknown fields {sorted(extra)}')
    for key in ('carry', 'call_key'):
        if key not in control:
            raise ValueError(f'{label} control.{key}: required')
    grid480 = doc.get('grid480', {'keyed': None})
    if not isinstance(grid480, dict) or set(grid480) != {'keyed'}:
        raise ValueError(f'{label} grid480: expected keyed, one range list per row')
    metadata = dict(control_carry=control['carry'], call_key=control['call_key'], grid480=grid480['keyed'],
                    header_seeds=control.get('header_seeds', {}), headers=doc.get('headers'),
                    provenance=doc.get('provenance'))
    if flavor == 'xara-keygen-v1':
        if 'seed_offset' in control:
            raise ValueError(f'{label} control.seed_offset: xara-keygen-v1 draws it')
        if 'whitener' in doc:
            raise ValueError(f'{label} whitener: xara-keygen-v1 keys the built-in whitener')
    else:
        if 'seed_offset' not in control:
            raise ValueError(f'{label} control.seed_offset: required')
        metadata['control_offset'] = control['seed_offset']
        whitener = doc.get('whitener')
        if whitener is None or set(whitener) not in ({'state'}, {'file'}):
            raise ValueError(f'{label} whitener: expected state = N or file = "whitener.bin"')
        if 'file' in whitener and (flavor != 'tables' or whitener['file'] != 'whitener.bin'):
            raise ValueError(f'{label} whitener.file: only a tables description names "whitener.bin"')

    present = _present(path)
    tables = {name for name in present if not name.startswith('vectors/')}
    allowed = {*TABLE_FILES, *OPTIONAL_FILES} if flavor == 'tables' else set()
    if tables - allowed:
        raise ValueError(f'{path}: unexpected files {sorted(tables - allowed)}')
    digests = dict(doc.get('digest', {}))
    constants = digests.pop('constants', None)
    if set(digests) != present:
        raise ValueError(f'{label} digest: files differ {sorted(set(digests) ^ present)}')
    data = {name: (path / name).read_bytes() for name in sorted(present)}
    for name, raw in data.items():
        if sha256(raw).hexdigest() != digests[name]:
            raise ValueError(f'{path}/{name}: SHA-256 digest mismatch')
    from . import vectors
    parsed = vectors.parse(doc.get('vector', []), covered, readings, present, label)
    metadata.update(vectors=parsed, vector_files={n: raw for n, raw in data.items() if n.startswith('vectors/')})

    if flavor == 'tables':
        bank = _load_tables(path, doc, data, covered, readings, metadata)
    else:
        if 'generator' not in doc:
            raise ValueError(f'{label}: flavor {flavor} requires a [generator] table')
        if flavor == 'vb6-rnd':
            metadata['whitener'] = doc['whitener']['state']
        bank = Bank.from_generator(doc['revision'], flavor, doc['generator'], coverage=coverage, **metadata)
    if constants is not None and constants != bank.digest:
        raise ValueError(f'{label} digest.constants: {constants} given, the constants expand to {bank.digest}')
    vectors.check(bank, path)
    return bank


def _load_tables(path, doc, data, covered, readings, metadata):
    if missing := set(TABLE_FILES) - set(data):
        raise ValueError(f'{path}: missing table files {sorted(missing)}')
    if ('cq-second.bin' in data) != (readings == 2):
        raise ValueError(f'{path}: cq-second.bin goes with coverage cq = 2, and only then')
    whitener = doc['whitener']
    if 'file' in whitener:
        from hfmodem.kestrel.rx import tablegen as tg
        if 'whitener.bin' not in data:
            raise ValueError(f'{path}: whitener.bin is named and absent')
        raw = data['whitener.bin']
        if len(raw) != -(-tg._INFO_BITS // 8):
            raise ValueError(f'{path}/whitener.bin: expected {-(-tg._INFO_BITS // 8)} bytes')
        bits = np.unpackbits(np.frombuffer(raw, np.uint8))
        if np.any(bits[tg._INFO_BITS:]):
            raise ValueError(f'{path}/whitener.bin: pad bits must be zero')
        metadata['whitener'] = bits[:tg._INFO_BITS]
    else:
        if 'whitener.bin' in data:
            raise ValueError(f'{path}: whitener.bin present with a whitener state')
        metadata['whitener'] = whitener['state']
    records, cq = {}, []
    for bw in BANDWIDTHS:
        rows = read_records(data[f'records-{bw}.bin'], layouts()[bw], f'{path}/records-{bw}.bin')
        if bw == 500 and readings:
            cq.append(rows[CQ_SLOT])
        for r, (chan, turbo, other) in enumerate(rows):
            kept = r in covered[bw] or (bw == 500 and r == CQ_SLOT and readings)
            if not kept and not (np.array_equal(chan, np.arange(len(chan))) and
                                 np.array_equal(turbo, np.arange(len(turbo))) and not np.any(other)):
                raise ValueError(f'{_segment(bw, r)}: absent record needs identity permutations and zero other')
        records[bw] = [row if r in covered[bw] else None for r, row in enumerate(rows)]
    if readings == 2:
        cq += read_records(data['cq-second.bin'], [layouts()[500][CQ_SLOT]], f'{path}/cq-second.bin')
    phases = {name: phase_array(data[f'{name}-phase.bin'], name, f'{path}/{name}-phase.bin')
              for name in PHASES}
    res = {name: phase_array(data[f'{name}-phase.res'], name, f'{path}/{name}-phase.res')
           if f'{name}-phase.res' in data else None for name in PHASES}
    return Bank(doc['revision'], records, cq, phases['ofdm'], phases['psk'], ofdm_res=res['ofdm'],
                psk_res=res['psk'], generator=doc.get('generator'), **metadata)
