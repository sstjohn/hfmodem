# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generator battery and phase fit over measured table cells; native loader.

Battery segments are phase rows in the ``observe.lattice_rows`` cols/residue/
modulus format, or ``kind='other'`` rows of observable draws (draw_n, cols and
values or residue/modulus; optional offset and scale undo the hop/marker
placement rule). Marker increments are separate {col, value, modulus: 128,
exact: true} observations, never cells. Columns are draw indices, not sorted
marker ranks: rejection gaps must be supplied by the caller. States precede
draw 1; subsequent columns use draw 1 + direction*stride*col. A NOT DERIVABLE
verdict from a window applies only to that window.

The phase fit tests 24-bit linear congruential phase-stream hypotheses against measured modular cells
only: no receiver tables, seeds, row strides or expected cell values.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import ctypes as ct
import dataclasses
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from itertools import combinations
import logging
import math
from pathlib import Path
import sys
import time

import numpy as np

from ..rx.tablegen import MASK, affine, jump
from .bank import generate_other, layouts, other_to_tables

# --------------------------------------------------------------------------- #
log = logging.getLogger(__name__)

# Native table-fit kernel (native/tablefit). Loaded, never built, on import.

_ABI = 3
BUILD = 'packages/hfmodem/build-native.sh'
MAX_SLOTS = 2048
MAX_FRAMES = 4096
CHECK_ENTRY_BYTES = 16


class Status(IntEnum):
    """The kernel's error returns (lib.rs); any other return is a count."""
    MISMATCH = -1
    INVALID = -2
    PANIC = -3
    CAPACITY = -4
    MEMORY = -5


class _Named(IntEnum):
    """A kernel code whose label is its lower-case, hyphenated name."""

    @property
    def label(self):
        return self.name.lower().replace('_', '-')

    @classmethod
    def of(cls, label):
        return cls[label.upper().replace('-', '_')]


class Family(_Named):
    """The kernel's generator families (lib.rs ``lcg`` and ``Generator::new``)."""
    VB6 = 0
    MSVC = 1
    ANSI = 2
    PARK_MILLER_16807 = 3
    PARK_MILLER_48271 = 4
    BORLAND = 5
    NUMERICAL_RECIPES = 6
    TURBO_PASCAL = 7
    VB6_32 = 8
    MT19937 = 10
    MT19937_ARRAY = 11
    DOTNET = 12
    SPLITMIX64 = 13
    PCG32 = 14
    XOSHIRO256SS = 15


class Mapping(_Named):
    """The kernel's draw mappings (lib.rs ``mapped`` and the generators' ``draw``)."""
    INT129_B32 = 0
    INT129_B64 = 1
    INT128 = 2
    INT129_HALF = 3
    CINT = 4
    INT130_MOD129 = 5
    REVERSE7 = 6
    MOD = 7
    RES53 = 8
    RANDBELOW = 9
    NUMPY_MASK = 10
    NEXT = 12
    NEXT_DOUBLE = 13
    MULTIPLY_HIGH = 14


class NativeUnavailable(RuntimeError):
    def __init__(self, what):
        super().__init__(f'{what} needs the table-fit native kernel; build it with {BUILD}')


class Observation(ct.Structure):
    _fields_ = [('positions', ct.c_uint32 * 3), ('weights', ct.c_int32 * 3),
                ('residue', ct.c_uint32), ('modulus', ct.c_uint32)]


class Hit(ct.Structure):
    _fields_ = [('state', ct.c_uint64), ('errors', ct.c_uint32), ('sign', ct.c_int32), ('xor', ct.c_uint32),
                ('cos', ct.c_int64), ('sin', ct.c_int64)]


class ScanRequest(ct.Structure):
    _fields_ = [('family', ct.c_uint32), ('mapping', ct.c_uint32), ('stride', ct.c_uint32),
                ('direction', ct.c_int32), ('xor', ct.c_uint32), ('draw_n', ct.c_uint32),
                ('threshold', ct.c_uint32), ('threads', ct.c_uint32), ('lo', ct.c_uint64),
                ('hi', ct.c_uint64), ('observations', ct.POINTER(Observation)),
                ('count', ct.c_size_t), ('hits', ct.POINTER(Hit)), ('capacity', ct.c_size_t),
                ('values', ct.POINTER(ct.c_uint32)), ('length', ct.c_size_t), ('signs', ct.c_uint32),
                ('xors', ct.POINTER(ct.c_uint32)), ('xor_count', ct.c_size_t),
                ('deltas', ct.POINTER(ct.c_uint32)), ('cos', ct.POINTER(ct.c_int32)),
                ('sin', ct.POINTER(ct.c_int32)), ('period', ct.c_uint32), ('rho_num', ct.c_uint32),
                ('rho_den', ct.c_uint32)]


class Triple(ct.Structure):
    _fields_ = [('mul', ct.c_uint32 * 3), ('add', ct.c_uint32 * 3),
                ('weight', ct.c_int32 * 3), ('residue', ct.c_uint32), ('mask', ct.c_uint32)]


class _ChecksRequest(ct.Structure):
    _fields_ = [('values', ct.c_void_p), ('slots', ct.c_size_t), ('words', ct.c_size_t),
                ('frames', ct.c_size_t), ('exclude', ct.c_void_p), ('threads', ct.c_uint32),
                ('memory', ct.c_size_t), ('checks', ct.c_void_p), ('capacity', ct.c_size_t)]


class NativeBackend:
    def __init__(self, library):
        self.library = library
        library.tablefit_abi.restype = ct.c_uint32
        library.tablefit_self_test.restype = ct.c_int32
        if library.tablefit_abi() != _ABI:
            raise ValueError('table-fit ABI mismatch')
        for name, request in (('tablefit_scan', ScanRequest), ('tablefit_checks', _ChecksRequest)):
            entry = getattr(library, name)
            entry.argtypes = [ct.c_uint32, ct.POINTER(request), ct.c_size_t]
            entry.restype = ct.c_int64

    def call(self, name, request):
        code = getattr(self.library, 'tablefit_' + name)(_ABI, ct.byref(request), ct.sizeof(request))
        if code in (Status.MISMATCH, Status.PANIC):
            raise RuntimeError(f'table-fit {name} failed ({Status(code).name})')
        return code

    def self_test(self):
        """The kernel's own known answers, then the structure layouts, which the
        kernel cannot check from its side."""
        if (code := self.library.tablefit_self_test()) != 0:
            raise ValueError(f'table-fit self-test failed ({code})')
        values = (ct.c_uint32 * 5)()
        request = ScanRequest(family=3, mapping=7, stride=1, direction=1, draw_n=1000,
                              threads=1, lo=1, hi=2, values=values, length=5, signs=1)
        if self.call('scan', request) != 0 or list(values) != [pow(16807, k, 2**31 - 1) % 1000
                                                             for k in range(1, 6)]:
            raise ValueError('table-fit scan layout')
        values, frames = _sample_frames(np.random.default_rng(1120), 9, 70)
        exclude = np.zeros((9, 9), bool)
        exclude[0, 2] = True
        if not np.array_equal(_native_checks(self, values, frames, exclude, 2, 1 << 12, 64),
                              _checks_reference(values, frames, exclude)):
            raise ValueError('table-fit checks layout')
        segment = _sample_increments(np.random.default_rng(1121), 40)
        h = Hypothesis(mapping='int129-b64', stride=3, direction=-1)
        window = (5000, 9000)
        native = _native_resultant(self, segment, h, (0, 5, 9), window, 2)
        if native != _numpy_resultant(segment, h, (0, 5, 9), window) or not any(native.values()):
            raise ValueError('table-fit resultant layout')


def _sample_frames(rng, slots, frames):
    bits = rng.integers(0, 2, (slots, frames), dtype=np.uint8)
    bits[-1] = np.bitwise_xor.reduce(bits[[0, 2, 3, 5, 6]], axis=0)
    bits[-2] = np.bitwise_xor.reduce(bits[[1, 2, 3, 4, 5]], axis=0)
    return _pack_rows(bits), frames


def _sample_increments(rng, count):
    h = Hypothesis(mapping='int129-b64', stride=3, direction=-1)
    cols = np.arange(count)
    values = numpy_values(h, 7000, range(count + 1))
    delta = (np.diff(values) + 5 + rng.normal(0, 1, count)) % 32
    return Increments(cols=cols, q=np.rint(delta * QUANT).astype(np.int64) % (32 * QUANT), modulus=32)


def _pack_rows(bits):
    """(slots, frames) bits -> (slots, words) uint64, frame f at bit f % 64 of word f // 64."""
    bits = np.asarray(bits, bool)
    pad = np.zeros((len(bits), -bits.shape[1] % 64), bool)
    packed = np.packbits(np.concatenate([bits, pad], axis=1), axis=1, bitorder='little')
    return np.ascontiguousarray(packed).view(np.uint64)


def _library_path():
    package = Path(__file__).resolve().parent
    suffix = '.dll' if sys.platform == 'win32' else '.dylib' if sys.platform == 'darwin' else '.so'
    installed = package / ('_tablefit_native' + suffix)
    if installed.is_file():
        return installed
    # A developer's explicit offline cargo build is usable without copying it.
    name = ('hfmodem_tablefit' if sys.platform == 'win32' else 'libhfmodem_tablefit') + suffix
    return package.parents[2] / 'native/tablefit/target/release' / name


def _load(path=None):
    path = _library_path() if path is None else Path(path)
    if not path.is_file():
        log.info('table-fit native library absent; tiers 2 and 3 and the check search unavailable')
        return None
    try:
        candidate = NativeBackend(ct.CDLL(str(path)))
        candidate.self_test()
        return candidate
    except (OSError, AttributeError, ValueError, RuntimeError) as error:
        log.warning('table-fit native backend unavailable: %s', error)
        return None


def _require(what):
    if backend is None:
        raise NativeUnavailable(what)
    return backend


def scan(request):
    """Run one generator-battery request; returns the survivor count, which may exceed its capacity."""
    count = _require('the generator battery scan').call('scan', request)
    if count == Status.INVALID:
        raise ValueError('table-fit kernel rejected the scan request')
    return count


def _check_inputs(values, frames, exclude):
    values = np.ascontiguousarray(values, dtype=np.uint64)
    if values.ndim != 2:
        raise ValueError('values must be (slots, words) packed frame bits')
    slots, words = values.shape
    if not 1 <= frames <= MAX_FRAMES or words != -(-frames // 64):
        raise ValueError(f'frames must be 1..{MAX_FRAMES} and match {words} packed words')
    if slots > MAX_SLOTS:
        raise ValueError(f'{slots} slots exceed the check search limit of {MAX_SLOTS}')
    if frames % 64 and np.any(values[:, -1] >> np.uint64(frames % 64)):
        raise ValueError('packed values carry bits past the last frame')
    if exclude is not None:
        exclude = np.asarray(exclude, bool)
        if exclude.shape != (slots, slots):
            raise ValueError('exclude must be a (slots, slots) mask')
        exclude = np.ascontiguousarray(exclude | exclude.T, dtype=np.uint8)
    return values, exclude


def _native_checks(native, values, frames, exclude, threads, memory, capacity):
    values, exclude = _check_inputs(values, frames, exclude)
    out = np.zeros((capacity, 6), np.uint32)
    request = _ChecksRequest(values.ctypes.data, len(values), values.shape[1], frames,
                             None if exclude is None else exclude.ctypes.data, threads, memory,
                             out.ctypes.data, capacity)
    count = native.call('checks', request)
    if count == Status.CAPACITY:
        raise ValueError(f'more than {capacity} weight-6 checks: the frames do not separate '
                         'the slots (too few, or too alike)')
    if count == Status.MEMORY:
        raise ValueError(f'one key partition of the triple table needs more than {memory} bytes; '
                         'raise memory or supply more varied frames')
    if count < 0:
        raise ValueError('table-fit kernel rejected the checks request')
    return out[:count].astype(np.int64)


def checks(values, frames, exclude=None, *, threads=1, memory=1 << 30, capacity=1 << 20):
    """Every weight-6 slot set whose bits XOR to zero in every frame.

    `values` is (slots, words) uint64, frame f at bit f % 64 of word f // 64,
    zero past `frames`; `exclude` is an optional (slots, slots) mask of pairs
    that may not share a check. Returns (n, 6) ascending slot indices in
    lexicographic order. The search holds at most `memory` bytes of triples per
    pass (16 bytes each, C(slots, 3) in all, split into as many passes as
    needed); it refuses, never truncates, past `capacity` checks or when one
    key partition alone exceeds `memory`. Limits: MAX_SLOTS slots, MAX_FRAMES
    frames.
    """
    if not 1 <= threads <= 256 or memory < CHECK_ENTRY_BYTES or capacity < 0:
        raise ValueError('invalid threads, memory or capacity')
    return _native_checks(_require('the weight-6 check search'), values, frames, exclude,
                          threads, memory, capacity)


def _checks_reference(values, frames, exclude=None):
    values, exclude = _check_inputs(values, frames, exclude)
    rows = [int.from_bytes(row.tobytes(), 'little') for row in values]
    found = []
    for six in combinations(range(len(rows)), 6):
        if exclude is not None and any(exclude[i, j] for i, j in combinations(six, 2)):
            continue
        x = 0
        for i in six:
            x ^= rows[i]
        if not x:
            found.append(six)
    return np.array(found, np.int64).reshape(-1, 6)



# --------------------------------------------------------------------------- #
# The 24-bit linear congruential generator: s -> 0x43FD43FD*s + 0xC39EC3 mod 2**24, full period.


# --------------------------------------------------------------------------- #
# Phase fit: second differences of measured cells against the 24-bit linear congruential stream.

def cells(row):
    cols = np.asarray(row['cols'], dtype=np.int64)
    residue = np.asarray(row['residue'], dtype=np.int64)
    modulus = np.asarray(row['modulus'], dtype=np.int64)
    confidence = np.asarray(row.get('conf', np.ones(len(cols))), dtype=float)
    if not (len(cols) == len(residue) == len(modulus) == len(confidence)):
        raise ValueError('cell arrays must have equal lengths')
    if len(set(map(int, cols))) != len(cols) or np.any(cols < 0):
        raise ValueError('columns must be distinct nonnegative integers')
    if np.any(~np.isin(modulus, [16, 32, 64, 128])):
        raise ValueError('cell modulus must be 16, 32, 64, or 128')
    order = np.argsort(cols)
    return cols[order], residue[order], modulus[order], confidence[order]


def triples(row, positions, *, limit=40):
    cols, residue, modulus, confidence = cells(row)
    positions = np.asarray(positions)
    candidates = []
    edges = {v['col'] for v in row['increments']} if 'increments' in row else None
    # Disjoint triples bound error multiplication: one bad cell spoils at most one.
    for i in range(0, len(cols) - 2, 3):
        ids = [i, i + 1, i + 2]
        left, right = int(cols[i + 1] - cols[i]), int(cols[i + 2] - cols[i + 1])
        if edges is not None and (left != 1 or right != 1 or
                                  any(int(cols[j]) not in edges for j in ids[:2])):
            continue
        divisor = math.gcd(left, right)
        weights = [right // divisor, -(left + right) // divisor, left // divisor]
        mask = int(min(modulus[ids])) - 1
        target = int(np.dot(weights, residue[ids])) & mask
        coeffs = [affine(int(positions[j]) + 1) for j in ids]
        quality = float(min(confidence[ids])) * math.log2(mask + 1)
        candidates.append((quality, Triple(
            (ct.c_uint32 * 3)(*(a for a, _ in coeffs)),
            (ct.c_uint32 * 3)(*(b for _, b in coeffs)),
            (ct.c_int32 * 3)(*weights), target, mask)))
    candidates.sort(key=lambda v: -v[0])
    selected = [v for _, v in candidates[:limit]]
    if len(selected) < 6:
        raise ValueError('need at least 18 measured cells for a segment')
    return (Triple * len(selected))(*selected)


def nuisance(row, predicted, sign, *, tolerance=.5):
    """Validate adjacent increments under an integer ramp and small noise."""
    cols, residue, modulus, _ = cells(row)
    adjacent = np.flatnonzero(np.diff(cols) == 1)
    delta = np.diff(residue)[adjacent].astype(float)
    mod = np.minimum(modulus[adjacent], modulus[adjacent + 1])
    if 'increments' in row:
        measured = {v['col']: v for v in row['increments']}
        keep = np.array([int(cols[j]) in measured for j in adjacent], bool)
        adjacent, mod = adjacent[keep], mod[keep]
        delta = np.array([measured[int(cols[j])]['value'] for j in adjacent])
    delta -= sign * np.diff(predicted)[adjacent]
    if not len(delta):
        raise ValueError('need an adjacent increment for validation')
    ramps = np.arange(128)[:, None]
    residual = (delta - ramps + mod / 2) % mod - mod / 2
    votes = np.count_nonzero(abs(residual) <= tolerance, axis=1)
    ramp = int(votes.argmax())
    return dict(errors=int(len(delta) - votes[ramp]), increments=len(delta), cells=len(cols),
                accuracy=float(votes[ramp] / len(delta)), ramp=ramp, tolerance=tolerance)


# --------------------------------------------------------------------------- #
# Generator battery: tier 1 uses the 24-bit linear congruential generator
# (NumPy or the kernel); tiers 2 and 3 use other published generators (kernel only).

STRIDES = (1, 2, 3, 4, 13, 62, 128, 409, 411, 469, 471)
#: (multiplier, increment, modulus, output shift) of each LCG family.
LCG = {Family.VB6: (0x43FD43FD, 0xC39EC3, 1 << 24, 0), Family.MSVC: (214013, 2531011, 1 << 31, 16),
       Family.ANSI: (1103515245, 12345, 1 << 31, 16), Family.PARK_MILLER_16807: (16807, 0, (1 << 31) - 1, 0),
       Family.PARK_MILLER_48271: (48271, 0, (1 << 31) - 1, 0), Family.BORLAND: (22695477, 1, 1 << 32, 0),
       Family.NUMERICAL_RECIPES: (1664525, 1013904223, 1 << 32, 0),
       Family.TURBO_PASCAL: (134775813, 1, 1 << 32, 0), Family.VB6_32: (0x43FD43FD, 0xC39EC3, 1 << 32, 0)}
#: The 24-bit linear congruential generator's mappings, and those every portable generator takes.
VB6_MAPPINGS = tuple(m.label for m in Mapping if m <= Mapping.REVERSE7)
PORTABLE_MAPPINGS = tuple(m.label for m in Mapping if m <= Mapping.MOD)
NULL_MODEL = 'independent uniform observed lattice cells; disjoint constraint supports'
CAPACITY = 4096


@dataclass(frozen=True)
class Constraint:
    positions: tuple
    weights: tuple
    residue: int
    modulus: int
    exact: bool = False

    def native(self):
        return Observation((ct.c_uint32 * 3)(*self.positions),
                           (ct.c_int32 * 3)(*self.weights), self.residue, 0 if self.exact else self.modulus)

    @property
    def probability(self):
        return math.gcd(self.modulus, *self.weights) / self.modulus


@dataclass
class Segment:
    row: dict

    def __post_init__(self):
        self.row = dict(self.row)
        self.kind = self.row.get('kind', 'phase')
        if self.kind not in ('phase', 'other'):
            raise ValueError('segment kind must be phase or other')
        self.draw_n = int(self.row.get('draw_n', 129))
        if not 2 <= self.draw_n <= 65536:
            raise ValueError('draw_n must be in [2, 65536]')
        self.signs = 2 if self.kind == 'phase' else 1
        nuisance = self.row.get('nuisance', 'ramp' if 'anchor_col' in self.row else 'offset')
        if nuisance not in ('offset', 'ramp'):
            raise ValueError('nuisance must be offset or ramp')
        self.ramp = nuisance == 'ramp'
        if self.kind == 'phase':
            cols, residue, modulus, conf = cells(self.row)
            self.row.update(cols=cols.tolist(), residue=residue.tolist(),
                            modulus=modulus.tolist(), conf=conf.tolist())
        else:
            cols = np.asarray(self.row['cols'], dtype=np.int64)
            value = np.asarray(self.row.get('values', self.row.get('residue')), dtype=float)
            value = (value - np.asarray(self.row.get('offset', 0))) / self.row.get('scale', 1)
            modulus = np.asarray(self.row.get('modulus', [self.draw_n] * len(cols)), dtype=np.int64)
            if (len(cols) != len(value) or len(cols) != len(modulus) or
                    len(set(cols)) != len(cols) or np.any(cols < 0) or
                    np.any(~np.isfinite(value)) or np.any(value != np.rint(value)) or
                    np.any(modulus < 2) or np.any(modulus > self.draw_n)):
                raise ValueError('invalid observable draw arrays or placement transform')
            self.row.update(residue=value.astype(int).tolist(), modulus=modulus.tolist())
        if len(cols) and max(cols) > 1_000_000:
            raise ValueError('observation column exceeds scanner limit')
        self.constraints = self._constraints()

    def _constraints(self):
        r = self.row
        cols = r['cols']
        residues, mods = r['residue'], r['modulus']
        if self.kind == 'other':
            return [Constraint((int(c),), (1,), int(v) if m == self.draw_n else int(v) % int(m),
                               int(m), m == self.draw_n)
                    for c, v, m in zip(cols, residues, mods)]
        if self.ramp:
            # Keep the lattice rows' disjoint second differences and component boundaries.
            try:
                found = triples(r, np.asarray(cols), limit=len(cols))
            except ValueError:
                return []
            positions = {affine(int(p) + 1): int(p) for p in cols}
            return [Constraint(tuple(positions[(a, b)] for a, b in zip(t.mul, t.add)),
                               tuple(t.weight), int(t.residue), int(t.mask) + 1) for t in found]
        candidates = []
        exact = set(r.get('exact_increment_cols', []))
        edges = set()
        for inc in r.get('increments', []):
            col = int(inc['col'])
            if col in edges or col < 0 or col >= 1_000_000:
                raise ValueError('increment columns must be distinct and in range')
            edges.add(col)
            m = int(inc.get('modulus', 128 if inc.get('exact') or col in exact else 16))
            if m not in (16, 32, 64, 128) or not math.isfinite(inc['value']):
                raise ValueError('invalid increment')
            candidates.append(Constraint((col, col + 1), (-1, 1), int(np.rint(inc['value'])) % m, m))
        # Pair the highest-resolution cells first; no random variable is counted twice.
        order = sorted(range(len(cols)), key=lambda j: (-mods[j], cols[j]))
        for i, j in zip(order[::2], order[1::2]):
            m = min(mods[i], mods[j])
            candidates.append(Constraint((cols[i], cols[j]), (-1, 1), (residues[j] - residues[i]) % m, m))
        selected, used = [], set()
        for c in sorted(candidates, key=lambda c: -c.modulus):
            if used.isdisjoint(c.positions):
                selected.append(c)
                used.update(c.positions)
        return selected

    def parity(self, parity):
        r = self.row
        ids = [j for j, c in enumerate(r['cols']) if c % 2 == parity]
        row = {k: v for k, v in r.items() if k not in ('increments', 'exact_increment_cols', 'values', 'offset', 'scale')}
        for key in ('cols', 'residue', 'modulus', 'conf'):
            if key in r:
                row[key] = [r[key][j] for j in ids]
        row['cols'] = [c // 2 for c in row['cols']]
        row['nuisance'] = 'ramp' if self.ramp else 'offset'
        if self.ramp and 'increments' in r:
            edges = {v['col']: v for v in r['increments']}
            kept = set(r['cols'])
            row['increments'] = [dict(col=c // 2, value=edges[c]['value'] + edges[c + 1]['value'])
                                 for c in r['cols'] if c % 2 == parity and c + 2 in kept and
                                 c in edges and c + 1 in edges]
        return Segment(row)


@dataclass(frozen=True)
class Hypothesis:
    family: str = 'vb6'
    mapping: str = 'int129-b32'
    stride: int = 1
    direction: int = 1
    xor: int = 0
    xor_pass: bool = False

    @property
    def size(self):
        family = Family.of(self.family)
        return LCG[family][2] if family in LCG else 1 << 32

    def report(self):
        return dict(family=self.family, mapping=self.mapping, stride=self.stride,
                    direction=self.direction, xor=self.xor, xor_pass=self.xor_pass)


def hypotheses(tier):
    if tier == 1:
        for xor in (-1, *range(16)):
            for mapping in VB6_MAPPINGS:
                for stride in STRIDES:
                    for direction in (1, -1):
                        yield Hypothesis(mapping=mapping, stride=stride, direction=direction,
                                         xor=max(0, xor), xor_pass=xor >= 0)
    elif tier == 2:
        for family in (f.label for f in LCG if f != Family.VB6):
            for mapping in PORTABLE_MAPPINGS:
                for stride in STRIDES:
                    for direction in (1, -1):
                        yield Hypothesis(family, mapping, stride, direction)
    elif tier == 3:
        for family in ('mt19937', 'mt19937-array'):
            for mapping in ('res53', 'randbelow', 'mod', 'numpy-mask'):
                yield Hypothesis(family, mapping)
        for mapping in ('next', 'next-double'):
            yield Hypothesis('dotnet', mapping)
        for family in ('splitmix64', 'pcg32', 'xoshiro256ss'):
            for mapping in (*PORTABLE_MAPPINGS, 'multiply-high'):
                yield Hypothesis(family, mapping)
    else:
        raise ValueError('tier must be 1, 2 or 3')


def tier_trials(tier):
    # Both signs, all XOR high-bit refinements, and the two parity searches.
    return sum(h.size for h in hypotheses(tier)) * 2 * (8 * 3 if tier == 1 else 1)


def null_probabilities(constraints):
    probabilities = np.array([1.0])
    for c in constraints:
        p = c.probability
        probabilities = np.convolve(probabilities, [p, 1 - p])
    return np.cumsum(probabilities)


def threshold(constraints, trials, error_fraction=.15):
    if not 0 <= error_fraction < 1:
        raise ValueError('error fraction must be in [0, 1)')
    null = null_probabilities(constraints)
    allowed = [e for e in range(math.floor(len(constraints) * error_fraction) + 1)
               if null[e] * trials < 1e-3]
    if not allowed:
        return None
    errors = max(allowed)
    return dict(errors=errors, null_probability=float(null[errors]), trials=trials,
                expected_false_survivors=float(null[errors] * trials),
                constraints=len(constraints), null_model=NULL_MODEL)


def _window(h, state_range):
    lo, hi = (0, h.size) if state_range is None else state_range
    hi = min(hi, h.size)
    if not 0 <= lo < hi <= h.size:
        raise ValueError(f'invalid state window for {h.family}')
    return lo, hi


def _request(h, segment, constraints, budget, state_range, threads):
    lo, hi = _window(h, state_range)
    if not 1 <= threads <= 256 or h.direction not in (-1, 1) or not 1 <= h.stride <= 1_000_000:
        raise ValueError('invalid threads, direction or stride')
    array = (Observation * len(constraints))(*(c.native() for c in constraints))
    return ScanRequest(Family.of(h.family), Mapping.of(h.mapping), h.stride, h.direction,
                       h.xor, segment.draw_n, budget, threads, lo, hi, array, len(array),
                       None, 0, None, 0, segment.signs)


def native_scan(segment, h, constraints, budget, *, state_range=None, threads=1, xors=None):
    """Survivors of ``h``; with ``xors``, of ``h`` under each listed XOR in one
    pass, keyed by XOR."""
    if not constraints or not 0 <= budget < len(constraints):
        raise ValueError('invalid constraint error budget')
    request = _request(h, segment, constraints, budget, state_range, threads)
    if xors is not None:
        if not 1 <= len(xors) <= 128:
            raise ValueError('one pass scores 1 to 128 XORs')
        listed = (ct.c_uint32 * len(xors))(*xors)
        request.xors, request.xor_count = listed, len(listed)
    output = (Hit * CAPACITY)()
    request.hits, request.capacity = output, len(output)
    count = scan(request)
    if count > len(output):
        raise ValueError(f'{count} survivors exceed capacity; more evidence is required')
    hits = [(int(v.xor), dict(state=int(v.state), errors=int(v.errors), sign=int(v.sign))) for v in output[:count]]
    if xors is None:
        return [hit for _, hit in hits]
    keyed = {x: [] for x in xors}
    for x, hit in hits:
        keyed[x].append(hit)
    return keyed


def native_values(h, seed, length, *, draw_n=129):
    segment = Segment(dict(kind='other', cols=[], values=[], draw_n=draw_n))
    request = _request(h, segment, [], 0, (seed, seed + 1), 1)
    values = (ct.c_uint32 * length)()
    request.values, request.length = values, length
    scan(request)
    return np.asarray(values).astype(np.int64)


def mapping_values(states, mapping, n=129):
    u = states.astype(np.float64) / (1 << 24)
    if mapping == 'int129-b32':
        return ((states.astype(np.float32) / np.float32(1 << 24)) * np.float32(n)).astype(np.int64)
    if mapping == 'int129-b64':
        return (u * n).astype(np.int64)
    if mapping == 'int128':
        return (u * (n - 1)).astype(np.int64)
    if mapping == 'int129-half':
        return np.floor(u * n + .5).astype(np.int64)
    if mapping == 'cint':
        return np.rint(u * n).astype(np.int64)
    if mapping == 'int130-mod129':
        return (u * (n + 1)).astype(np.int64) % n
    if mapping == 'reverse7':
        v = (u * n).astype(np.int64)
        return sum(((v >> j) & 1) << (6 - j) for j in range(7))
    if mapping == 'mod':
        return states.astype(np.int64) % n
    raise ValueError('not a VB6 mapping')


def numpy_values(h, seed, cols, draw_n=129):
    return np.array([int(mapping_values(np.array([jump(seed, 1 + h.direction * h.stride * int(p))],
                                                 dtype=np.uint64), h.mapping, draw_n)[0]) ^ h.xor for p in cols])


def numpy_scan(segment, h, constraints, budget, *, state_range=None, chunk_size=1 << 18):
    if h.family != 'vb6':
        raise ValueError('NumPy scanner is for VB6 only')
    if not constraints or not 0 <= budget < len(constraints) or chunk_size < 1:
        raise ValueError('invalid constraint error budget or chunk size')
    lo, hi = _window(h, state_range)
    hits = []
    coeffs = {p: affine(1 + h.direction * h.stride * p) for c in constraints for p in c.positions}
    for start in range(lo, hi, chunk_size):
        states = np.arange(start, min(start + chunk_size, hi), dtype=np.uint64)
        errors = np.zeros((segment.signs, len(states)), dtype=np.int32)
        for c in constraints:
            score = np.zeros(len(states), dtype=np.int64)
            for p, w in zip(c.positions, c.weights):
                a, b = coeffs[p]
                score += w * (mapping_values((states * np.uint64(a) + np.uint64(b)) & np.uint64(MASK),
                                             h.mapping, segment.draw_n) ^ h.xor)
            errors[0] += score != c.residue if c.exact else (score - c.residue) % c.modulus != 0
            if segment.signs == 2:
                errors[1] += -score != c.residue if c.exact else (-score - c.residue) % c.modulus != 0
            keep = np.min(errors, axis=0) <= budget
            states, errors = states[keep], errors[:, keep]
            if not len(states):
                break
        for j, sign in enumerate((1, -1)[:segment.signs]):
            hits.extend(dict(state=int(s), errors=int(e), sign=sign)
                        for s, e in zip(states, errors[j]) if e <= budget)
        if len(hits) > CAPACITY:
            raise ValueError('survivors exceed capacity; more evidence is required')
    return hits


def _any_scan(segment, h, constraints, budget, *, state_range=None, threads=1):
    """The kernel when built; the 24-bit linear congruential generator also
    runs in NumPy without it."""
    if backend is None and h.family == 'vb6':
        return numpy_scan(segment, h, constraints, budget, state_range=state_range)
    return native_scan(segment, h, constraints, budget, state_range=state_range, threads=threads)


#: lib.rs ``rejection_draw``: a generator that fails this many rejection tries in a
#: row draws REJECTED, which matches no observation.
REJECTION_TRIES = 64
REJECTED = 0xFFFFFFFF


def generator_values(h, seed, length, *, draw_n=129):
    if h.family == 'vb6':
        return numpy_values(h, seed, range(length), draw_n)
    return native_values(h, seed, length, draw_n=draw_n)


def _validate(segment, h, hit, budget):
    if segment.kind != 'phase':
        return True
    cols = np.asarray(segment.row['cols'], dtype=np.int64)
    edges = segment.row.get('increments', [])
    length = max([int(c) for c in cols] + [int(v['col']) + 1 for v in edges]) + 1
    values = generator_values(h, hit['state'], length, draw_n=segment.draw_n)
    if np.any(values == REJECTED):
        return False
    predicted = values[cols]
    if not segment.ramp:
        residue = np.asarray(segment.row['residue']) - hit['sign'] * predicted
        modulus = np.asarray(segment.row['modulus'])
        votes = np.count_nonzero((residue[None, :] - np.arange(128)[:, None]) % modulus == 0, axis=1)
        offset = int(votes.argmax())
        errors, count = len(cols) - int(votes[offset]), len(cols)
        exact = set(segment.row.get('exact_increment_cols', []))
        for edge in edges:
            col = edge['col']
            mod = edge.get('modulus', 128 if edge.get('exact') or col in exact else 16)
            delta = edge['value'] - hit['sign'] * (values[col + 1] - values[col])
            errors += abs((delta + mod / 2) % mod - mod / 2) > .5
            count += 1
        hit['validation'] = dict(errors=int(errors), observations=count, offset=offset)
        return errors <= math.floor(count * budget)
    try:
        check = nuisance(segment.row, predicted, hit['sign'])
    except ValueError:
        # A reading that cannot be compared cannot confirm an exact candidate.
        return False
    hit['increment_validation'] = check
    return check['errors'] <= math.floor(check['increments'] * budget)


def scan_tier(segment, tier, *, state_range=None, threads=1, error_fraction=.15,
              catalogue=None, interleaved=True, direct_known_empty=False):
    """``direct_known_empty`` skips the direct scans, whose survivors are known
    to be none, and runs only the parity searches that follow them."""
    catalogue = list(hypotheses(tier) if catalogue is None else catalogue)
    trials = tier_trials(tier)
    scans, survivors = [], []
    full = threshold(segment.constraints, trials, error_fraction)
    if full is None:
        return dict(tier=tier, verdict='NOT DERIVABLE', survivors=[], scans=[],
                    reason='insufficient independent evidence for the tier false-alarm budget')
    coarse = [Constraint(c.positions, c.weights, c.residue % min(c.modulus, 16), min(c.modulus, 16))
              for c in segment.constraints]
    coarse_budget = (threshold(coarse, trials, error_fraction) if tier == 1 and
                     all(not c.exact and c.modulus % 16 == 0 for c in segment.constraints) else None)
    def plan(h):
        is_xor = tier == 1 and h.xor_pass
        bound = coarse_budget if is_xor else full
        # Full-resolution evidence still permits each high-bit hypothesis directly.
        return is_xor, bound, range(h.xor, 128, 16) if is_xor and bound is None else (h.xor,)

    # The kernel scores every XOR of one generator, mapping, stride and direction
    # in a single pass over the states, sharing each draw among them.
    batches = defaultdict(list)
    for h in catalogue:
        batches[h.family, h.mapping, h.stride, h.direction, h.xor_pass].extend(plan(h)[2])
    numpy = backend is None
    single = {key: numpy or len(set(xors)) == 1 for key, xors in batches.items()}
    total = sum(len(plan(h)[2]) for h in catalogue if single[h.family, h.mapping, h.stride, h.direction, h.xor_pass])
    total += sum(not v for v in single.values())
    done = 0
    passes = {}
    if direct_known_empty:
        log.info('exact battery: tier %d direct scans known empty, parity searches only', tier)
    for h in [] if direct_known_empty else catalogue:
        is_xor, bound, refinements = plan(h)
        constraints = coarse if is_xor else segment.constraints
        for xor in refinements:
            trial = Hypothesis(h.family, h.mapping, h.stride, h.direction, xor, h.xor_pass)
            direct = bound is None
            evidence, gate = (segment.constraints, full) if direct else (constraints, bound)
            started = time.perf_counter()
            key = h.family, h.mapping, h.stride, h.direction, h.xor_pass
            ran = single[key] or key not in passes
            if single[key]:
                hits = _any_scan(segment, trial, evidence, gate['errors'], state_range=state_range,
                                 threads=threads)
            else:
                if key not in passes:
                    passes[key] = native_scan(segment, trial, evidence, gate['errors'], state_range=state_range,
                                              threads=threads, xors=sorted(set(batches[key])))
                hits = passes[key][xor]
            lo, hi = _window(trial, state_range)
            scans.append(dict(**trial.report(), backend='numpy' if numpy else 'native', states=hi - lo,
                              seconds=time.perf_counter() - started, candidates=len(hits), **gate))
            if ran:
                done += 1
                log.info('exact battery: tier %d scan %d/%d %s %s stride %d dir %d, %d xors over %d states, '
                         '%d candidates, %.1f s', tier, done, total, h.family, h.mapping, h.stride, h.direction,
                         1 if single[key] else len(set(batches[key])), hi - lo, len(hits), scans[-1]['seconds'])
            for hit in hits:
                high = range(h.xor, 128, 16) if is_xor and not direct else (xor,)
                original_hit = hit
                for resolved in high:
                    hit = dict(original_hit)
                    final_h = Hypothesis(h.family, h.mapping, h.stride, h.direction, resolved, h.xor_pass)
                    if is_xor and not direct:
                        exact = _any_scan(segment, final_h, segment.constraints, full['errors'],
                                          state_range=(hit['state'], hit['state'] + 1), threads=threads)
                        matching = [v for v in exact if v['sign'] == hit['sign']]
                        if not matching:
                            continue
                        hit = matching[0]
                    if _validate(segment, final_h, hit, error_fraction):
                        survivors.append(dict(**final_h.report(), **hit,
                                              **{k: v for k, v in full.items() if k != 'errors'},
                                              threshold=full['errors']))
    if survivors:
        return dict(tier=tier, verdict='DERIVABLE', survivors=survivors, scans=scans)
    parity_results = []
    if tier == 1 and interleaved and segment.kind == 'phase':
        parity_catalogue = [h for h in catalogue if h.stride == 2]
        if parity_catalogue:
            for parity in (0, 1):
                parity_results.append(scan_tier(segment.parity(parity), tier, state_range=state_range,
                    threads=threads, error_fraction=error_fraction, catalogue=parity_catalogue,
                    interleaved=False))
            if all(r['survivors'] for r in parity_results):
                survivors = [dict(construction='parity', streams=[r['survivors'] for r in parity_results])]
    return dict(tier=tier, verdict='DERIVABLE' if survivors else 'NOT DERIVABLE',
                survivors=survivors, scans=scans, parity=parity_results)


def battery(row, *, state_range=None, threads=1, error_fraction=.15, catalogues=None, top_tier=3):
    """Tiers 1 to ``top_tier`` in turn, stopping at the first with a survivor.
    Tiers 2 and 3 need the native kernel and refuse without it."""
    segment = row if isinstance(row, Segment) else Segment(row)
    tiers = []
    for tier in range(1, top_tier + 1):
        result = scan_tier(segment, tier, state_range=state_range, threads=threads,
                           error_fraction=error_fraction,
                           catalogue=None if catalogues is None else catalogues[tier])
        tiers.append(result)
        if result['survivors']:
            break
    return dict(verdict=tiers[-1]['verdict'], tier=tiers[-1]['tier'] if tiers[-1]['survivors'] else None,
                survivors=tiers[-1]['survivors'], tiers=tiers,
                search_scope='full' if state_range is None else 'window', state_range=state_range,
                native_threads=threads, thread_backend='native' if backend is not None else 'numpy',
                limitations=['NOT DERIVABLE excludes only the enumerated hypotheses and state windows.',
                             'Null probabilities assume independent uniform lattice observations.',
                             'Row constants and unsupported XOR high bits remain unidentifiable.',
                             'PCG32 uses reference initstate=seed, initseq=54; xoshiro uses SplitMix64 expansion.',
                             'Other columns must identify generator draws, including rejection gaps.'])


# --------------------------------------------------------------------------- #
# Resultant phase fit for observer rows: real-valued increments under the
# integer-ramp nuisance. With the fractional ramp removed an increment is
# sign*pi + k (mod m), pi the generator's draw difference, k an unknown integer
# and m = 128/order, so the data drop out. Stage 1 keeps a state when the
# resultant R = |sum exp(2 pi i (delta - sign*pi)/m)| reaches rho*n; R does not
# depend on k. Under a wrong state the terms are uniform and P(R >= rho n) is at
# most I0(lam)^n / I0(lam rho n) for any lam >= 0. The Rayleigh figure
# exp(-rho^2 n) (Mardia and Jupp 2000) lies above that bound from n = 11, so
# sizing each tier's fewest increments by it is valid, if conservative. Stage 2
# ranks the survivors by a von Mises score on the gauge-fixed cells; the leader
# must beat every competitor, including the generator's alias class, by MARGIN.

QUANT = 8
SCALE = 1 << 12
RHO = (17, 20)
FALSE_SURVIVORS = 1e-3
#: Stage 1 scores the row's most confident increments, this many. At rho
#: 0.85 tier 1 needs 47, the truth keeps R/n >= 0.85 to about 2.9 units of
#: increment noise, and a wrong lane is pruned after about 17 terms; stage 2
#: still scores every cell.
STAGE_ONE = 60
#: Origin registrations of one burst (observer offsets -2..2), each a trial.
REGISTRATIONS = 5
#: The observer's noise estimate never falls below 0.001 of the median cell
#: magnitude (observe._tone_cells), so a cell's 1 - conf is no finer.
NOISE_RESOLUTION = 1e-3
#: The observer's own phase error, in lattice units (sd), which its confidence
#: does not report: the truth's residual on built-in bursts through the
#: observer at noise 0.002 has sd 0.18-0.21 units where conf claims 0.05, and
#: 0.09-0.12 on the rendered test bursts where it claims 0.035.
OBSERVER_ERROR = .2
#: Margin, in von Mises log-likelihood, by which a stage-2 leader must beat
#: every competitor. Planted built-in PSK rows 0-2, four seeds each at
#: increment noise 0.2 to 0.6 units, scored against their 63 aliases and two
#: origin shifts: no competitor came within 192.2 of the truth (alias d = 2^18
#: at 0.6 units; at 0.2 units the closest was 849.6), so the largest alias
#: advantage seen is -192.2. The margin sits 292 above that and below the
#: smallest lead, so those rows resolve.
MARGIN = 100.
#: A leader's cell more than this many of its own deviations from its
#: prediction leaves the row open: a near-variant table outside the battery,
#: one draw off at sparse cells, can lead every scanned competitor. 3.75 is
#: just above the largest deviation any true row showed (3.55, over 201 rows:
#: planted 0.2-0.6 units, built-in bursts through the observer, rendered test
#: bursts). Five +1 cells are caught in 20 of 20 rows at 0.2 units, 15/20 at
#: 0.3, 8/20 at 0.4, 5/20 at 0.5 and 3/20 at 0.6.
OUTLIER = 3.75


@dataclass(eq=False)
class Increments:
    """A row's stage-1 increments (1/8 unit, mod 8m) at columns col -> col+1,
    the count it had in all, and its gauge-fixed cells mod m with their
    confidences."""
    cols: np.ndarray
    q: np.ndarray
    modulus: int
    cell_cols: np.ndarray = None
    cells: np.ndarray = None
    conf: np.ndarray = None
    available: int = 0

    @property
    def n(self):
        return len(self.cols)

    def shift(self, other):
        """``o`` when ``other`` is these increments moved ``o`` columns along."""
        if self.modulus != other.modulus or self.n != other.n or not self.n or not np.array_equal(self.q, other.q):
            return None
        o = int(other.cols[0] - self.cols[0])
        return o if np.array_equal(self.cols + o, other.cols) else None


def increments(row):
    """The row's increments when it is an observer phase row under the ramp
    nuisance, else None. Increments of the commonest modulus m are kept, with
    those at multiples of m (marker increments, mod 128) reduced to m; stage 1
    takes the STAGE_ONE whose two cells are most confident."""
    if row.get('kind', 'phase') != 'phase' or row.get('nuisance') != 'ramp' or not row.get('increments'):
        return None
    moduli = Counter(int(v.get('modulus', 16)) for v in row['increments'])
    m = max(moduli, key=lambda k: (moduli[k], -k))
    order = np.argsort(np.asarray(row['cols']))
    measured = np.asarray(row.get('measured', row['residue']), float)[order]
    cell_cols, _, modulus, conf = cells(row)
    trust = dict(zip(cell_cols.tolist(), conf.tolist()))
    kept = [(int(v['col']), float(v['value'])) for v in row['increments'] if int(v.get('modulus', 16)) % m == 0]
    best = sorted(kept, key=lambda v: (-min(trust.get(v[0], 0), trust.get(v[0] + 1, 0)), v[0]))[:STAGE_ONE]
    best.sort()
    cols = np.array([c for c, _ in best], np.int64)
    q = np.rint(np.array([v for _, v in best]) % m * QUANT).astype(np.int64) % (m * QUANT)
    keep = modulus % m == 0
    return Increments(cols, q, m, cell_cols[keep], measured[keep] % m, conf[keep], len(kept))


def _xor_class(x, m):
    x %= m
    return min(x, x ^ (m - 1))


def soft_batches(catalogue, m):
    """Per generator, mapping, stride and direction, the XORs distinct mod m:
    bits at or above m move a draw by multiples of m, and XOR with m - 1
    negates draws mod m up to a constant, which the other sign scores."""
    batches = defaultdict(set)
    for h in catalogue:
        refinements = range(h.xor, 128, 16) if h.xor_pass else (h.xor,)
        batches[h.family, h.mapping, h.stride, h.direction].update(_xor_class(x, m) for x in refinements)
    return {key: sorted(xors) for key, xors in batches.items()}


def soft_trials(tier, m):
    return sum(len(xors) * Hypothesis(*key).size for key, xors in soft_batches(hypotheses(tier), m).items()) \
        * 2 * REGISTRATIONS


def min_increments(tier, m):
    """The fewest increments for which the tier's expected false survivors,
    trials * exp(-rho^2 n), stay at or below FALSE_SURVIVORS (47 for tier 1 at m = 32)."""
    return math.ceil(math.log(soft_trials(tier, m) / FALSE_SURVIVORS) * RHO[1] ** 2 / RHO[0] ** 2)


@lru_cache(maxsize=None)
def soft_tables(m):
    angle = 2 * np.pi * np.arange(QUANT * m) / (QUANT * m)
    return np.rint(SCALE * np.cos(angle)).astype(np.int64), np.rint(SCALE * np.sin(angle)).astype(np.int64)


def _keyed(xors, found):
    keyed = {x: [] for x in xors}
    for x, hit in found:
        keyed[x].append(hit)
    return {x: sorted(hits, key=lambda v: (v['state'], -v['sign'])) for x, hits in keyed.items()}


def _native_resultant(native, seg, h, xors, state_range, threads):
    lo, hi = _window(h, state_range)
    if not 1 <= threads <= 256 or not 1 <= len(xors) <= 128:
        raise ValueError('invalid threads or XOR list')
    m = seg.modulus
    obs = (Observation * seg.n)(*(Observation((ct.c_uint32 * 3)(c, c + 1, 0), (ct.c_int32 * 3)(-1, 1, 0), 0, m)
                                  for c in map(int, seg.cols)))
    cos, sin = soft_tables(m)
    request = ScanRequest(Family.of(h.family), Mapping.of(h.mapping), h.stride, h.direction, 0, 129, 0,
                          threads, lo, hi, obs, len(obs), None, 0, None, 0, 2)
    listed = (ct.c_uint32 * len(xors))(*xors)
    deltas = (ct.c_uint32 * seg.n)(*seg.q.tolist())
    tables = [(ct.c_int32 * len(t))(*t.tolist()) for t in (cos, sin)]
    output = (Hit * CAPACITY)()
    request.xors, request.xor_count = listed, len(listed)
    request.deltas, request.cos, request.sin, request.period = deltas, *tables, len(cos)
    request.rho_num, request.rho_den = RHO
    request.hits, request.capacity = output, len(output)
    count = native.call('scan', request)
    if count == Status.INVALID:
        raise ValueError('table-fit kernel rejected the resultant request')
    if count > len(output):
        raise ValueError(f'{count} survivors exceed capacity; more evidence is required')
    return _keyed(xors, [(int(v.xor), dict(state=int(v.state), sign=int(v.sign), cos=int(v.cos), sin=int(v.sin)))
                         for v in output[:count]])


def _numpy_resultant(seg, h, xors, state_range, *, chunk=1 << 13):
    """The kernel's resultant mode in NumPy for the 24-bit linear congruential
    generator, with the same tables."""
    if h.family != 'vb6':
        raise ValueError('NumPy resultant scan is for VB6 only')
    lo, hi = _window(h, state_range)
    m = seg.modulus
    cos, sin = soft_tables(m)
    positions = np.unique(np.r_[seg.cols, seg.cols + 1])
    left, right = np.searchsorted(positions, seg.cols), np.searchsorted(positions, seg.cols + 1)
    coeffs = np.array([affine(1 + h.direction * h.stride * int(p)) for p in positions], np.uint64)
    bound = (RHO[0] * seg.n * SCALE) ** 2
    found = []
    for start in range(lo, hi, chunk):
        states = np.arange(start, min(hi, start + chunk), dtype=np.uint64)
        raw = (coeffs[:, :1] * states + coeffs[:, 1:]) & np.uint64(MASK)
        draws = mapping_values(raw, h.mapping)
        for x in xors:
            v = draws ^ x
            pi = v[right] - v[left]
            for sign in (1, -1):
                at = (seg.q[:, None] - QUANT * sign * pi) & (QUANT * m - 1)
                c, s = cos[at].sum(0), sin[at].sum(0)
                for i in np.flatnonzero(RHO[1] ** 2 * (c * c + s * s) >= bound):
                    found.append((x, dict(state=int(states[i]), sign=sign, cos=int(c[i]), sin=int(s[i]))))
        if len(found) > CAPACITY:
            raise ValueError('survivors exceed capacity; more evidence is required')
    return _keyed(xors, found)


def resultant_scan(seg, h, xors, *, state_range=None, threads=1):
    """Stage-1 survivors of ``h``'s generator, mapping, stride and direction
    under each listed XOR, keyed by XOR: states whose resultant clears
    R^2 >= (RHO)^2 n^2 in exact integers, with their cosine and sine sums."""
    if backend is None:
        if h.family != 'vb6':
            raise NativeUnavailable(f'the {h.family} resultant scan')
        return _numpy_resultant(seg, h, xors, state_range)
    return _native_resultant(backend, seg, h, xors, state_range, threads)


def stage_one(seg, *, tiers=(1,), catalogues=None, state_range=None, threads=1):
    survivors, scans, short = [], [], []
    for tier in tiers:
        needed = min_increments(tier, seg.modulus)
        if seg.n < needed:
            short.append(dict(tier=tier, increments=seg.n, needed=needed))
            continue
        catalogue = hypotheses(tier) if catalogues is None else catalogues.get(tier, ())
        batches = soft_batches(catalogue, seg.modulus)
        for i, (key, xors) in enumerate(batches.items()):
            h = Hypothesis(*key)
            started = time.perf_counter()
            keyed = resultant_scan(seg, h, xors, state_range=state_range, threads=threads)
            lo, hi = _window(h, state_range)
            scans.append(dict(tier=tier, family=h.family, mapping=h.mapping, stride=h.stride, direction=h.direction,
                              xors=xors, states=hi - lo, seconds=time.perf_counter() - started,
                              candidates=sum(map(len, keyed.values()))))
            log.info('phase fit stage 1: tier %d batch %d/%d %s %s stride %d dir %d, %d xors over %d states, '
                     '%d candidates, %.1f s', tier, i + 1, len(batches), h.family, h.mapping, h.stride, h.direction,
                     len(xors), hi - lo, scans[-1]['candidates'], scans[-1]['seconds'])
            for x, hits in keyed.items():
                for hit in hits:
                    r = math.hypot(hit['cos'], hit['sin']) / (seg.n * SCALE)
                    survivors.append(dict(Hypothesis(*key, x, bool(x)).report(), tier=tier, **hit, r=r))
    return dict(survivors=survivors, scans=scans, short=short, increments=seg.n, modulus=seg.modulus)


def _shifted_stage_one(trial, first, seg):
    """``trial`` moved to ``seg`` when ``seg`` is ``first`` moved ``o`` columns
    along and every scan was a full-period 24-bit linear congruential scan: column c + o from state s
    is column c from s advanced direction*stride*o draws, so each survivor
    moves back by that many and an empty scan stays empty."""
    o = first.shift(seg)
    if o is None or trial['short'] or any(v['family'] != 'vb6' for v in trial['scans']):
        return None
    moved = [dict(v, state=jump(v['state'], -v['direction'] * v['stride'] * o)) for v in trial['survivors']]
    return dict({k: v for k, v in trial.items() if k != 'origin_offset'}, survivors=moved, scans=[],
                shifted_from=trial['origin_offset'], shift=o)


def deviation(conf):
    """A cell's phase deviation in lattice units from the observer's noise.
    Its 1 - conf is noise magnitude over amplitude; for complex Gaussian noise
    the median of that is sqrt(2 ln 2) times the per-component deviation, which
    is the phase deviation in radians. OBSERVER_ERROR adds in quadrature."""
    nu = np.maximum(1 - np.asarray(conf, float), NOISE_RESOLUTION)
    return np.hypot(128 / (2 * np.pi) * nu / math.sqrt(2 * math.log(2)), OBSERVER_ERROR)


def kappa(conf, m):
    """Von Mises concentration on the mod-m circle at the row's median cell
    deviation. The confidence also carries the reference cell's noise, a
    common gauge, so this overstates a noisy cell's deviation and understates
    kappa."""
    return 1 / (2 * np.pi * float(deviation(np.median(conf))) / m) ** 2


def _hypothesis(v):
    return Hypothesis(**{k: v[k] for k in ('family', 'mapping', 'stride', 'direction', 'xor', 'xor_pass')})


def _draws(h, states, cols):
    """(states, cols) draws of ``h`` from each state."""
    cols = np.asarray(cols)
    if h.family == 'vb6':
        coeffs = np.array([affine(1 + h.direction * h.stride * int(c)) for c in cols], np.uint64)
        raw = (np.asarray(states, np.uint64)[:, None] * coeffs[:, 0] + coeffs[:, 1]) & np.uint64(MASK)
        return mapping_values(raw, h.mapping) ^ h.xor
    return np.stack([generator_values(h, s, int(cols.max()) + 1)[cols] for s in states])


def _scores(seg, draws, sign, k):
    """kappa * max over ramp and gauge of sum cos(2 pi (c - sign*g - ramp*col - gauge)/m), with
    the cells that maximum predicts, per row of ``draws``. The ramp is fitted
    continuously: the observer's fractional ramp comes from increments on a
    one-unit circle and leaves units of drift across a noisy row."""
    m = seg.modulus
    cols = seg.cell_cols - seg.cell_cols[0]
    x = np.exp(2j * np.pi * (seg.cells - sign * draws) / m)
    size = 1 << max(13, int(8 * (cols[-1] + 1)).bit_length())
    spread = np.zeros((len(x), size), complex)
    spread[:, cols] = x
    f = np.abs(np.fft.fft(spread, axis=1)).argmax(1).astype(float)
    for width in (1, 1 / 16, 1 / 256, 1 / 4096, 1 / 65536):
        trial = f[:, None] + np.linspace(-width, width, 33)
        z = np.einsum('sn,sfn->sf', x, np.exp(-2j * np.pi * trial[:, :, None] * cols / size))
        best = np.abs(z).argmax(1)
        f = trial[np.arange(len(x)), best]
    z = np.einsum('sn,sn->s', x, np.exp(-2j * np.pi * f[:, None] * cols / size))
    predicted = (sign * draws + m * f[:, None] * cols / size + np.angle(z)[:, None] * m / (2 * np.pi)) % m
    return k * np.abs(z), predicted


def _differ(a, b, m):
    return np.abs((a - b + m / 2) % m - m / 2) > .5


def _table(h, states, sign, length):
    values = sign * _draws(h, states, np.arange(length)).astype(np.int64)
    return (values - values[:, :1]) % 128


def rank(segments, entries, length):
    """Stage 2. ``entries`` are (registration, survivor) pairs scored on that
    registration's gauge-fixed cells; the leader's competitors are the other
    survivors, its LCG alias class (states s + d, d a multiple of
    size*min(m, 32)/2048: size/64 at m = 32, size/128 at m = 16; the ramp free)
    and its one-column origin shifts (state stepped one draw), all on the
    leader's cells. A competitor drawing the leader's whole row table is the
    same answer, not a rival. The leader resolves only with that margin and no
    cell beyond OUTLIER of its own deviations. Returns the leader with its
    margin, outliers and every competitor's deficit and differing-cell count D."""
    k = kappa(segments[0].conf, segments[0].modulus)
    scored = []
    for j, v in entries:
        score, predicted = _scores(segments[j], _draws(_hypothesis(v), [v['state']], segments[j].cell_cols),
                                   v['sign'], k)
        scored.append((float(score[0]), j, v, predicted[0]))
    best, j, lead, mine = max(scored, key=lambda t: t[0])
    seg, h, sign = segments[j], _hypothesis(lead), lead['sign']
    groups = []
    if Family.of(h.family) in LCG and h.size & (h.size - 1) == 0:
        step = h.size * min(seg.modulus, 32) // 2048
        groups += [(f'alias 2^{(step * a & -step * a).bit_length() - 1}', (lead['state'] + step * a) % h.size)
                   for a in range(1, h.size // step)]
    if h.family == 'vb6':
        groups += [(f'origin {o:+d}', jump(lead['state'], o * h.direction * h.stride)) for o in (-1, 1)]
    rivals = []
    if groups:
        states = [s for _, s in groups]
        scores, predicted = _scores(seg, _draws(h, states, seg.cell_cols), sign, k)
        rivals += [(kind, dict(lead, state=s), float(v), p) for (kind, s), v, p in zip(groups, scores, predicted)]
    named = {(h, sign, s) for _, s in groups}
    rivals += [('survivor', w, s, p) for s, _, w, p in scored
               if w is not lead and (_hypothesis(w), w['sign'], w['state']) not in named]
    table = _table(h, [lead['state']], sign, length)[0]
    competitors, same = [], 0
    for kind, w, score, predicted in rivals:
        if np.array_equal(_table(_hypothesis(w), [w['state']], w['sign'], length)[0], table):
            same += 1
            continue
        competitors.append(dict(kind=kind, **{key: w[key] for key in ('family', 'mapping', 'stride', 'direction',
                                                                       'xor', 'state', 'sign')},
                                delta=best - score, D=int(np.count_nonzero(_differ(predicted, mine, seg.modulus)))))
    margin = min((c['delta'] for c in competitors), default=None)
    residual = np.abs((seg.cells - mine + seg.modulus / 2) % seg.modulus - seg.modulus / 2)
    outliers = int(np.count_nonzero(residual > OUTLIER * deviation(seg.conf)))
    return dict(lead, origin_offset=lead.get('origin_offset', 0), score=best, kappa=k, margin=margin,
                outliers=outliers, resolved=(margin is None or margin >= MARGIN) and not outliers,
                same_table=same, competitors=competitors)


def _expand(lead, offset, length, xor):
    """The leader's row table under registration ``offset`` and ``xor``."""
    h = dataclasses.replace(_hypothesis(lead), xor=xor, xor_pass=bool(xor))
    state = jump(lead['state'], h.direction * h.stride * (lead['origin_offset'] - offset))
    return dict(origin_offset=offset, xor=xor, residue=_table(h, [state], lead['sign'], length)[0].tolist())


def _high_xors(x, m):
    """``x`` with every combination of its bits from m to 32: they move draws by
    multiples of m that differ cell by cell, so increments mod m cannot tell
    them apart but a decode can. Bit 64 moves every draw by 64 mod 128, a row
    constant, and XOR with m - 1 is another of these under the other sign."""
    bits = [b for b in (16, 32) if b >= m]
    return sorted({x ^ sum(c) for r in range(len(bits) + 1) for c in combinations(bits, r)})


def _resultant_row(family, band, seed_rows, *, state_range, catalogues, threads, top_tier, **facts):
    started = time.perf_counter()
    segments = [increments(r) for r in seed_rows]
    offsets = [r.get('origin_offset', 0) for r in seed_rows]
    trials, scanned = [], []
    for seg, offset in zip(segments, offsets):
        derived = next(filter(None, (_shifted_stage_one(t, first, seg) for first, t in scanned)), None) \
            if SHIFTED_REGISTRATIONS and state_range is None else None
        trial = dict(origin_offset=offset, **(derived or stage_one(
            seg, tiers=range(1, top_tier + 1), catalogues=catalogues, state_range=state_range, threads=threads)))
        if derived is None:
            scanned.append((seg, trial))
        trials.append(trial)
    reference = offsets.index(0) if 0 in offsets else 0
    entries = {}
    for i, trial in enumerate(trials):
        for v in trial['survivors']:
            j, state = i, v['state']
            if v['family'] == 'vb6':
                # For the 24-bit linear congruential generator, survivors are the
                # reference registration's survivors, jumped by the offset.
                j = reference
                state = jump(state, v['direction'] * v['stride'] * (offsets[i] - offsets[reference]))
            key = j, state, *(v[k] for k in ('family', 'mapping', 'stride', 'direction', 'xor', 'sign'))
            entries.setdefault(key, (j, dict(v, state=state, origin_offset=offsets[j])))
    length = 411 if family == 'psk' else 409
    log.info('phase fit %s row %d: stage 1 done, %d registrations, %d entries to rank, %.0f s', family, band,
             len(trials), len(entries), time.perf_counter() - started)
    leader = rank(segments, list(entries.values()), length) if entries else None
    confirmable = family == 'psk' and band < 2
    predictions = []
    if leader is None:
        reason = 'too few increments' if all(t['short'] and not t['scans'] for t in trials) else 'no surviving generator'
    elif leader['outliers']:
        reason = 'leader leaves cells beyond their noise'
    elif not leader['resolved']:
        reason = 'no leader by the margin'
    elif confirmable:
        reason = 'margin leader awaits frame confirmation'
        shifts = offsets if leader['family'] == 'vb6' else [leader['origin_offset']]
        predictions = [dict(family=family, row=band, cols=list(range(length)), modulus=[128] * length,
                            provenance='DERIVED-FROM-AIR', **_expand(leader, o, length, x))
                       for x in _high_xors(leader['xor'], segments[reference].modulus) for o in shifts]
    else:
        reason = 'no frame confirms this row; leader kept as a candidate'
    log.info('phase fit %s row %d: %d registrations, %d survivors, leader %s, %.0f s', family, band, len(trials),
             len(entries), 'none' if leader is None else
             f"margin {leader['margin'] if leader['margin'] is None else round(leader['margin'], 1)}",
             time.perf_counter() - started)
    report = dict(family=family, row=band, method='resultant',
                  verdict='DERIVABLE' if entries else 'OPEN' if reason == 'too few increments' else 'NOT DERIVABLE',
                  survivors=[v for _, v in entries.values()], leader=leader, materialized=False,
                  materialization_reason=reason, candidate_predictions=predictions,
                  tier=None if leader is None else leader['tier'], increments=segments[reference].n,
                  available=segments[reference].available,
                  needed={t: min_increments(t, segments[reference].modulus) for t in range(1, top_tier + 1)},
                  modulus=segments[reference].modulus, scans=trials[reference]['scans'],
                  short=trials[reference]['short'], **facts)
    if len(trials) > 1:
        report['registrations'] = trials
    return report


#: The median tone-cell confidence below which a PSK row is left open unsearched:
#: below it a row can only end as a candidate, at hours of search. Built-in-table
#: bursts through the observer clear the stage-2 margin MARGIN at a median margin
#: of 194 (confidence 0.969, 6 of 6 resolved) and 122 (0.958-0.962, 11 of 12),
#: and not at 85 (0.950-0.955, 0 of 12) or below. The floor is the top of that
#: last band, so every band that resolved is searched. The truth still passes
#: stage 1 down to 0.670 (lost from 0.627), so --phase-floor 0.65 searches every
#: row that can give a candidate.
PHASE_FLOOR = .955

#: Off only in the test that proves the shortcut against a scan of every registration.
SHIFTED_REGISTRATIONS = True


def _shift(a, b):
    """``o`` when every constraint of segment ``b`` is one of ``a``'s moved ``o``
    columns along, else ``None``."""
    if a.signs != b.signs or not a.constraints or len(a.constraints) != len(b.constraints):
        return None
    o = min(p for c in b.constraints for p in c.positions) - min(p for c in a.constraints for p in c.positions)
    moved = {(tuple(p + o for p in c.positions), c.weights, c.residue, c.modulus, c.exact) for c in a.constraints}
    return o if moved == {(c.positions, c.weights, c.residue, c.modulus, c.exact) for c in b.constraints} else None


def _shifted_empty(trial, segment, o, *, catalogues, threads):
    # Shifting a segment moves every direct survivor, so an empty tier-1 result stays
    # empty; only the parity searches, which are not shift-equivariant, need rerunning.
    if [t['tier'] for t in trial['tiers']] != [1] or 'reason' in trial['tiers'][0]:
        return None
    tier = scan_tier(segment, 1, threads=threads, catalogue=None if catalogues is None else catalogues[1],
                     direct_known_empty=True)
    return dict({k: v for k, v in trial.items() if k != 'origin_offset'}, verdict=tier['verdict'],
                tier=1 if tier['survivors'] else None, survivors=tier['survivors'], tiers=[tier],
                shifted_from=trial['origin_offset'], shift=o)


def _shifted_battery(trial, first, segment, **options):
    """The battery of ``segment`` from ``trial``'s, when ``segment`` is the
    trial's cells moved ``o`` columns along and every survivor is a direct
    full-period 24-bit linear congruential hit: the scan covers every state, and column ``c + o`` from
    state ``s`` is column ``c`` from ``s`` advanced ``direction*stride*o`` draws, so
    each survivor moves back by that many. Anything else is scanned afresh."""
    o = _shift(first, segment)
    survivors = trial['survivors']
    if o is None:
        return None
    if not survivors:
        return _shifted_empty(trial, segment, o, **options)
    if any(v.get('construction') or v['family'] != 'vb6' for v in survivors):
        return None
    moved = [dict(v, state=jump(v['state'], -v['direction'] * v['stride'] * o)) for v in survivors]
    if not all(_validate(segment, Hypothesis(**{k: v[k] for k in ('family', 'mapping', 'stride', 'direction',
                                                                  'xor', 'xor_pass')}), v, .15) for v in moved):
        return None
    return dict({k: v for k, v in trial.items() if k != 'origin_offset'},
                survivors=moved, shifted_from=trial['origin_offset'], shift=o)


def row_confidence(registrations):
    """The median cell confidence of the measured row the fit searches."""
    return float(np.median(cells(registrations[0])[3]))


#: Two readings corroborate each other when the weighted resultant S of their
#: increment differences reaches S^2 >= W2 ln(tests/FALSE_SURVIVORS), W1 and W2
#: the sums of the weights and of their squares: a chance pair exceeds that with
#: probability exp(-S^2/W2) in the Gaussian limit, the Rayleigh figure stage 1
#: uses, which it finds above the exact bound from n = 11 at equal weights; so
#: the effective count W1^2/W2 must reach MIN_EFFECTIVE. A pair's weight is the
#: product of its two increments' expected agreement with their table, from the
#: cells' confidences, so confident stretches carry the comparison wherever two
#: readings overlap. Unweighted, a pair scores about the product of its
#: readings' R/n against the table: 1028's built-in readings score 0.61-0.99, so
#: two at 0.65 meet at 0.42, while readings that hold no table meet at 0.09
#: median and 0.17 at most at n near 350, where the figure needs about 0.25.
#: The false rate is FALSE_SURVIVORS per row for corroboration and per family
#: for the cross-row check.
MIN_EFFECTIVE = 11
#: Column shifts between two readings of one row: each registration is -2..2.
AGREE_SHIFTS = range(-4, 5)
#: A reading whose own increments reach this R/n is a pilot or carrier, not a
#: table: a table's increments are uniform, R/n near 1/sqrt(n).
CONSTANT = .5


def _registered(registrations):
    return next((r for r in registrations if r.get('origin_offset', 0) == 0), registrations[0])


def _steps(row):
    """A phase reading's increments, serialized under the ramp nuisance or
    derived from adjacent cells: columns, values, moduli and deviations in lattice units."""
    if row.get('kind', 'phase') != 'phase':
        return None
    cols, residue, modulus, conf = cells(row)
    if row.get('nuisance') == 'ramp' and 'increments' in row:
        edges = row['increments']
        at = np.array([int(v['col']) for v in edges], np.int64)
        values = np.array([float(v['value']) for v in edges])
        moduli = np.array([int(v.get('modulus', 16)) for v in edges], np.int64)
    else:
        adjacent = np.flatnonzero(np.diff(cols) == 1)
        at, values = cols[adjacent], (residue[adjacent + 1] - residue[adjacent]).astype(float)
        moduli = np.minimum(modulus[adjacent], modulus[adjacent + 1])
    trust = dict(zip(cols.tolist(), conf.tolist()))
    left, right = ([trust.get(int(c) + d, 0.) for c in at] for d in (0, 1))
    return at, values, moduli, np.hypot(deviation(left), deviation(right))


def _modulus(moduli):
    counts = Counter(moduli.tolist())
    return max(counts, key=lambda k: (counts[k], -k))


def _usable(row):
    """The reading's steps when it has enough to compare and is not a constant one."""
    steps = _steps(row)
    if steps is None or len(steps[0]) < MIN_EFFECTIVE:
        return None
    m = _modulus(steps[2])
    if abs(np.mean(np.exp(2j * np.pi * steps[1][steps[2] % m == 0] / m))) >= CONSTANT:
        return None
    return steps


def _phasors(steps, m, length):
    """Each reading's increments mod ``m`` as phasors weighted by their expected agreement with the table."""
    z = np.zeros((len(steps), length), complex)
    for i, (at, values, moduli, deviations) in enumerate(steps):
        keep = moduli % m == 0
        z[i, at[keep]] = np.exp(2j * np.pi * values[keep] / m - (2 * np.pi * deviations[keep] / m) ** 2 / 2)
    return z


def _comparable(w1, w2):
    return (w2 > 1e-9) & (w1 * w1 >= MIN_EFFECTIVE * w2)


def _agree(resultant, w1, w2, tests):
    return _comparable(w1, w2) & (resultant ** 2 >= w2 * math.log(tests / FALSE_SURVIVORS))


def _moved(z, s):
    """``z`` with column c holding column c + s, zero where that falls outside."""
    out = np.zeros_like(z)
    if s >= 0:
        out[:, :z.shape[1] - s] = z[:, s:]
    else:
        out[:, -s:] = z[:, :s]
    return out


def _bursts(readings):
    """A label per reading; overlapping windows of one recording share one."""
    labels = list(range(len(readings)))
    spans = [(s.get('path'), s.get('start'), s.get('stop', s.get('start'))) if (s := r.get('source')) else None
             for r in readings]
    for i, a in enumerate(spans):
        for j in range(i):
            b = spans[j]
            if a and b and a[0] == b[0] and (a[1] == b[1] or a[1] < b[2] and b[1] < a[2]):
                old = labels[i]
                labels = [labels[j] if label == old else label for label in labels]
    return labels


def _comparable_readings(readings, bursts):
    """Whether any independent pair has enough weighted overlap to compare.
    Constant readings can disagree even though they cannot corroborate."""
    steps = [(i, s) for i, r in enumerate(readings)
             if (s := _steps(r)) is not None and len(s[0]) >= MIN_EFFECTIVE]
    if len(steps) < 2:
        return False
    m = min(_modulus(s[2]) for _, s in steps)
    z = _phasors([s for _, s in steps], m, max(int(s[0].max()) for _, s in steps) + 1)
    independent = np.array([[bursts[i] != bursts[j] for j, _ in steps] for i, _ in steps])
    for shift in AGREE_SHIFTS:
        moved = _moved(z, shift)
        w1, w2 = abs(z) @ abs(moved).T, abs(z) ** 2 @ (abs(moved) ** 2).T
        if np.any(independent & _comparable(w1, w2)):
            return True
    return False


def _corroborated(groups):
    """Indices into ``groups`` (readings of one row, each its registrations) of
    the seed and the readings of other bursts that agree with it directly,
    seed first. Choose the star with most partners, ties to most increments;
    within it prefer searchable seeds, then a seed whose best agreement shift
    is zero for a majority of its partners, ties to most increments. [] when
    comparable readings have no partner, None when no independent pair has
    enough overlap to compare."""
    readings = [_registered(g) for g in groups]
    bursts = _bursts(readings)
    if len(set(bursts)) < 2:
        return None
    usable = [(i, steps) for i, r in enumerate(readings) if (steps := _usable(r)) is not None]
    if len(usable) < 2:
        return [] if _comparable_readings(readings, bursts) else None
    labels = [bursts[i] for i, _ in usable]
    m = min(_modulus(steps[2]) for _, steps in usable)
    z = _phasors([steps for _, steps in usable], m, max(int(steps[0].max()) for _, steps in usable) + 1)
    k = len(usable)
    tests = 2 * len(AGREE_SHIFTS) * k * (k - 1) / 2
    linked = np.zeros((k, k), bool)
    best = np.zeros((k, k))
    shifts = np.zeros((k, k), int)
    for s in AGREE_SHIFTS:
        moved = _moved(z, s)
        w1, w2 = abs(z) @ abs(moved).T, abs(z) ** 2 @ (abs(moved) ** 2).T
        for resultant in (z @ moved.conj().T, z @ moved.T):
            agrees = _agree(abs(resultant), w1, w2, tests)
            linked |= agrees
            score = np.divide(abs(resultant), w1, out=np.zeros_like(w1), where=w1 > 0)
            better = agrees & (score > best)
            best[better], shifts[better] = score[better], s
    linked |= linked.T
    linked &= np.array([[a != b for b in labels] for a in labels])
    segments = [increments(readings[i]) for i, _ in usable]
    available = [seg.available for seg in segments]
    seed = max(range(k), key=lambda i: (linked[i].sum(), available[i], -i))
    if not linked[seed].any():
        return [] if _comparable_readings(readings, bursts) else None
    group = [seed, *np.flatnonzero(linked[seed])]
    searchable = [i for i in group if segments[i].n >= min_increments(1, segments[i].modulus)]
    eligible = searchable or group
    registered = [i for i in eligible if 2 * np.count_nonzero(linked[i, group] & (shifts[i, group] == 0)) >
                  np.count_nonzero(linked[i, group])]
    preferred = registered or eligible
    if seed not in preferred:
        seed = max(preferred, key=lambda i: (available[i], -i))
    return [usable[seed][0]] + [usable[j][0] for j in group if j != seed and linked[seed, j]]


def _misplaced(rows):
    """Per (family, row) of ``rows`` (its readings), another row of its family
    whose fitted readings agree more strongly at a nonzero column shift than
    one group's own readings agree at zero. Column c of this row's reading is
    column c + s of the other's. Either row could be the misplaced one.
    At zero shift only identical readings establish a misplaced duplicate;
    correlated generator aliases are not evidence of misplacement.
    """
    usable = {key: steps for key, readings in rows.items()
              if (steps := [s for r in readings if (s := _usable(r)) is not None])}
    keys = sorted(usable, key=lambda key: (key[0] != 'psk', key[1]))
    families = Counter(key[0] for key in rows)
    found = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] != b[0]:
                continue
            m = min(_modulus(steps[2]) for steps in usable[a] + usable[b])
            length = max(int(steps[0].max()) for steps in usable[a] + usable[b]) + 1
            size = 2 * length
            pa, pb = _phasors(usable[a], m, length), _phasors(usable[b], m, length)
            own = []
            for p in (pa, pb):
                w1, w2 = abs(p) @ abs(p).T, abs(p) ** 2 @ (abs(p) ** 2).T
                comparable = _comparable(w1, w2) & ~np.eye(len(p), dtype=bool)
                resultant = np.maximum(abs(p @ p.conj().T), abs(p @ p.T))
                score = np.divide(resultant, w1, out=np.zeros_like(w1), where=comparable)
                own.append(float(score.max()))
            zb, ab, sb = (np.fft.fft(p, size) for p in (pb, abs(pb), abs(pb) ** 2))
            tests = 2 * size * len(pa) * len(pb) * families[a[0]] * (families[a[0]] - 1) / 2
            best = np.zeros(size)
            for row in pa:
                w1, w2 = (np.fft.ifft(np.fft.fft(x, size).conj() * y, axis=-1).real
                          for x, y in ((abs(row), ab), (abs(row) ** 2, sb)))
                for spectrum in (np.fft.fft(row, size), np.fft.fft(row.conj(), size)):
                    resultant = abs(np.fft.ifft(spectrum.conj() * zb, axis=-1))
                    with np.errstate(invalid='ignore', divide='ignore'):
                        best = np.maximum(best, np.where(_agree(resultant, w1, w2, tests), resultant / w1, 0).max(0))
            duplicate = any(all(np.array_equal(x, y) for x, y in zip(sa[:3], sb[:3]))
                            for sa in usable[a] for sb in usable[b])
            if not duplicate:
                best[0] = 0
            # A stronger cross-row match implicates both labels: it cannot
            # tell which of the two groups was assigned to the wrong row.
            best[best <= min(own)] = 0
            if best.any():
                s = int(best.argmax())
                s = s if s < length else s - size
                found.setdefault(a, (b[1], s))
                found.setdefault(b, (a[1], -s))
    return found


def _contradicted_cells(hit, alternatives):
    """Cell contradictions in registrations that confirm the state.

    The validation error budget identifies a generator, not its individual
    cells. Keep the observer's continuous ramp and noise tolerance when real
    measurements are available; rounded cells use the integer nuisance fit.
    """
    contradicted = set()
    h = _hypothesis(hit)
    for group in alternatives:
        for row in group:
            segment, checked = Segment(row), dict(hit)
            if segment.kind != 'phase' or not _validate(segment, h, checked, .15):
                continue
            cols, residue, modulus, conf = cells(row)
            draws = _draws(h, [hit['state']], cols)
            if 'measured' in row:
                measured = np.asarray(row['measured'], float)[np.argsort(row['cols'])]
                for m in np.unique(modulus):
                    keep = modulus % m == 0
                    if segment.ramp:
                        seg = Increments(np.array([], int), np.array([], int), int(m),
                                         cols[keep], measured[keep] % m, conf[keep])
                        _, predicted = _scores(seg, draws[:, keep], hit['sign'], 1.)
                        residual = measured[keep] - predicted[0]
                    else:
                        residual = measured[keep] - hit['sign'] * draws[0, keep]
                        offset = np.angle(np.exp(2j * np.pi * residual / m).sum()) * m / (2 * np.pi)
                        residual -= offset
                    bad = abs((residual + m / 2) % m - m / 2) > OUTLIER * deviation(conf[keep])
                    contradicted.update(cols[keep][bad & (modulus[keep] == m)])
            else:
                ramp = checked['increment_validation']['ramp'] if segment.ramp else 0
                residual = residue - hit['sign'] * draws[0] - ramp * cols
                offsets = np.arange(128)[:, None]
                error = (residual - offsets + modulus / 2) % modulus - modulus / 2
                offset = np.count_nonzero(abs(error) <= .5, axis=1).argmax()
                contradicted.update(cols[abs(error[offset]) > .5])
    return contradicted


def recover_cells(cellmap, *, state_range=None, catalogues=None, threads=1, top_tier=3, floor=PHASE_FLOOR):
    """Per lattice row, the battery's survivors and, where every survivor
    agrees, the exact cells they predict (one row constant left free). A PSK
    row whose median cell confidence is below ``floor`` stays open unsearched.

    Observer rows (real-valued increments, ramp nuisance) take the resultant
    fit instead and are never predicted here: a PSK row 0 or 1 whose stage-2
    leader holds its margin offers that leader's origin and bit-5 XOR
    alternatives as candidate predictions for frame confirmation; every other
    row keeps its leader, if any, only as a candidate."""
    predictions, reports = [], []
    grouped = defaultdict(list)
    for row in cellmap['rows']:
        grouped[row['family'], row['row']].append(row)
    plans = {}
    for key, rows in grouped.items():
        alternatives = [r.get('origin_alternatives', [r]) for r in rows]
        # Only adjacent increments can seed the soft path. All alternatives,
        # including sparse cell readings, still validate exact candidates below.
        readings = [kept for group in alternatives if (kept := [
            r for r in group if r.get('kind', 'phase') != 'phase' or
            r.get('nuisance') != 'ramp' or len(_steps(r)[0])])]
        soft = bool(readings) and all(increments(r) is not None for group in readings for r in group)
        pool = readings if soft else alternatives
        plans[key] = alternatives, soft, pool, _corroborated(pool) if soft else None
    misplaced = _misplaced({key: [_registered(pool[i]) for i in (range(len(pool)) if group is None else group)]
                            for key, (_, _, pool, group) in plans.items()})
    for (family, band) in sorted(plans, key=lambda key: (key[0] != 'psk', key[1])):
        alternatives, soft, pool, group = plans[family, band]
        facts = {} if group is None else dict(corroborated=len(group), readings=len(pool))
        reason = ('readings match row %d shifted %d' % misplaced[family, band] if (family, band) in misplaced else
                  'no corroborated reading' if group == [] else None)
        if reason:
            log.info('phase fit %s row %d: %s', family, band, reason)
            reports.append(dict(family=family, row=band, materialized=False, candidate_predictions=[],
                                materialization_reason=reason, verdict='OPEN', survivors=[], **facts))
            continue
        if group:
            seed_rows = pool[group[0]]
        elif soft:
            seed_rows = max(pool, key=lambda registrations: max(increments(r).available for r in registrations))
        else:
            seed_rows = max(pool,
                            key=lambda registrations: max(len(Segment(r).constraints) for r in registrations))
        confidence = row_confidence(seed_rows)
        if family == 'psk' and confidence < floor:
            log.info('phase fit %s row %d: evidence below floor (median confidence %.3f < %.3f)',
                     family, band, confidence, floor)
            reports.append(dict(family=family, row=band, materialized=False, candidate_predictions=[],
                                materialization_reason='evidence below floor', verdict='OPEN', survivors=[],
                                median_confidence=confidence, floor=floor, **facts))
            continue
        if soft:
            reports.append(_resultant_row(family, band, seed_rows, state_range=state_range, catalogues=catalogues,
                                          threads=threads, top_tier=top_tier, median_confidence=confidence,
                                          floor=floor, **facts))
            continue
        started = time.perf_counter()
        trials, scanned = [], []
        for r in seed_rows:
            segment = Segment(r)
            derived = next(filter(None, (_shifted_battery(trial, first, segment, catalogues=catalogues,
                                                          threads=threads) for first, trial in scanned)),
                           None) if SHIFTED_REGISTRATIONS and state_range is None else None
            trial = dict(origin_offset=r.get('origin_offset', 0), **(derived or battery(
                segment, state_range=state_range, catalogues=catalogues, threads=threads, top_tier=top_tier)))
            if derived is None:
                scanned.append((segment, trial))
            trials.append(trial)
        log.info('phase fit %s row %d: %d registrations, %d scans, %d survivors, %.0f s', family, band,
                 len(trials), sum(len(t['scans']) for r in trials for t in r['tiers']),
                 sum(len(t['survivors']) for t in trials), time.perf_counter() - started)
        result = dict(next((trial for trial in trials if trial['survivors']), trials[0]),
                      survivors=[dict(hit, origin_offset=trial['origin_offset'])
                                 for trial in trials for hit in trial['survivors']])
        if len(trials) > 1:
            result['registrations'] = trials
        length = 411 if family == 'psk' else 409

        def hypothesis(hit):
            return Hypothesis(**{k: hit[k] for k in
                                 ('family', 'mapping', 'stride', 'direction', 'xor', 'xor_pass')})

        def confirmed(hit, group):
            votes = [_validate(Segment(member), hypothesis(hit), dict(hit), .15) for member in group]
            return any(votes)

        result['survivors'] = [hit for hit in result['survivors']
                               if hit.get('construction') == 'parity' or
                               all(confirmed(hit, group) for group in alternatives)]
        if result['verdict'] == 'DERIVABLE' and not result['survivors']:
            result['verdict'] = 'OPEN'

        def expand(hit, count):
            if hit.get('construction') == 'parity':
                # The two streams have independent row constants.
                return None
            vals = hit['sign'] * generator_values(hypothesis(hit), hit['state'], count).astype(int)
            return (vals - vals[0]) % 128

        candidates = [expand(hit, length) for hit in result['survivors']]
        exact, known = [], []
        if candidates and all(v is not None for v in candidates):
            for hit, candidate in zip(result['survivors'], candidates):
                index = next((i for i, v in enumerate(exact) if np.array_equal(candidate, v)), len(exact))
                if index == len(exact):
                    exact.append(candidate)
                    known.append(np.ones(length, bool))
                blocked = [c for c in _contradicted_cells(hit, alternatives) if c < length]
                known[index][blocked] = False
        candidate_predictions = [dict(family=family, row=band, cols=np.flatnonzero(mask).tolist(),
                                      residue=v[mask].tolist(), modulus=[128] * int(mask.sum()),
                                      provenance='DERIVED-FROM-AIR') for v, mask in zip(exact, known)]
        agreed = len(candidate_predictions) == 1
        if agreed:
            predictions.append(candidate_predictions[0])
        reports.append(dict(family=family, row=band, materialized=agreed,
                            candidate_predictions=candidate_predictions,
                            materialization_reason='exact cells agreed' if agreed else
                            'generator fits do not determine exact cells' if candidates else 'no surviving generator',
                            **result))
    return dict(predictions=predictions, rows=reports)


# --------------------------------------------------------------------------- #
# Generators from exact table entries: a record's channel and turbo
# permutations are first occurrences of scaled integer draws, and an index record's
# hop bases are consecutive draws. Exact entries at stated draw positions are a
# battery row; a survivor counts only when it regenerates every exact entry.

TABLES = ('chan', 'turbo', 'allocation')
#: Evidence a permutation prefix carries before it is scanned, in bits. The
#: shortest prefix that carries it is the one least likely to hide a rejected
#: draw, which the stated positions assume away.
PREFIX_BITS = 80


def entry_row(values, n, gaps=None):
    """A battery row of exact draws of ``n``: entry ``i`` (None when open) at
    draw position ``i`` plus the rejected draws ``gaps`` states before it."""
    gaps = [0] * len(values) if gaps is None else list(gaps)
    if len(gaps) != len(values) or min(gaps, default=0) < 0:
        raise ValueError('one nonnegative gap per entry')
    positions = np.arange(len(values)) + np.cumsum(gaps)
    known = [(int(p), int(v)) for p, v in zip(positions, values) if v is not None]
    return dict(kind='other', cols=[p for p, _ in known], values=[v for _, v in known], draw_n=int(n))


def hop_draws(bw, slot, allocation):
    """The hop-base draw behind each column's exact allocation bin."""
    l = layouts()[bw][slot]
    m = l.span // l.step + 1 if l.step > 1 else l.span
    out = []
    for col, alloc in enumerate(allocation):
        draw = None
        for base in () if alloc is None else (alloc, alloc + l.span):
            q = base - l.first - ((col + 1) % 2 if l.step > 1 else 0)
            if q >= 0 and q % l.step == 0 and q // l.step < m:
                draw = q // l.step
                break
        out.append(draw)
    return out, m


def surfaces(bw, slot, entries):
    """``{table: (row, gaps)}`` for each table with exact entries, in draw order."""
    l = layouts()[bw][slot]
    out = {}
    for table, n in (('chan', l.n), ('turbo', l.k)):
        values = list(entries.get(table) or [])
        bits, length = 0., 0
        while length < len(values) and bits < PREFIX_BITS:
            bits += math.log2(n) if values[length] is not None else 0
            length += 1
        if bits:
            out[table] = (entry_row(values[:length], n), [0] * length)
    if entries.get('allocation') and l.kind == 'fsk':
        values, m = hop_draws(bw, slot, entries['allocation'])
        if any(v is not None for v in values):
            out['allocation'] = (entry_row(values, m), [0] * len(values))
    return out


class _Draws:
    """Hypothesis ``h``'s draws from ``state`` in order, each scaled integer draw at its own n."""

    def __init__(self, h, state):
        self.h, self.state, self.position, self.values = h, int(state), 0, {}

    def __call__(self, n):
        p, self.position = self.position, self.position + 1
        if self.h.family == 'vb6':
            return int(numpy_values(self.h, self.state, [p], n)[0])
        values = self.values.get(n)
        if values is None or len(values) <= p:
            values = self.values[n] = native_values(self.h, self.state, max(4096, 2 * p), draw_n=n)
        return int(values[p])


def _permutation(n, draw):
    seen, out = set(), []
    for _ in range(64 * n + 4096):
        v = draw(n)
        if v < n and v not in seen:
            seen.add(v)
            out.append(v)
            if len(out) == n:
                return np.array(out)
    return None


def regenerate(bw, slot, h, state, origin='chan'):
    """The record tables ``h`` draws from ``state``, taken as the state before
    the ``origin`` table's first draw; tables before the origin are None."""
    l = layouts()[bw][slot]
    draw = _Draws(h, state)
    chan = _permutation(l.n, draw) if origin == 'chan' else None
    turbo = _permutation(l.k, draw) if origin in ('chan', 'turbo') else None
    if (origin == 'chan' and chan is None) or (origin != 'allocation' and turbo is None):
        return None
    try:
        other = generate_other(bw, slot, draw)
    except ValueError:
        return None
    return dict(chan=chan, turbo=turbo, other=other)


def _agrees(bw, slot, tables, entries):
    for table in ('chan', 'turbo'):
        exact = [(i, v) for i, v in enumerate(entries.get(table) or []) if v is not None]
        if exact and (tables[table] is None or any(tables[table][i] != v for i, v in exact)):
            return False
    placed = other_to_tables(bw, slot, tables['other'])
    for key, table in (('allocation', 'allocation'), ('reference_bins', 'reference_bins')):
        exact = [(i, v) for i, v in enumerate(entries.get(key) or []) if v is not None]
        if exact and any(placed[table][i] != v for i, v in exact):
            return False
    return True


def fit_record(bw, slot, entries, *, state_range=None, threads=1, error_fraction=.15, catalogues=None,
               top_tier=3):
    """The generator, if any, behind one record's exact entries.

    ``entries`` holds ``chan`` and ``turbo`` (per position, None when open),
    ``allocation`` (per column) and ``reference_bins`` (per reference). The
    battery scans the earliest table with exact entries, so none precedes its
    draws: a permutation prefix with no rejected draw stated before its last
    entry, or the hop draws. A survivor stands only if it regenerates every
    exact entry; the record is predicted only when every standing survivor
    draws the same tables and the origin is the channel permutation, which
    every other table follows."""
    found = surfaces(bw, slot, entries)
    if not found:
        return dict(verdict='NOT DERIVABLE', origin=None, survivors=[], reason='no exact entries')
    origin = next(t for t in TABLES if t in found)
    row, gaps = found[origin]
    result = battery(row, state_range=state_range, threads=threads, error_fraction=error_fraction,
                     catalogues=catalogues, top_tier=top_tier)
    report = dict(origin=origin, surface=dict(table=origin, draw_n=row['draw_n'], positions=row['cols'],
                                              rejected_draws_before=gaps),
                  battery=dict(verdict=result['verdict'], tier=result['tier'],
                               scans=sum(len(t['scans']) for t in result['tiers'])),
                  survivors=[], predicted=None)
    keys = ('family', 'mapping', 'stride', 'direction', 'xor', 'xor_pass')
    standing, predictions = [], []
    for hit in result['survivors']:
        h = Hypothesis(**{k: hit[k] for k in keys})
        tables = regenerate(bw, slot, h, hit['state'], origin)
        if tables is not None and _agrees(bw, slot, tables, entries):
            standing.append(dict(h.report(), state=hit['state']))
            predictions.append(tables)
    report['survivors'] = standing
    if not standing:
        report.update(verdict='NOT DERIVABLE', reason='no generator regenerates every exact entry')
        return report
    report['verdict'] = 'DERIVABLE'
    first = predictions[0]
    alike = all(all(np.array_equal(p[t], first[t]) for t in ('chan', 'turbo', 'other')
                    if first[t] is not None) for p in predictions[1:])
    if not alike:
        report['reason'] = 'standing survivors draw different tables'
    elif origin != 'chan':
        report['reason'] = f'tables before {origin} are not drawn from its state'
    else:
        report['predicted'] = (first['chan'], first['turbo'], first['other'])
        placed = other_to_tables(bw, slot, first['other'])['allocation']
        report['generated'] = {t: sum(v is None for v in entries.get(t) or [None] * len(full))
                               for t, full in (('chan', first['chan']), ('turbo', first['turbo']),
                                               ('allocation', placed))}
    return report


backend = _load()
