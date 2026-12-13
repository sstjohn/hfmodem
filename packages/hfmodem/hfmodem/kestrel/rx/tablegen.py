# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Generate receiver tables and define measured waveform constants.

`tests/gates/test_tablegen.py` checks every generator.

The pseudorandom tables use the publicly documented Visual Basic `Rnd`
generator (Microsoft KB 231847). Each record's stream ends exactly on the next
record's seed.

Every accessor here reads the table bank in effect (`kestrel.banks.current()`):
the built-in bank takes the generator paths below, and any other bank supplies
its own materialised tables. The generator states themselves (`_gap`,
`_next_seed`, `_base_stream_gap`) exist only under the built-in bank.

The table definitions are:

  * **Computed from the `Rnd` stream** (`draw`/`permutation`/`whitener`): the
    whitener, the four interleaver arrays, and the base tables that are just
    draws -- `alloc_col3` and `map2_col3` continue the record-3 stream into the
    gap before record 4 and land exactly on record 4's seed, and `bw500_alloc_col2` /
    `bw500_map2_col2` do the same in BW500's record-2 gap. One of those streams
    serves two bandwidths: BW2750's base level takes the *same 395 draws* as
    BW2300's and quantises each to 20 bins instead of 16, so `alloc_col3` is one
    function with two combs and there is no second table to know. Below the
    base level every index record's gap holds its allocations and reference
    classes the same way, at stride 2 (`index_draws`): `base_bins_col0/1/2`,
    BW500's record 0, BW2750's records 0-2 and the CQ record. The OFDM
    scramble continues the whitener's seed, and so do the tone family's grid
    rows, each with one constant added (none on rows 0 and 1, which `grid480`
    holds as measured); the OFDM gap cells and tone pilots are the rest of
    their records' gaps, each closing on the next record's seed.
  * **Closed form, no PRNG**: `map1_col3`, `gray_map`, the reference-column
    layout.
  * **Exact floating-point definitions** -- `constellation`, whose float32 values come
    out exact only with a 15-digit pi and trigonometry reduced against a 66-bit
    pi.
  * **Fixed constants** -- `grid480`: 786 phase-lattice integers, written
    out here as literals.
"""
from __future__ import annotations

import math
import operator
from fractions import Fraction
from functools import cache, lru_cache

import numpy as np

from .. import banks


# --------------------------------------------------------------------------- #
# The PRNG, in exact integer arithmetic.
# --------------------------------------------------------------------------- #
# `Rnd` is a 24-bit LCG:
#     s <- (s*0x43FD43FD + 0xC39EC3) mod 2**24        (full period)
#     Rnd  = Single(s / 2**24)                         -- IEEE binary32
#     draw = Int(Rnd * n)                              -- 0 .. n-1
# The subtlety is the last line. `Rnd * n` is a binary32 multiply: `s / 2**24` is
# exact (a power-of-two divide of a 24-bit integer), but the product rounds to 24
# significant bits round-half-to-even before `Int` floors it. Truncating the exact
# product instead -- `(s*n) >> 24` -- disagrees with the tables about once per
# 100000 draws, and each disagreement shifts every later value in the column,
# desynchronising 9 of the interleaver columns. The witness is turbo column 7,
# n=2104, s=5613669: shift-and-truncate gives 703, the binary32 multiply 704.
MULT, INCR, PERIOD = 0x43FD43FD, 0xC39EC3, 1 << 24
MASK = PERIOD - 1


def step(s: int) -> int:
    """One LCG advance."""
    return (s * MULT + INCR) & MASK


@lru_cache(maxsize=4096)
def affine(k: int) -> tuple[int, int]:
    """`(a, c)` with `k` advances taking any `s` to `(a*s + c) mod 2**24`. The
    period is 2**24, so a negative `k` goes back."""
    a, c, ma, mc = 1, 0, MULT, INCR
    k %= PERIOD
    while k:
        if k & 1:
            a, c = ma * a & MASK, (ma * c + mc) & MASK
        ma, mc = ma * ma & MASK, (ma * mc + mc) & MASK
        k >>= 1
    return a, c


def jump(s, k: int):
    """The state `k` advances from `s`, an integer or an array of states."""
    a, c = affine(int(k))
    if isinstance(s, np.ndarray):
        return (s.astype(np.uint64) * np.uint64(a) + np.uint64(c)) & np.uint64(MASK)
    return (int(s) * a + c) & MASK


def draws(states, n: int) -> np.ndarray:
    """`draw` over an array of states, as the binary32 multiply itself."""
    return (np.asarray(states).astype(np.float32) * np.float32(n)
            * np.float32(2.0**-24)).astype(np.int64)


def draw(s: int, n: int) -> int:
    """`Int(Rnd * n)` for state `s`: the binary32 multiply, done in integers.

    `float32(s*n / 2**24) = round24(s*n) / 2**24`, since dividing by a power of
    two only shifts the exponent; so the floored draw is `round24(s*n) >> 24`."""
    p = operator.index(s) * n          # a float state would truncate silently
    width = p.bit_length()
    if width > 24:
        shift = width - 24
        low = p & ((1 << shift) - 1)
        p >>= shift
        half = 1 << (shift - 1)
        if low > half or (low == half and p & 1):      # round half to even
            p += 1
        p <<= shift
    return p >> 24


def permutation(n: int, seed: int) -> tuple[np.ndarray, int]:
    """Rejection-sampled permutation of 0..n-1, and the state left after it.

    Draw `Int(Rnd * n)` repeatedly, keeping the first appearance of each value. A
    record's stage-2 (turbo) permutation continues the stream from exactly the
    state stage 1 ends on, with no gap."""
    out = np.empty(n, dtype="<i4")
    seen = np.zeros(n, dtype=bool)
    s, k = seed, 0
    a, c = _permutation_jumps()
    while k < n:
        states = (a * np.uint64(s & MASK) + c) & np.uint64(MASK)
        values = draws(states, n)
        _, first = np.unique(values, return_index=True)
        take = np.sort(first[~seen[values[first]]])[:n - k]
        out[k:k + len(take)] = values[take]
        seen[values[take]] = True
        k += len(take)
        s = int(states[take[-1] if k == n else -1])
    return out, s


@cache
def _permutation_jumps() -> tuple[np.ndarray, np.ndarray]:
    a = np.empty(8192, dtype=np.uint64)
    c = np.empty(8192, dtype=np.uint64)
    # Affine jumps advance any starting state by j + 1 draws.
    mult, incr = 1, 0
    for j in range(len(a)):
        mult, incr = (mult * MULT) % PERIOD, (incr * MULT + INCR) % PERIOD
        a[j], c[j] = mult, incr
    return a, c


def whitener(nbits: int | None = None, seed: int | None = None) -> np.ndarray:
    """The additive pre-FEC PN whitener, one bit per byte: `bit = s >> 23`.

    One sequence whitens every record at every bandwidth, each over its own
    information bits; the default length is the longest record's. The bank in
    effect supplies the sequence; the built-in bank generates it from 29318."""
    nbits = _INFO_BITS if nbits is None else nbits
    bank = banks.current()
    if seed is None and bank is not banks.BUILTIN:
        return bank.whitener[:nbits].copy()
    s = 29318 if seed is None else seed
    out = np.empty(nbits, dtype=np.uint8)
    for i in range(nbits):
        s = step(s)
        out[i] = s >> 23
    return out


# FFT bins 0..61 cover every OFDM carrier: BW2300 8..56, BW500 27..37, BW2750 3..61.
_S_BINS, _S_COLS = 62, 409


def scramble() -> np.ndarray:
    """The OFDM cell scramble `S[bin, column] = Int(Rnd*129)`, (62, 409).

    Drawn row-major from the whitener's own seed: bin k column c is draw
    `1 + 409*k + c`. One table serves every bandwidth and level; a cell goes on
    air as `value * exp(-j*2*pi*S/128)`, which is why the 2*pi/128 lattice shows
    through at every OFDM level.

    The bank in effect supplies this table; the built-in bank generates it."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.ofdm_phase[:_S_BINS, :_S_COLS]
    return _scramble()


@cache
def _scramble() -> np.ndarray:
    s, out = 29318, np.empty(_S_BINS * _S_COLS, dtype="<i4")
    for i in range(len(out)):
        s = step(s)
        out[i] = draw(s, 129)
    out = out.reshape(_S_BINS, _S_COLS)
    out.flags.writeable = False
    return out


# --------------------------------------------------------------------------- #
# Interleavers.
# --------------------------------------------------------------------------- #
# Each record is (stage-1 seed, stage-1 length, stage-2 length). Stage 2 continues
# stage 1's stream. Column c of an array holds record c's permutation.
BW500 = ((12600710,  300,   96), ( 7910701,  612,  200), (14955604,  606,  297),
         ( 6437280,  748,  368), ( 9007905, 1500,  744), (11166657, 2172, 1080),
         ( 8962378, 3168, 1578), (10365048, 3168, 2104), (13750713, 3168, 2524),
         (14737177, 4752, 3160), ( 6898907, 4752, 3792), ( 5141288, 5720, 4755),
         ( 5015752, 7150, 5708))

BW2300 = ((12600710,   300,    96), ( 7910701,   612,   200), (14955604,   816,   402),
          ( 9947396,  1484,   736), (15597635,  2172,  1080), (12826936,  2832,  1410),
          (11990104,  4164,  2076), ( 4346103,  5520,  2754), ( 3400245,  6860,  3424),
          (15908083, 14406,  7197), ( 8142078, 14406,  9596), ( 3308162, 14406, 11512),
          ( 5060790, 21609, 14398), ( 4014496, 21609, 17276), (15400067, 26068, 21710),
          ( 2656535, 32585, 26056))

# BW2750 is BW2300's chain up to record 9's seed, which at BW2750 opens level 10
# (13 tones) and runs on: level 10's two permutations and its 39 pilot draws,
# then per level 11-17 both permutations and a 59-draw gap (one cell per
# carrier). Every seed from 11548315 on was found in recorded overs and then hit
# exactly by the chain.
BW2750 = BW2300[:9] + (
          (15908083,  8944,  4466), (11548315, 17346,  8667), (12091152, 17346, 11556),
          ( 8109825, 17346, 13864), (15712339, 26019, 17338), (  367472, 26019, 20804),
          ( 2608703, 31388, 26145), (10769080, 39235, 31376))

#: Where a chain's last record's gap lands: no level uses it.
_CHAIN_END = {"bw2300": 8801727, "bw500": 14390024, "bw2750": 4061299}

_SPECS = {"bw2300": BW2300, "bw500": BW500, "bw2750": BW2750}

#: The longest information block any record carries, which the whitener covers.
_INFO_BITS = max(n2 for spec in _SPECS.values() for _, _, n2 in spec)


def _columns(spec: tuple) -> tuple:
    """Per record, the (stage-1, stage-2) permutation pair, stage 2 continuing.

    The bank in effect supplies the pairs; the built-in bank generates them."""
    bank = banks.current()
    if bank is banks.BUILTIN:
        return _generated_columns(spec)
    bw = next(int(name[2:]) for name, rows in _SPECS.items() if rows == spec)
    return tuple(bank.record(bw, r)[:2] for r in range(len(spec)))


@cache
def _generated_columns(spec: tuple) -> tuple:
    out = []
    for seed, n1, n2 in spec:
        p1, s = permutation(n1, seed)
        p2, _ = permutation(n2, s)
        p1.setflags(write=False)
        p2.setflags(write=False)
        out.append((p1, p2))
    return tuple(out)


def interleaver(bandwidth: str, stage: int, record: int) -> np.ndarray:
    """Record ``record``'s stage-1 (channel) or stage-2 (turbo) permutation."""
    if bandwidth not in _SPECS:
        raise ValueError(bandwidth)
    bank = banks.current()
    if bank is not banks.BUILTIN:
        if stage not in (1, 2):
            raise ValueError(stage)
        return bank.record(int(bandwidth[2:]), record)[stage - 1]
    return _columns(_SPECS[bandwidth])[record][stage - 1]


def _generator_state(name: str) -> None:
    if banks.current() is not banks.BUILTIN:
        raise ValueError(f"{name} is a built-in generator state; a table bank supplies "
                         "its tables materialised")


# --------------------------------------------------------------------------- #
# BW2300 base (record-3) bin-placement tables.
# --------------------------------------------------------------------------- #
# Reference columns are deterministic, no PRNG: pilot column k sits at this index.
_REF_POS = np.array([(279 * k + 263) // 17 for k in range(24)])


def _base_stream_gap() -> int:
    """LCG state at the record-3 -> record-4 gap: after record 3's two permutations.

    Continuing the root-seed interleaver stream to here, the base tables that follow
    are the next 419 draws, and they close exactly on record 4's own seed."""
    _generator_state("_base_stream_gap")
    return _base_gap_state()


@cache
def _base_gap_state() -> int:
    _, s = permutation(1484, 9947396)          # BW2300 record-3 stage 1
    _, s = permutation(736, s)                 # record-3 stage 2
    return s


def alloc_col3(span: int = 16, first_bin: int = 9) -> np.ndarray:
    """Per-column bin-allocation offset, `first_bin + Int(Rnd*span)`, 395 draws
    from the gap.

    One stream, two combs. BW2300 quantises each draw to 16 bins from bin 9;
    BW2750 quantises the same 395 draws to 20 bins from bin 6, and that is the
    only field of the base record the wider bandwidth changes. Measured on a
    BW2750 link-setup over: all 395 columns land on `Int(Rnd*20)`,
    the 24 reference columns pin 24/24 with no plaintext at all, and the same
    table reads seven off-air gateway overs CRC-clean.

    (`9 + (state >> 20)` is `9 + draw(s, 16)`: `s*16` carries no bits below the
    rounding point, so round-half-even never fires at span 16.)

    The bank in effect supplies this table; the built-in bank generates it.
    """
    bank = banks.current()
    if bank is not banks.BUILTIN:
        bw = {(16, 9): 2300, (20, 6): 2750}.get((span, first_bin))
        if bw is None:
            raise ValueError("a bank's allocation is the BW2300 or BW2750 comb")
        return bank.tables(bw, 3)["allocation"]
    s = _base_stream_gap()
    out = np.empty(395, dtype="<i4")
    for i in range(395):
        s = step(s)
        out[i] = first_bin + draw(s, span)
    return out


def map2_col3() -> np.ndarray:
    """Reference-cell bin offset at each of the 24 pilot columns: `2 * Int(Rnd*8)`.

    These 24 draws follow the 395 `alloc` draws in the same stream; the state lands
    on 15597635 after them -- record 4's stage-1 seed -- which is what fixes this
    as a continuation rather than a coincidence."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(2300, 3)["map2"]
    s = _base_stream_gap()
    for _ in range(395):
        s = step(s)
    out = np.zeros(395, dtype="<i4")
    for k in range(24):
        s = step(s)
        out[_REF_POS[k]] = 2 * draw(s, 8)
    if s != 15597635:
        raise ValueError("base stream did not close on record-4 seed")
    return out


def map1_col3() -> np.ndarray:
    """Reference gate: a 1 at each of the 24 pilot columns, 0 elsewhere. No PRNG."""
    out = np.zeros(395, dtype="<i4")
    out[_REF_POS] = 1
    return out


# --------------------------------------------------------------------------- #
# BW2300 record-2 (host BITRATE(3)) bin-placement tables.
# --------------------------------------------------------------------------- #
# Same 24 reference columns as record 3, on 228 emission columns instead of 395.
# The closed form is fitted to the 23 positions three recorded overs agree on --
# each one a column where every over lights the same bin however its payload
# differs -- and it is the only (a, b, d) form of `_REF_POS`'s shape that hits all
# of them. The 24th, column 216, is the one the arithmetic then has to supply.
_REF_POS2 = np.array([(104 * k + 93) // 11 for k in range(24)])


def index_draws(s: int, columns: int, first: int, span: int, references: int,
                scale: int = 1) -> tuple[np.ndarray, np.ndarray, int]:
    """``(allocation, classes, state)``: an index record's gap draws from ``s``.

    Each column's allocation is ``first + parity + 2*Int(Rnd*(span/2 + 1))``,
    ``parity`` 1 on even columns, wrapped onto the ``span``-bin comb; then one
    class per reference column, ``scale * Int(Rnd*8)``. The draws end on the next
    record's seed."""
    allocation = np.empty(columns, dtype="<i4")
    for i in range(columns):
        s = step(s)
        allocation[i] = first + (1 - i % 2 + 2 * draw(s, span // 2 + 1)) % span
    classes = np.empty(references, dtype="<i4")
    for k in range(references):
        s = step(s)
        classes[k] = scale * draw(s, 8)
    return allocation, classes, s


@cache
def _index_bins(bw: str, rec: int, columns: int, first: int, span: int,
                references: tuple, scale: int, keyed: bool) -> np.ndarray:
    allocation, classes, s = index_draws(_gap(bw, rec), columns, first, span, len(references), scale)
    _closes(bw, rec, s)
    if keyed:
        refs = list(references)
        allocation[refs] = first + (allocation[refs] - first + 2 * classes) % span
    allocation.flags.writeable = False
    return allocation


def base_bins_col2() -> np.ndarray:
    """Per-column base bin for record 2's 228 columns: :func:`index_draws` off the
    record's gap, a reference column's class (``2 * Int(Rnd*8)``) added in.

    A data column's lit bin is ``((base + 2*gray - 17) % 32) + 17``; a reference
    column's is ``base`` outright, so one table serves both roles."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(2300, 2)["base_bins"]
    return _index_bins("bw2300", 2, 228, 17, 32, tuple(_REF_POS2), 2, True).copy()


def map1_col2() -> np.ndarray:
    """Reference gate for record 2: a 1 at each of its 24 pilot columns."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(2300, 2)["map1"]
    out = np.zeros(228, dtype="<i4")
    out[_REF_POS2] = 1
    return out


# --------------------------------------------------------------------------- #
# BW2300 record-1 and record-0 (host BITRATE(2) / BITRATE(1)) bin-placement tables.
# --------------------------------------------------------------------------- #
# Record 1 emits on record 2's 228 columns and takes record 2's reference layout
# outright, so `map1_col2` gates both and there is no second gate to know. Record
# 0's 24 sit on 124 columns, in the same closed form one denominator down. Both
# read off recorded overs: the columns every over of a different
# payload agrees on, over eleven overs at each record.
_REF_POS0 = np.array([(41 * k + 33) // 8 for k in range(24)])


def base_bins_col1() -> np.ndarray:
    """Per-column base bin for record 1's 228 columns: record 2's law one gray bit
    down, a reference column's class ``Int(Rnd*8)``.

    A data column's lit bin is ``((base + 2*gray - 17) % 32) + 17`` with ``gray``
    under 8 rather than 16, and a reference column's is ``base`` outright."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(2300, 1)["base_bins"]
    return _index_bins("bw2300", 1, 228, 17, 32, tuple(_REF_POS2), 1, True).copy()


def base_bins_col0() -> np.ndarray:
    """Per-column base bin for record 0's 124 columns: record 1's law on the wider
    comb, ``((base + 2*gray - 33) % 64) + 33``, 8 values in 64 bins."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(2300, 0)["base_bins"]
    return _index_bins("bw2300", 0, 124, 33, 64, tuple(_REF_POS0), 1, True).copy()


def bw2750_base_bins(rec: int) -> np.ndarray:
    """BW2750 records 0-2: BW2300's law and reference layout on this bandwidth's
    wider combs, bins 24-103 at record 0 and 12-51 above it. Built-in bank only."""
    columns, first, span, refs = (124, 24, 80, _REF_POS0) if rec == 0 else (228, 12, 40, _REF_POS2)
    return _index_bins("bw2750", rec, columns, first, span, tuple(refs), 2 if rec == 2 else 1, True).copy()


def map1_col0() -> np.ndarray:
    """Reference gate for record 0: a 1 at each of its 24 pilot columns."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(2300, 0)["map1"]
    out = np.zeros(124, dtype="<i4")
    out[_REF_POS0] = 1
    return out


def gray_map(bpc: int) -> np.ndarray:
    """The 2-D reflected-Gray map of a `bpc`-bit group (2, 3 or 4), nested: each
    is the first `2**bpc` entries of the 4-bit map."""
    if bpc not in (2, 3, 4):
        raise ValueError(f"no Gray map for {bpc} bits")
    g = lambda i: i ^ (i >> 1)
    return np.array([g(i >> 2) * 4 + (g(i & 3) ^ (3 * (g(i >> 2) & 1)))
                     for i in range(2 ** bpc)], dtype="<i4")


# --------------------------------------------------------------------------- #
# The constellations the OFDM levels key, by column `pos`: QPSK, 8-PSK, 16-QAM
# and 32-QAM cross, each indexed directly by its bit group.
# --------------------------------------------------------------------------- #
# The Gray-decode permutation, identical to the gray_map rows.
_GRAY = {2: [0, 1, 3, 2], 3: [0, 1, 3, 2, 7, 6, 4, 5],
            4: [0, 1, 3, 2, 7, 6, 4, 5, 15, 14, 12, 13, 8, 9, 11, 10]}
_SQRT2 = np.sqrt(2.0)

# Two pi's: a 15-significant-digit one (7 ulp short of the true double), and the
# 66-bit constant hardware sine and cosine reduce their argument against. Both
# are needed to put the near-quadrant residues of the PSK columns on the exact
# float32 values observed.
_PI = float("3.14159265358979")
_PI66 = Fraction(0xC90FDAA22168C234C, 16 ** 17) * 4


def _cis(a: float) -> complex:
    n = round(a / (math.pi / 2))
    r = float(Fraction(a) - _PI66 * n / 2)
    c, s = math.cos(r), math.sin(r)
    return (complex(c, s), complex(-s, c), complex(-c, -s), complex(s, -c))[n % 4]


def _psk(m: int, c: int) -> complex:
    return _cis(2 * _PI * _GRAY[m.bit_length() - 1][c] / m)


def _square_qam(bits_per_axis: int, corner: float, c: int) -> complex:
    m = 1 << bits_per_axis
    lvl = np.arange(-(m - 1), m, 2) * (corner / ((m - 1) * _SQRT2))
    g = _GRAY[bits_per_axis]
    return lvl[g[c >> bits_per_axis]] + 1j * lvl[g[c & (m - 1)]]


def _cross32(corner: float, c: int) -> complex:
    """32-QAM cross: the {+-1,+-3,+-5}^2 grid minus its four corners.

    `coded = 16*sx + 8*sy + 4*my + mx`; mx=2 reads through the Gray row to |I| = 7u,
    outside the grid, so that column folds onto the |Q| = 5u arm with its two rows
    reversed. All 32 pos-4 labels are observed in recordings. The BW2300 level-16
    frame at sample 3044455 in the 2026-09-26 counter65536 recording contains
    183-232 data cells per label, matches the delivered payload byte-exact and
    re-encodes without bit errors; measured interior cells agree within 0.000430.
    See TABLE-bw2300-const.md for the waveform check. BW500 level-13 overs also
    decode byte-exact through this column indexed by raw bit group."""
    sx, sy, my, mx = (c >> 4) & 1, (c >> 3) & 1, (c >> 2) & 1, c & 3
    ix, iy = _GRAY[2][mx], my
    if ix == 3:
        ix, iy = 1 - my, 2
    u = corner / (5 * _SQRT2)
    return (1 - 2 * sx) * (2 * ix + 1) * u + 1j * (1 - 2 * sy) * (2 * iy + 1) * u


def _point(pos: int, c: int) -> complex:
    if pos < 3:
        return _psk(2 << pos, c)
    if pos == 3:
        return _square_qam(2, 1.1, c)
    return _cross32(1.5, c)


def constellation(pos: int) -> np.ndarray:
    """Column `pos` (1-4): the `2**(pos+1)` points a bit group of that width keys,
    bandwidth-independent."""
    if not 1 <= pos <= 4:
        raise ValueError(f"no constellation column {pos}")
    return np.array([_point(pos, c) for c in range(2 << pos)])


# --------------------------------------------------------------------------- #
# BW500 gear-down ladder: records 2, 1, 0 (host BITRATE(3), (2), (1)) bin tables.
# --------------------------------------------------------------------------- #
# Below BW500's base level the waveform is index modulation, not the level-4
# sub-band DBPSK one gear slower: one lit bin per column, three bits a column,
# 24 reference columns whose bin is fixed by a class. Record 2 lights one of
# eleven bins of a 1024-sample column over 226 columns; record 1 the same comb
# over 228 columns at turbo rate 1/3; record 0 one of 21 bins of a 2048-sample
# column -- the same band at half the spacing -- over 124 columns, its data
# offsets at stride 2. Same shape as BW2300 records 2, 1, 0, on this bandwidth's
# own stream: per record, ``(columns, first bin, span, reference layout)``. The
# reference columns are the closed form ``(a*k + b) // d``, k in 0..23, fitted to
# the columns recorded overs light payload-independently -- the smallest
# denominator that hits all 24 (records 1 and 0 take BW2300's own record-2 and
# record-0 forms outright).
_BW500_INDEX = {2: (226, 27, 11, (75, 67, 8)),
                1: (228, 27, 11, (104, 93, 11)),
                0: (124, 54, 21, (41, 33, 8))}
_BW500_NREF = 24


def _gap(bw: str, rec: int) -> int:
    """LCG state at the gap after a record's two permutations."""
    _generator_state("_gap")
    return _gap_state(bw, rec)


@cache
def _gap_state(bw: str, rec: int) -> int:
    seed, n1, n2 = _SPECS[bw][rec]
    _, s = permutation(n1, seed)
    _, s = permutation(n2, s)
    return s


def _bw500_gap(rec: int) -> int:
    return _gap("bw500", rec)


def _next_seed(bw: str, rec: int) -> int:
    _generator_state("_next_seed")
    spec = _SPECS[bw]
    return spec[rec + 1][0] if rec + 1 < len(spec) else _CHAIN_END[bw]


def _closes(bw: str, rec: int, s: int) -> None:
    if s != _next_seed(bw, rec):
        raise ValueError(f"{bw} record-{rec} gap did not close on record {rec + 1}'s seed")


def bw500_ref_cols(rec: int) -> np.ndarray:
    """The 24 reference columns of a BW500 record-``rec`` frame. No PRNG.

    Record 2's columns 73 and 74 both satisfy every constraint two overs can
    raise (their ``map2`` class is 0, so a pilot there reads its own ``alloc``, and
    the data symbol the other column carries reads the same in both overs); 74 is
    the one the simpler form gives, and either choice decodes both overs to the
    same bytes."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(500, rec)["references"]
    a, b, d = _BW500_INDEX[rec][3]
    return np.array([(a * k + b) // d for k in range(_BW500_NREF)])


def bw500_alloc(rec: int) -> np.ndarray:
    """Per-column base bin of a BW500 record, drawn from its own interleaver gap:
    ``first + Int(Rnd*span)`` for as many columns as the record has, and at record
    0, whose comb is twice as fine, :func:`index_draws`.

    The gap of each holds precisely ``columns + 24`` draws (250, 252 and 148 steps
    to the next record's seed). Reference columns keep their allocation here; the
    class is :func:`bw500_map2`."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(500, rec)["allocation"]
    ncol, first, span, _ = _BW500_INDEX[rec]
    if rec == 0:
        return _index_bins("bw500", 0, ncol, first, span, tuple(bw500_ref_cols(0)), 1, False).copy()
    s = _bw500_gap(rec)
    out = np.empty(ncol, dtype="<i4")
    for i in range(ncol):
        s = step(s)
        out[i] = first + draw(s, span)
    return out


def bw500_map2(rec: int) -> np.ndarray:
    """Reference-cell class at each of a BW500 record's 24 pilot columns:
    ``Int(Rnd*8)``, the 24 draws that follow the record's ``columns`` allocation
    draws in the same stream.

    The state lands on the next record's stage-1 seed after them -- 6437280,
    14955604, 7910701 for records 2, 1, 0 -- which is what fixes each pair as a
    continuation rather than a lucky reseed, and the column count as 226 / 228 /
    124 rather than any other split of the gap."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(500, rec)["reference_classes"]
    ncol = _BW500_INDEX[rec][0]
    s = _bw500_gap(rec)
    for _ in range(ncol):
        s = step(s)
    out = np.empty(_BW500_NREF, dtype="<i4")
    for k in range(_BW500_NREF):
        s = step(s)
        out[k] = draw(s, 8)
    if s != BW500[rec + 1][0]:
        raise ValueError(f"BW500 record-{rec} stream did not close on record {rec + 1}'s seed")
    return out


# --------------------------------------------------------------------------- #
# Gap draws: what a record's Rnd gap holds after its two permutations.
# --------------------------------------------------------------------------- #
# OFDM records, per bandwidth: (records, first bin, carriers, cells per carrier,
# QAM records). A QAM carrier's gap cell is the +1 right after pilot row
# `Int(Rnd*19)`; a PSK carrier's is a +1 repeat at symbol `7 + Int(Rnd*142)`.
_OFDM = {"bw2300": (range(9, 16), 8, 49, 1, (14, 15)),
         "bw500": (range(6, 13), 27, 11, 4, (11, 12)),
         "bw2750": (range(10, 17), 3, 59, 1, (15, 16))}


def gap_cells(bw: str, rec: int) -> np.ndarray:
    """An OFDM record's gap cells, (carriers, cells per carrier), in draw order.

    Bin-major from the record's gap; a draw repeating one of its carrier's earlier
    values is drawn again (BW500's four per carrier; BW2300 and BW2750 have one,
    so never). The draws close exactly on the next record's seed -- 49 at BW2300,
    59 at BW2750, 44-49 at BW500 -- which is what fixes the gap as these cells and
    nothing else. The bank in effect supplies these; the built-in bank draws them."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(int(bw[2:]), rec)["gap_cells"]
    return _gap_cells(bw, rec)


@cache
def _gap_cells(bw: str, rec: int) -> np.ndarray:
    recs, _, ncar, per, qam = _OFDM[bw]
    if rec not in recs:
        raise ValueError(f"{bw} record {rec} is not OFDM")
    base, span = (0, 19) if rec in qam else (7, 142)
    s = _gap(bw, rec)
    out = np.empty((ncar, per), dtype="<i4")
    for c in range(ncar):
        k = 0
        while k < per:
            s = step(s)
            v = base + draw(s, span)
            if v not in out[c, :k]:
                out[c, k] = v
                k += 1
    _closes(bw, rec, s)
    out.flags.writeable = False
    return out


# Tone records: (bands, pilots per band, columns per band after the reference).
# BW2750 levels 5-9 are BW2300 records 4-8 outright; its level 10 is record 9.
_TONE = {("bw500", 3): (2, 18, 392), ("bw500", 4): (2, 18, 393), ("bw500", 5): (3, 12, 374),
         ("bw2750", 9): (13, 3, 347)} | {
    (bw, rec): row
    for rec, row in {4: (3, 12, 374), 5: (4, 9, 363), 6: (6, 6, 353),
                     7: (8, 5, 350), 8: (10, 4, 347)}.items()
    for bw in ("bw2300", "bw2750")}


def tone_pilots(bw: str, rec: int) -> tuple[tuple[int, ...], ...]:
    """A tone record's pilot columns per band, sorted, counted from the reference.

    Band after band, `5 + Int(Rnd*(ncols-6))` until the band has its count of
    distinct values, from the record's gap; the draws close on the next record's
    seed. A pilot column repeats the previous cell. BW500 records 3-5 (levels
    4-6), BW2300 records 4-8 (levels 5-9) and BW2750 records 4-9 (levels 5-10)
    are the one law. The bank in effect supplies these; the built-in bank draws them."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return bank.tables(int(bw[2:]), rec)["tone_pilots"]
    return _tone_pilots(bw, rec)


@cache
def _tone_pilots(bw: str, rec: int) -> tuple[tuple[int, ...], ...]:
    nb, npil, ncols = _TONE[bw, rec]
    s, out = _gap(bw, rec), []
    for _ in range(nb):
        got: list[int] = []
        while len(got) < npil:
            s = step(s)
            v = 5 + draw(s, ncols - 6)
            if v not in got:
                got.append(v)
        out.append(tuple(sorted(got)))
    _closes(bw, rec, s)
    return tuple(out)


# --------------------------------------------------------------------------- #
# grid480: the per-cell differential-phase reference.
# --------------------------------------------------------------------------- #
#: The reach of the BW500 base level's index law: sub-band 1's block ends at 941.
_GRID480_LEN = 942


#: The 786 specified cells as `(index, k)`: the phase reference at grid480 index
#: `index` is the `k`-th point of the 128-point lattice. Sorted by index; the gaps
#: are the cells a SHORT burst never emits.
_GRID480_CELLS = (
    (  0,  78), (  1,  83), (  2,  81), (  3,  38), (  4,  79), (  5,  22),
    (  6,  91), (  7,  52), (  8,  72), (  9, 100), ( 10, 103), ( 11,  82),
    ( 12,  71), ( 13, 125), ( 14, 123), ( 15,  26), ( 16,   6), ( 17,  24),
    ( 18,  57), ( 19,  72), ( 20,  90), ( 21,  36), ( 22,  33), ( 23,  13),
    ( 24,  54), ( 25,  41), ( 26,  98), ( 27,   1), ( 28,  94), ( 29,  74),
    ( 30,  88), ( 31,  52), ( 32,  40), ( 33, 104), ( 34,  40), ( 35,  96),
    ( 36, 108), ( 37, 101), ( 38, 121), ( 39,  60), ( 40,  12), ( 41,   1),
    ( 42,  73), ( 43, 112), ( 44,  30), ( 45, 102), ( 46, 113), ( 47,  33),
    ( 48,  54), ( 49,  60), ( 50,  51), ( 51,  41), ( 52,  80), ( 53, 121),
    ( 54, 127), ( 55, 102), ( 56,  91), ( 57,  55), ( 58,  69), ( 59,  43),
    ( 60,  97), ( 61,  65), ( 62, 116), ( 63,  87), ( 64,  82), ( 65,  44),
    ( 66,  17), ( 67,   0), ( 68, 113), ( 69,  31), ( 70, 115), ( 71,  77),
    ( 72,  86), ( 73,  49), ( 74,  27), ( 75,  95), ( 76,  33), ( 77, 108),
    ( 78,  49), ( 79, 106), ( 80,  64), ( 81, 114), ( 82,  25), ( 83, 100),
    ( 84,  87), ( 85,  58), ( 86,  52), ( 87,  88), ( 88,  79), ( 89, 120),
    ( 90,  50), ( 91,  88), ( 92, 122), ( 93,  23), ( 94,  20), ( 95,  14),
    ( 96,  97), ( 97, 100), ( 98,  65), ( 99, 111), (100,  47), (101,  73),
    (102,  63), (103,  11), (104,  56), (105,  51), (106,  17), (107,   3),
    (108,  36), (109,  18), (110,  47), (111,  24), (112,  56), (113, 125),
    (114,  31), (115,  94), (116,  67), (117, 110), (118,  51), (119,  10),
    (120,  37), (121,  46), (122,  93), (123, 109), (124, 124), (125,  80),
    (126,  45), (127, 126), (128, 104), (129,  83), (130, 108), (131,  12),
    (132, 126), (133, 103), (134,  80), (135,  25), (136,  72), (137,  79),
    (138,  94), (139,  65), (140, 123), (141,  94), (142,  95), (143,  81),
    (144,  50), (145,  32), (146, 123), (147, 122), (148, 104), (149,  22),
    (150, 115), (151,  30), (152, 116), (153,  30), (154, 122), (155,  77),
    (156,  59), (157, 111), (158,  50), (159,  72), (160, 123), (161,  60),
    (162,  68), (163,  63), (164,  46), (165, 125), (166,  25), (167,  29),
    (168,  25), (169,  70), (170,  55), (171, 125), (172, 121), (173,  82),
    (174,  53), (175,  55), (176,  67), (177,  32), (178,  95), (179,  27),
    (180,  25), (181,  57), (182, 100), (183,  58), (184,  77), (185,  13),
    (186,  60), (187,  93), (188,  13), (189, 121), (190,  23), (191,  19),
    (192,  46), (193, 102), (194,   0), (195, 107), (196,  21), (197,  13),
    (198,  16), (199,  58), (200,  64), (201,  93), (202,  79), (203,  25),
    (204, 115), (205, 115), (206,  37), (207, 112), (208, 127), (209,  67),
    (210, 127), (211,  40), (212,  43), (213,  90), (214, 126), (215,   0),
    (216,  70), (217,  62), (218,  87), (219,   0), (220,  69), (221, 113),
    (222,  80), (223,   2), (224,  22), (225,  17), (226,  82), (227, 114),
    (228,   7), (229,  30), (230,  40), (231,  19), (232,  80), (233,  89),
    (234,  91), (235, 124), (236,  61), (237,  68), (238,  36), (239,  30),
    (240, 120), (241,  74), (242,  15), (243,   3), (244, 115), (245, 124),
    (246,  49), (247,  22), (248, 114), (249, 118), (250,   0), (251,  25),
    (252,  54), (253,  92), (254,  81), (255,  57), (256,  70), (257,   4),
    (258, 111), (259,  57), (260,  88), (261,  51), (262,  86), (263,  78),
    (264,  94), (265, 125), (266,  13), (267,   6), (268,  43), (269,  74),
    (270,  36), (271, 103), (272,  67), (273, 123), (274,  69), (275,  16),
    (276,  66), (277,  36), (278, 116), (279,  30), (280, 102), (281, 119),
    (282, 107), (283,  15), (284,  53), (285,  62), (286,  13), (287,  92),
    (288,  82), (289,   3), (290,   9), (291,  37), (292,  92), (293,  79),
    (294,  11), (295,  13), (296, 124), (297,  12), (298,  28), (299,  32),
    (300,  16), (301,   8), (302,  26), (303, 109), (304, 118), (305,  23),
    (306,  83), (307,  52), (308, 111), (309,  85), (310,  58), (311,  62),
    (312,  52), (313,   5), (314,  75), (315,  69), (316,  22), (317,  26),
    (318, 123), (319,  14), (320,  79), (321,  81), (322,  87), (323,  26),
    (324, 103), (325, 119), (326,  62), (327, 118), (328,  64), (329,  76),
    (330,  59), (331,  42), (332,  66), (333,   3), (334, 124), (335,  85),
    (336,  33), (337, 103), (338, 109), (339,  83), (340,  77), (341,  20),
    (342, 120), (343,  24), (344, 114), (345, 104), (346,  84), (347,  29),
    (348,  45), (349, 118), (350,  11), (351, 117), (352,  80), (353,  49),
    (354,  10), (355, 124), (356,  76), (357,  46), (358,  99), (359,  42),
    (360,  61), (361,   0), (362,  29), (363,   9), (364,  18), (365,  64),
    (366,  57), (367,  67), (368,  92), (369,  42), (370,  72), (371,  80),
    (372,  46), (373, 101), (374,  31), (375,  81), (376,  51), (377,  95),
    (378,  59), (379, 125), (380,  78), (381,  83), (382,  52), (383,  51),
    (384, 105), (385, 106), (386,  90), (387,  44), (388,  96), (389, 122),
    (390, 108), (391,  80), (392,   7), (471,  72), (472,  76), (473,  55),
    (474, 106), (475, 110), (476,  46), (477,  60), (478, 119), (479,  18),
    (480, 119), (481,  92), (482,  78), (483,  11), (484,  51), (485,  85),
    (486, 124), (487,  90), (488, 101), (489,   9), (490,  32), (491,  64),
    (492,  76), (493,  33), (494,  15), (495, 117), (496,  81), (497,  75),
    (498,   0), (499, 112), (500,  15), (501,  33), (502, 114), (503,  99),
    (504, 124), (505,  38), (506,  30), (507,  71), (508,  52), (509, 111),
    (510,  22), (511,  16), (512, 101), (513,  90), (514, 125), (515, 127),
    (516,  84), (517, 126), (518,  96), (519,  17), (520,  12), (521,  31),
    (522,  49), (523,  23), (524,  41), (525,  93), (526, 100), (527, 100),
    (528,  58), (529, 105), (530,  33), (531,  29), (532,  82), (533, 116),
    (534,  42), (535,  49), (536,  50), (537,  36), (538,  71), (539, 102),
    (540,  14), (541,  68), (542, 109), (543,  11), (544, 125), (545, 121),
    (546, 109), (547,  80), (548, 126), (549,  42), (550,  88), (551,  47),
    (552,  37), (553,   6), (554, 112), (555,   5), (556, 101), (557,  29),
    (558,  72), (559,  66), (560, 120), (561,  40), (562, 126), (563,  58),
    (564, 105), (565, 108), (566,  15), (567,  22), (568,  65), (569,  53),
    (570,  89), (571, 108), (572,  80), (573,   0), (574,  45), (575, 102),
    (576,  19), (577,  58), (578,  18), (579,  33), (580,  69), (581,  31),
    (582,  23), (583,  21), (584,   1), (585,  65), (586,  80), (587,  45),
    (588,  18), (589,  38), (590, 114), (591, 115), (592,  93), (593,  13),
    (594,   9), (595, 106), (596, 102), (597,  78), (598,  86), (599, 120),
    (600, 127), (601,  92), (602,  70), (603, 126), (604,  14), (605, 104),
    (606,  12), (607,   5), (608, 126), (609,  35), (610,  97), (611,  23),
    (612,  62), (613,  32), (614,  82), (615,  41), (616, 117), (617,  85),
    (618,  71), (619,  50), (620,  71), (621,  61), (622,  20), (623,  90),
    (624,  64), (625,  28), (626,  55), (627,  80), (628,  95), (629,  95),
    (630,  50), (631,  56), (632,  62), (633,  29), (634,   2), (635,  63),
    (636,  94), (637,  63), (638,  62), (639,  78), (640,  14), (641,  56),
    (642,  76), (643,  87), (644, 124), (645, 114), (646,  61), (647,  79),
    (648,  85), (649,  70), (650,  72), (651,  57), (652,  21), (653,  37),
    (654,  99), (655,  92), (656, 116), (657,  89), (658, 125), (659,  17),
    (660, 103), (661,  98), (662,  88), (663,  60), (664,  83), (665, 126),
    (666,   3), (667,  85), (668,  81), (669,  73), (670, 119), (671,  33),
    (672,  26), (673, 125), (674,  72), (675,   3), (676,  19), (677,  87),
    (678,  10), (679, 106), (680, 116), (681,  22), (682,  70), (683, 103),
    (684,  18), (685,  34), (686,  17), (687,  92), (688,  76), (689,  70),
    (690,  77), (691,  82), (692,  18), (693,  26), (694, 124), (695, 103),
    (696,  17), (697,   0), (698,  61), (699,  99), (700, 124), (701,  74),
    (702, 106), (703, 103), (704, 117), (705, 118), (706,  74), (707,  65),
    (708,  23), (709,  20), (710, 113), (711,  95), (712,  39), (713,  77),
    (714,  55), (715,  94), (716,  81), (717, 121), (718,  85), (719,  62),
    (720,  29), (721, 106), (722,  28), (723,  53), (724, 118), (725,  78),
    (726,  80), (727,  29), (728,  78), (729,  42), (730,  34), (731,  12),
    (732, 116), (733,   6), (734,  75), (735,   0), (736, 114), (737,  37),
    (738,  68), (739,  51), (740,  29), (741, 111), (742,  33), (743,  16),
    (744,  66), (745, 107), (746,  13), (747,  67), (748, 103), (749, 108),
    (750,  98), (751, 103), (752,  59), (753,  71), (754,  95), (755,  95),
    (756,  35), (757,  63), (758,  10), (759,  67), (760,  93), (761, 127),
    (762,  39), (763, 118), (764,  76), (765,  66), (766,  79), (767,  81),
    (768, 102), (769,  16), (770,  43), (771, 126), (772,  57), (773,  40),
    (774,  82), (775, 100), (776,  24), (777, 119), (778,  62), (779,  57),
    (780, 102), (781,  64), (782, 106), (783,  58), (784, 123), (785,  99),
    (786,   8), (787, 116), (788,  48), (789,  50), (790,  95), (791,  61),
    (792,  16), (793,   1), (794,  65), (795,  67), (796,  23), (797,  64),
    (798,  41), (799,  63), (800,  36), (801,  60), (802, 116), (803,  70),
    (804, 126), (805,   6), (806,  54), (807,  60), (808, 127), (809, 114),
    (810,  61), (811, 103), (812, 100), (813,  58), (814,  35), (815,  27),
    (816,  46), (817,  63), (818,  12), (819,  24), (820,  49), (821, 108),
    (822,   0), (823, 110), (824,  62), (825,  55), (826,  98), (827,  24),
    (828, 109), (829,  70), (830,  14), (831,  45), (832,   1), (833,  43),
    (834,  17), (835,  46), (836, 127), (837,  76), (838,   2), (839, 127),
    (840,  73), (841,  99), (842, 127), (843, 109), (844, 116), (845,  28),
    (846,  65), (847, 112), (848,  42), (849,  97), (850,  96), (851, 111),
    (852,  57), (853,  47), (854,  35), (855,  58), (856,  58), (857,  36),
    (858,   0), (859,  25), (860,  93), (861,  23), (862,  50), (863,   0),
)


def _grid480_k() -> np.ndarray:
    """``(index, k)`` of every known grid480 cell. The bank in effect supplies
    them from its PSK phase rows 0 and 1; the built-in bank's are measured."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        return _bank_grid480_k(bank)
    return _measured_grid480_k()


@cache
def _measured_grid480_k() -> np.ndarray:
    return np.array(_GRID480_CELLS, dtype=np.int64)


def _bank_grid480_k(bank) -> np.ndarray:
    indices = np.flatnonzero((bank.psk_known[:2] & bank.grid480_keyed).ravel())
    return np.column_stack((indices, bank.psk_phase[:2].ravel()[indices])).astype(np.int64)


def grid480() -> np.ndarray:
    """The de-rotation reference, `exp(j*2*pi*k/128)` at each recovered cell.

    A BW500 SHORT burst emits only its data body, so recorded overs yield 786 of
    the cells the receiver fetches -- every value on the 128-point lattice, which is why the table is 786 small integer pairs,
    written out above. The rest are never emitted by a SHORT burst and are left
    zero, which costs nothing: the receiver fetches 470 columns per sub-band,
    headroom for the blind c0 scan, and the 786 are exactly the 393 consecutive
    columns one alignment consults."""
    out = np.zeros(_GRID480_LEN, dtype=np.complex128)
    idx, k = _grid480_k().T
    out[idx] = np.exp(2j * np.pi * k / 128)
    return out


# --------------------------------------------------------------------------- #
# The tone family's de-rotation rows.
# --------------------------------------------------------------------------- #
# Band b of a tone level is de-rotated by row b at its column from the reference
# symbol, at every bandwidth. Every row is drawn from the whitener's seed, 411
# draws to a row, as `Int(Rnd*129)`; row b column c is draw `1 + 411*b + c`, plus
# one constant per row, modulo 128. Rows 0 and 1 add nothing: they are grid480's
# two sub-band blocks, each one column longer where BW500 level 5 (402 symbols)
# reads past it. A row is as long as the longest level that keys it.
_GRID480_TAIL = {0: 109, 1: 82}
_GRID_COLS = 411

#: Rows 2-12: (constant, columns).
_GRID_LAW = {2: (119, 375), 3: (82, 364), 4: (92, 354), 5: (29, 354), 6: (9, 351),
             7: (37, 351), 8: (63, 348), 9: (118, 348), 10: (72, 348), 11: (26, 348),
             12: (69, 348)}


@cache
def _grid_draws() -> np.ndarray:
    s, out = 29318, np.empty((max(_GRID_LAW) + 1) * _GRID_COLS, dtype=np.int64)
    for i in range(len(out)):
        s = step(s)
        out[i] = draw(s, 129)
    out = out.reshape(-1, _GRID_COLS)
    out.flags.writeable = False
    return out


def _drawn_row(b: int) -> np.ndarray:
    add, cols = _GRID_LAW[b]
    return (_grid_draws()[b, :cols] + add) % 128


def grid_row(b: int) -> np.ndarray:
    """Row b of the tone family's de-rotation grid, as lattice integers by column.
    The bank in effect supplies the rows; the built-in bank measures rows 0 and 1
    and draws the rest."""
    bank = banks.current()
    if bank is not banks.BUILTIN:
        # A row runs to its last known cell, as a measured row runs as far as it was measured.
        known = np.flatnonzero(bank.psk_known[b])
        return bank.psk_phase[b, :known[-1] + 1 if len(known) else 0]
    if b < 2:
        k = _grid480_k()[:, 1]
        n = len(k) // 2
        return np.append(k[b * n:(b + 1) * n], _GRID480_TAIL[b])
    return _drawn_row(b)
