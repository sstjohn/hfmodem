# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA record table estimation from frame constraints and observed symbols.

A rate-1/3 record carries every whitened frame bit in the clear, followed by
two (13,15) RSC parity streams, all shuffled by the channel permutation. For
bit t of a frame, the systematic slot and the first-parity slot differ by
r0^r1 of the RSC1 state, and the frame's other bits fix that state. Across
many frames, walking the trellis (back from the tail first, then forward)
finds both slots and reads bit t of every frame together. The frame CRC then
confirms each frame. Once the bits are known, the second parity stream
locates the turbo permutation one position at a time, and every coded
position is placed by its pattern across frames.

The known content is the code itself, the whitener, the frame CRC, the fixed
fields of a beacon, and the beacon texts and CQ calls this station's own VARA
host reported hearing before a stated time. A position whose bits agree in every frame heard
cannot be told apart from its equals. It is reported as a class, never
guessed. Bits equal in every codeword (bit 0 and its first parity, for one)
are filled either way and listed as equivalent.

The walk needs frames that differ: about as many distinct frames as the
record has varying bits. Short of that, slot pairs from stretches the frames
share imitate the true ones and the record stays UNRESOLVED.

The FSK `other` is measured from the symbols themselves: reference columns
light the same bin in every frame, and a data column's eight Gray offsets
leave its allocation as the start of the occupied window. Frames whose
symbols leave those windows are read as noisy and left out.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.coding.turbo import _SGN_U, NS, PAR, _groups, _term_u
from hfmodem.kestrel.rx.tablegen import gray_map, whitener

from .bank import CQ_SLOT, layouts, tables_to_other

KAPPA = PAR[:, 0].astype(bool)          # parity = input ^ r0 ^ r1 = input ^ KAPPA[state]
INV_GRAY = np.argsort(gray_map(3))
BITS3 = (INV_GRAY[:, None] >> np.array([2, 1, 0])) & 1     # Gray offset q -> three coded bits
GRAY = gray_map(3)


@dataclass(frozen=True)
class Layout:
    """Coded position of each information bit's systematic, first-parity and
    second-parity bit (-1 where punctured), and where the 12-bit tail starts."""
    sys: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    tail: int

    @classmethod
    def of(cls, n, coded):
        """Rate 1/3 when ``coded`` is 3n+12; otherwise the turbo code's group puncture."""
        if coded == 3 * n + 12:
            t = 3 * np.arange(n)
            return cls(t, t + 1, t + 2, 3 * n)
        k, spos, ppos, tail = _groups(n, coded)
        lead = np.arange(0, n, k)
        p1, p2 = np.full(n, -1), np.full(n, -1)
        p1[lead[0::2]], p2[lead[1::2]] = ppos[0::2], ppos[1::2]
        return cls(np.asarray(spos), p1, p2, tail)

    @property
    def stride(self):
        """Information bits per first-parity check: 1 unpunctured, 2 at rate 1/2."""
        gaps = np.diff(np.flatnonzero(self.p1 >= 0))
        return int(gaps.max()) if len(gaps) else 1


@dataclass(frozen=True)
class Geometry:
    """A one-hot index record's structure, read from its bank layout: no table content."""
    bw: int
    record: int

    @property
    def _layout(self):
        return layouts()[self.bw][self.record]

    n = property(lambda self: self._layout.k, doc='turbo input bits (the whitened frame)')
    coded = property(lambda self: self._layout.n)
    ncols = property(lambda self: self._layout.symbols - 1, doc='frame columns, 24 of them references')
    first = property(lambda self: self._layout.first)
    span = property(lambda self: self._layout.span)
    stride = property(lambda self: self._layout.step)
    references = property(lambda self: self._layout.references)

    @property
    def rate(self):
        """Coded bits per information bit ahead of the tail."""
        return 3 if self.coded == 3 * self.n + 12 else 2

    @property
    def layout(self):
        return Layout.of(self.n, self.coded)

    def hop_base(self, column, allocation):
        """The unwrapped base the placement rule stores for a wrapped allocation."""
        for base in (allocation, allocation + self.span):
            q = base - self.first - ((column + 1) % 2 if self.stride > 1 else 0)
            m = self.span // self.stride + 1 if self.stride > 1 else self.span
            if q >= 0 and q % self.stride == 0 and q // self.stride < m:
                return base
        return None


GEOMETRIES = {(500, r): Geometry(500, r) for r in (0, 1, 2, CQ_SLOT)}


def _bits(value, width):
    return [(value >> (width - 1 - i)) & 1 for i in range(width)]


def _beacon_template():
    """Frame bits every VARA chat advanced beacon fixes: type 0x21, '2', the
    version digit's top six bits, the status letter's top three, the locator
    letters' and digits' top bits, four trailing spaces and their pad, the
    trailer 0x14, the zero byte and the marker's low six bits."""
    known = {}

    def put(start, value, width, keep=None):
        for i, b in enumerate(_bits(value, width)[:keep]):
            known[start + i] = b

    put(0, 0x21, 8)
    char = lambda c: 8 + 7 * c
    put(char(0), ord('2'), 7)
    put(char(1), 0x30, 7, keep=6)
    put(char(2), 0x40, 7, keep=3)
    for c in (3, 4):
        put(char(c), 0x40, 7, keep=2)
    for c in (5, 6):
        put(char(c), 0x30, 7, keep=3)
    for c in range(16, 20):
        put(char(c), ord(' '), 7)
    put(148, 0xF, 4)
    put(152, 0x14, 8)
    put(168, 0, 8)
    put(178, 0, 6)
    return known


#: Bits of likelihood by which a soft step's best reading must beat every other
#: reading before the walk takes it alone; closer readings all go on, and the
#: CRC or more frames decide. Calibrated on synthetic frames (see the tests).
SOFT_MARGIN = 32.0
#: Bits by which a frame's two slots may contradict every reading of a soft
#: step before the frame is read as off its trellis path and leaves.
SOFT_CONFLICT = 2.0
#: Frames in which two soft readings must differ to count as different
#: readings; closer ones are one reading with a weak frame or two.
SOFT_APART = 3


#: Frame bits a record's frames share by protocol.
TEMPLATES = {(500, 1): _beacon_template()}


# --------------------------------------------------------------------------- #
# Content the station's own host logs say it heard

BEACON_TEXT = re.compile(r'2[01][@-O][A-R]{2}[0-9]{2}[A-Xa-x]{2}[A-Z0-9]{3,7}')
CQ_CALL = re.compile(r'CQFRAME ([A-Z0-9]{2,7}(?:-[0-9]{1,2})?) (500|2300|2750)\b')


def heard_content(host_logs, *, before):
    """Beacon texts and CQ calls a VARA host reported hearing before `before`
    (ISO UTC), as passive monitoring decoded it."""
    if host_logs and not before:
        raise ValueError('host logs need a heard-before time')
    texts, calls = set(), set()
    for path in host_logs:
        for line in Path(path).read_text(errors='replace').splitlines():
            if '"kind": "kiss"' not in line and 'CQFRAME' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('utc', '9') >= before:
                continue
            raw = row.get('raw', '')
            if row.get('kind') == 'kiss' and len(raw) == 20 and BEACON_TEXT.fullmatch(raw.rstrip()):
                texts.add(raw.rstrip())
            for call, bw in CQ_CALL.findall(raw):
                calls.add((call, int(bw)))
    return sorted(texts), sorted(calls)


def beacon_content(texts):
    """Frame bits of advanced beacons with these texts. The caller byte, the
    marker's two high bits and the CRC are unknown."""
    from hfmodem.kestrel.rx.beacon import pack7
    bits = np.zeros((len(texts), 200), bool)
    for d, text in enumerate(texts):
        body = pack7(text) + bytes([0x14, 0, 0, 0, 0, 0])
        bits[d] = np.unpackbits(np.frombuffer(body[:25], np.uint8)).astype(bool)
    known = np.zeros(200, bool)
    known[:160] = known[168:176] = known[178:184] = True
    return dict(bits=bits, known=np.broadcast_to(known, bits.shape), texts=list(texts), prefix=160)


def cq_content(calls):
    """Frame bits of CQs from these calls: the whole frame is known."""
    from hfmodem.kestrel.rx.cq import build_frame
    bits = np.array([np.unpackbits(np.frombuffer(build_frame(c, bw), np.uint8)) for c, bw in calls],
                    bool).reshape(len(calls), 64)
    return dict(bits=bits, known=np.ones_like(bits))


def _cq_field(t):
    if t < 42:
        return f'call character {t // 6 + 1}'
    return 'bandwidth' if t < 44 else 'ssid' if t < 48 else 'crc'


def cq_separation(a, b, pn):
    """What tells two cq readings ``(chan, turbo, other)`` apart.

    Both key a frame alike unless it falls outside one linear subspace, so the
    report is a basis of the forms that separate them: each a set of frame bits
    and the XOR of those bits on a frame that keys differently, with the CQ
    fields the bits lie in. Data columns whose allocations differ separate
    every frame and are listed apart."""
    from hfmodem.kestrel.coding.turbo import encode_r13
    from .bank import other_to_tables
    pn = np.asarray(pn[:64], bool)
    unit = np.eye(64, dtype=int)
    G = [np.array([encode_r13(e, np.asarray(turbo))[np.asarray(chan)] for e in unit], bool).T
         for chan, turbo, _ in (a, b)]
    basis = {}
    for row in G[0] ^ G[1]:
        vec = _reduce(basis, _vector(row))
        if vec:
            basis = _insert(basis, vec)
    forms = []
    for pivot in sorted(basis):
        bits = [t for t in range(64) if basis[pivot] >> (63 - t) & 1]
        forms.append(dict(bits=bits, xor=int(1 ^ np.bitwise_xor.reduce(pn[bits])),
                          fields=sorted({_cq_field(t) for t in bits})))
    alloc = [other_to_tables(500, 14, other)['allocation'] for _, _, other in (a, b)]
    columns = np.flatnonzero(alloc[0] != alloc[1]).tolist()
    characters = sorted({f for form in forms for f in form['fields'] if f.startswith('call')})
    return dict(forms=forms, columns=columns, characters=characters)


def _pack(bits):
    """(F, ...) booleans -> (..., W) uint64 words, frame f at bit f."""
    bits = np.asarray(bits, bool)
    pad = np.zeros(((-len(bits)) % 64,) + bits.shape[1:], bool)
    packed = np.packbits(np.concatenate([bits, pad]), axis=0, bitorder='little')
    return np.ascontiguousarray(np.moveaxis(packed, 0, -1)).view(np.uint64)


def _unpack(words, frames):
    return np.unpackbits(np.ascontiguousarray(words).view(np.uint8), axis=-1,
                         bitorder='little')[..., :frames].astype(bool)


def _pc(words):
    return np.bitwise_count(words).sum(-1, dtype=np.int64)


def _hash_table(nbytes):
    """A GF(2)-linear 64-bit hash of `nbytes`-byte patterns: h(x ^ y) = h(x) ^ h(y)."""
    rows = np.random.default_rng(nbytes).integers(0, 2**63, (nbytes, 8), dtype=np.uint64)
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    table = np.zeros((nbytes, 256), np.uint64)
    for b in range(8):
        table ^= np.where(bits[:, b].astype(bool), rows[:, b, None], np.uint64(0))
    return table


def _hash(words):
    """(..., W) uint64 patterns -> (...) uint64 linear hashes."""
    b = np.ascontiguousarray(words).view(np.uint8)
    if b.shape[-1] not in _HASHES:
        _HASHES[b.shape[-1]] = _hash_table(b.shape[-1])
    table = _HASHES[b.shape[-1]]
    return np.bitwise_xor.reduce(table[np.arange(b.shape[-1]), b], axis=-1)


_HASHES = {}
#: r0^r1^r2 of a state: the first parity after input u from state s is u ^ CARRY[s] ^ the next input.
CARRY = np.array([(s ^ s >> 1 ^ s >> 2) & 1 for s in range(8)], bool)


def crc_ok(frame_bits):
    """CRC-16/GENIBUS over the frame ahead of its last two bytes, one row per
    frame; bits past the last whole byte are padding and must be zero."""
    bits = np.asarray(frame_bits, np.uint8)
    whole = bits.shape[-1] // 8 * 8
    frames = np.packbits(bits[..., :whole], axis=-1)
    return np.array([crc16_genibus(bytes(f[:-2])) == int.from_bytes(bytes(f[-2:]), 'big') and not pad.any()
                     for f, pad in zip(frames, bits[..., whole:])])


# --------------------------------------------------------------------------- #
# FSK front end

@dataclass
class Slots:
    values: np.ndarray       # (E, W) observed coded bit per frame
    mask: np.ndarray         # (E, W) where the bit was read
    column: np.ndarray       # data-column ordinal per slot
    candidate: np.ndarray    # allocation offset this slot assumes
    bit: np.ndarray          # bit within the column's Gray label
    frames: int
    other: dict
    session: np.ndarray      # (F,) frames read as ARQ session traffic: content free
    llr: np.ndarray | None = None   # (E, F) per-slot LLR, log P(0)/P(1), from tone energies


def _gray_llrs(rows, geom, column, candidate, bit):
    """(E, F) LLRs of each slot's coded bit from the rows' tone energies: the
    best Gray offset with the bit 0 against the best with it 1, over the
    column's median energy."""
    out = np.zeros((len(column), len(rows)), np.float32)
    zero = BITS3 == 0
    for f, r in enumerate(rows):
        E = r['energies']
        for c in np.unique(column):
            col = int(c)
            e = np.asarray(E[col], float)
            noise = max(float(np.median(e)), 1e-12)
            for a in np.unique(candidate[column == c]):
                bins = geom.first + (a + geom.stride * np.arange(8)) % geom.span - r['energy_first']
                q = e[bins] / noise
                sel = (column == c) & (candidate == a)
                for b in range(3):
                    out[sel & (bit == b), f] = q[zero[:, b]].max() - q[~zero[:, b]].max()
    return np.clip(out, -8, 8)


def index_slots(rows, geom, *, min_conf=0.3, soft=False):
    """Observer index rows of one record -> candidate coded-bit slots and the measured `other`.

    `soft` reads every frame through its tone energies: frames with a stray
    symbol stay in, and each slot carries its LLR per frame."""
    lit = np.array([[-1 if v is None else int(v) for v in r['lit']] for r in rows])
    conf = np.array([[0.0 if c is None else float(c) for c in r.get('conf', [1] * len(r['lit']))]
                     for r in rows])
    if lit.shape[1] != geom.ncols:
        raise ValueError(f'expected {geom.ncols} columns, got {lit.shape[1]}')
    ok = (lit >= 0) & (conf >= min_conf)
    session = np.array([r.get('family') == 'session' for r in rows])
    refs = geom.references
    # A frame that misses the bins most frames light at the reference columns
    # is a misread or another record; only the rest are read.
    modal = np.array([Counter(lit[ok[:, c], c].tolist()).most_common(1)[0][0]
                      if ok[:, c].any() else -1 for c in refs])
    agree = ((lit[:, refs] == modal) & ok[:, refs]).sum(1)
    keep = agree >= 20
    lit, ok, session = lit[keep], ok[keep], session[keep]
    ref_bins, moved = [], []
    for c in refs:
        seen = Counter(lit[ok[:, c], c].tolist())
        if not seen:
            ref_bins.append(None)
            continue
        value, count = seen.most_common(1)[0]
        ref_bins.append(value)
        if sum(seen.values()) >= 4 and count < 0.8 * sum(seen.values()):
            moved.append(int(c))
    data = np.setdiff1d(np.arange(geom.ncols), refs)
    offsets = (lit - geom.first) % geom.span
    shift = (offsets[:, data, None] - np.arange(geom.span)) % geom.span
    inside = (shift % geom.stride == 0) & (shift // geom.stride < 8)     # frame x column x allocation
    # A symbol outside the window that holds nearly all of a column's symbols
    # is an error; a frame with one is noisy and is not read.
    held = (inside & ok[:, data, None]).sum(0)
    best = held.max(1)
    sure = (held == best[:, None]).sum(1) == 1
    window = held.argmax(1)
    stray = (~inside[:, np.arange(len(data)), window] & ok[:, data])[:, sure].sum(1)
    clean = (stray == 0) & ok[:, data].all(1)
    if clean.sum() < 6:
        clean = stray <= 1
    rejected = int((~keep).sum() + (~clean).sum())
    # Allocations come from the clean frames alone: one stray symbol would
    # rule out the true window. Read softly, every frame counts and a window
    # may miss a few strays; a wrong one misses an eighth of the frames or so.
    allocations = [[a for a in range(geom.span) if inside[clean][ok[clean][:, c], k, a].all()]
                   for k, c in enumerate(data)]
    if soft:
        slack = max(1, int(0.04 * len(lit)))
        allocations = [np.flatnonzero(held[k] >= held[k].max() - slack).tolist() for k in range(len(data))]
        clean = np.ones(len(lit), bool)
        rejected = int((~keep).sum())
    lit, ok, offsets, inside, session = lit[clean], ok[clean], offsets[clean], inside[clean], session[clean]
    frames = int(clean.sum())
    rows_v, rows_m, column, candidate, bit = [], [], [], [], []
    for k, c in enumerate(data):
        cands = allocations[k]
        for a in cands:
            rel = (offsets[:, c] - a) % geom.span
            valid = ok[:, c] & (rel % geom.stride == 0) & (rel // geom.stride < 8)
            q = np.where(valid, rel // geom.stride, 0)
            for b in range(3):
                rows_v.append(BITS3[q, b].astype(bool))
                rows_m.append(valid)
                column.append(k)
                candidate.append(a)
                bit.append(b)
    training = []
    width = max((len(r.get('training') or []) for r in rows), default=0)
    for i in range(width):
        seen = Counter(r['training'][i] for r in rows
                       if len(r.get('training') or []) == width and r['training'][i] is not None)
        training.append(seen.most_common(1)[0][0] if seen else None)
    other = dict(references=refs.tolist(), reference_bins=ref_bins, moved_references=moved,
                 frames_read=frames, frames_rejected=rejected,
                 structure='free' if moved else 'checked', data_columns=data.tolist(),
                 allocation_candidates=allocations, training=training)
    column, candidate, bit = np.array(column), np.array(candidate), np.array(bit)
    if not soft:
        return Slots(_pack(np.array(rows_v).T), _pack(np.array(rows_m).T), column, candidate, bit,
                     frames, other, session)
    kept = [r for r, k in zip(rows, keep) if k]
    llr = _gray_llrs(kept, geom, np.asarray(data)[column], candidate, bit)
    return Slots(_pack((llr < 0).T), _pack(np.ones_like(llr, bool).T), column, candidate, bit,
                 frames, other, session, llr)


def restrict(slots, allocation, first):
    """The slots with each column held to the allocation ``allocation`` names
    (absolute, or None where open); a named allocation the frames rule out
    leaves its column as it was."""
    cands = [list(c) for c in slots.other['allocation_candidates']]
    keep = np.ones(len(slots.values), bool)
    for k, a in enumerate(allocation):
        if a is not None and a - first in cands[k]:
            keep &= (slots.column != k) | (slots.candidate == a - first)
            cands[k] = [a - first]
    other = dict(slots.other, allocation_candidates=cands)
    return Slots(slots.values[keep], slots.mask[keep], slots.column[keep], slots.candidate[keep],
                 slots.bit[keep], slots.frames, other, slots.session,
                 None if slots.llr is None else slots.llr[keep])


def frame_subset(slots, keep):
    """The slots read over the frames in ``keep`` only."""
    pick = lambda words: _pack(_unpack(words, slots.frames)[:, keep].T)
    return Slots(pick(slots.values), pick(slots.mask), slots.column, slots.candidate, slots.bit,
                 int(keep.sum()), slots.other, slots.session[keep],
                 None if slots.llr is None else slots.llr[:, keep])


def prior_slots(slots, chan):
    """Coded position -> slot index for every exact ``chan`` entry (emitted ->
    coded) whose column the slots hold to one reading."""
    settled = np.array([len(c) == 1 for c in slots.other['allocation_candidates']])
    where = {3 * int(k) + int(b): e for e, (k, b) in enumerate(zip(slots.column, slots.bit)) if settled[k]}
    return {int(c): where[e] for e, c in enumerate(chan) if c is not None and e in where}


def beacon_like(slots, fixed, template, pn, layout, *, least=16):
    """Session-labelled frames whose bits, read through the exact slots,
    match every protocol-fixed beacon bit there: a beacon whose header was
    missed. It takes ``least`` fixed bits read to tell; short of that, no
    frame is relabelled."""
    reads = [(t, fixed[layout.sys[t]]) for t in template if layout.sys[t] in fixed]
    out = np.zeros(slots.frames, bool)
    if len(reads) < least:
        return out
    match = np.ones(slots.frames, bool)
    for t, e in reads:
        seen = _unpack(slots.mask[e], slots.frames)
        match &= seen & (_unpack(slots.values[e], slots.frames) == bool(template[t] ^ pn[t]))
    return match & slots.session


# --------------------------------------------------------------------------- #
# The RSC1 walk: frame bits and the systematic/first-parity slots

def _distinct(patterns, known, limit):
    """Representatives of candidate value patterns, merging candidates that agree
    where both are read; each with the candidates it stands for."""
    remaining = np.arange(len(patterns))
    reps = []
    while len(remaining) and len(reps) < limit:
        r = remaining[0]
        clash = _pc((patterns[remaining] ^ patterns[r]) & known[remaining] & known[r]) > 0
        reps.append((r, remaining[~clash]))
        remaining = remaining[clash]
    return reps, len(remaining) > 0


def _vector(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')


def _reduce(basis, vec):
    for pivot in sorted(basis, reverse=True):
        if vec >> pivot & 1:
            vec ^= basis[pivot]
    return vec


def _insert(basis, vec):
    """GF(2) span of frame-bit columns, a constant column always included."""
    vec = _reduce(basis, vec)
    if not vec:
        return basis
    out = dict(basis)
    pivot = vec.bit_length() - 1
    for p, v in out.items():
        if v >> pivot & 1:
            out[p] = v ^ vec
    out[pivot] = vec
    return out


def _basis(columns):
    basis = _insert({}, _vector(np.ones(len(columns), bool)))
    for t in range(columns.shape[1]):
        basis = _insert(basis, _vector(columns[:, t]))
    return basis


class _Walk:
    """RSC1 over the slots: each step finds the (systematic, parity) slot pair and reads bit t.

    Walks are merged by the encoder state of every frame, since the future of
    a walk depends on nothing else. A node keeps every bit history that
    reached it (up to `keep`): parity is linear in earlier bits, so where
    frames share a stretch of bits, other slot pairs explain a step as well as
    the true one, and histories that differ by an error the trellis absorbs
    arrive at the same states. The frame CRC tells them apart at the end.

    Session frames carry no protocol content: the template and the content
    dictionary bind only the others, and the trellis and the CRC check all.
    `fixed` (coded position -> slot) holds a prior's exact entries: their
    slots serve only their own step."""

    def __init__(self, slots, n, *, template, pn, min_frames, content=None, backward=False, keep=48,
                 opening=1024, fixed=None, layout=None):
        self.slots, self.n, self.template, self.pn = slots, n, template, pn
        self.layout = layout or Layout.of(n, 3 * n + 12)
        self.fixed = fixed or {}
        self.reserved = np.zeros(len(slots.values), bool)
        self.reserved[list(self.fixed.values())] = True
        self.protocol = _pack(~slots.session)
        self.content, self.backward, self.opening = content, backward, opening
        self.min_frames, self.keep = min_frames, keep
        V = slots.values
        self.emitted = 3 * slots.column + slots.bit
        # How many allocation readings a slot's column still has: a settled
        # column's slot is spent before a reading that may be the wrong one.
        self.readings = np.array([len(slots.other['allocation_candidates'][c]) for c in slots.column])
        # A pair never joins two allocation readings of one column.
        self.exclude = ((slots.column[:, None] == slots.column[None, :])
                        & (slots.candidate[:, None] != slots.candidate[None, :])) | np.eye(len(V), dtype=bool)

    def root(self, live):
        F = self.slots.frames
        # Frames whose content the dictionary lacks drop out as the walk reads
        # past where it diverges, so fewer need to last the walk.
        share = 0.3 if self.content is not None else 0.6
        # Read softly, frames leave at a rate set by the noise, not by how
        # many were heard; a share of them as the floor would let more frames
        # do worse.
        self.floor = self.min_frames if self.slots.llr is not None else max(self.min_frames, int(share * _pc(live)))
        cons = None if self.content is None else np.ones((F, len(self.content['bits'])), bool)
        return dict(states=np.zeros(F, np.int8), live=live, cost=0, derived=0, cons=cons,
                    basis=_basis(np.zeros((int(_pc(live)), 0), bool)),
                    variants=[dict(U=np.zeros((F, self.n), bool), free=np.ones(len(self.slots.values), bool),
                                   pairs=[])])

    def _exact_pairs(self, k, L, free):
        """Pairs that agree in every live frame, found by hashing slot patterns."""
        V, M = self.slots.values, self.slots.mask
        whole = free & (_pc((M & L) ^ L) == 0)
        index = {}
        for e in np.flatnonzero(whole):
            index.setdefault((V[e] & L).tobytes(), []).append(e)
        pi, pj = [], []
        for e in np.flatnonzero(whole):
            for f in index.get(((V[e] ^ k) & L).tobytes(), ()):
                if not self.exclude[e, f]:
                    pi.append(e)
                    pj.append(f)
        return np.array(pi, int), np.array(pj, int)

    def _tolerant_pairs(self, k, L, free):
        """The best pairs where some live frames disagree; those frames drop out."""
        V, M = self.slots.values, self.slots.mask
        both = (M & L)[:, None, :] & M[None, :, :]
        supp = _pc(both)
        mism = _pc((V[:, None, :] ^ V[None, :, :] ^ k) & both)
        need = max(self.min_frames, int(0.5 * _pc(L)))
        ok = (supp >= need) & ~self.exclude & free[:, None] & free[None, :]
        if not ok.any():
            return np.zeros(0, int), np.zeros(0, int)
        best = mism[ok].min()
        if best > max(1, int(0.1 * need)):
            return np.zeros(0, int), np.zeros(0, int)
        i, j = np.nonzero(ok & (mism <= best))
        order = np.argsort(-supp[i, j], kind='stable')
        return i[order], j[order]

    def allowed(self, t):
        """Slots a step may take: none a prior holds for another step. A
        termination step (t None) may take any held termination slot."""
        allow = ~self.reserved
        allow[[self.fixed[c] for c in self.own(t) if c in self.fixed]] = True
        return allow

    def own(self, t):
        """Coded positions a step reads: (systematic, first parity) of bit t;
        of a pair (t, t+1), both systematic bits and the parity after them."""
        lay, tail = self.layout, self.layout.tail
        if t is None:
            return [c for c in self.fixed if c >= tail and (c - tail) % 4 < 2]
        if isinstance(t, tuple):
            return [int(lay.sys[t[0]]), int(lay.sys[t[1]]), int(lay.p1[t[1]])]
        return [int(lay.sys[t]), int(lay.p1[t])]

    def expand(self, node, t, limit):
        if isinstance(t, tuple):
            return self.expand2(node, t, limit)
        sl = self.slots
        V, M, F = sl.values, sl.mask, sl.frames
        k = _pack(self._kappa(node['states']))
        L = node['live']
        allow = self.allowed(t)
        free = np.any([v['free'] for v in node['variants']], axis=0) & allow
        # Every coded bit has a slot of its own, so a walk never reads one twice.
        if sl.llr is not None:
            return self._soft_children(node, t, limit, free)
        i, j = self._exact_pairs(k, L, free)
        if t is not None:
            i, j = self._held(t, i, j)
        if not len(i):
            i, j = self._tolerant_pairs(k, L, free)
            if t is not None:
                i, j = self._held(t, i, j)
            if not len(i):
                return [], False
        order = np.argsort(self.readings[i] + self.readings[j], kind='stable')
        i, j = i[order], j[order]
        known = (M[i] | M[j]) & L
        u = (V[i] & M[i]) | ((V[j] ^ k) & M[j] & ~M[i])
        if t is not None and self.template is not None and t in self.template:
            want = _pack(np.full(F, bool(self.template[t] ^ self.pn[t])))
            P = L & self.protocol
            fits = _pc((u ^ want) & known & P) <= max(1, 0.05 * _pc(P))
            i, j, known, u = i[fits], j[fits], known[fits], u[fits]
            if not len(i):
                return [], False
        reps, more = _distinct(u, known, limit)
        children = []
        for r, same in reps:
            constant = _pc(u[r] & known[r]) in (0, _pc(known[r]))
            bad = (V[i[r]] ^ V[j[r]] ^ k) & M[i[r]] & M[j[r]] & L
            new_live = known[r] & ~bad
            if _pc(new_live) < self.floor:
                continue
            bits = _unpack(u[r], F)
            alive = _unpack(new_live, F)
            # A protocol-fixed bit reads as its known value: a frame that reads
            # otherwise is another kind of frame and drops out.
            dropped = int(_pc(L) - _pc(new_live))
            if t is not None and self.template is not None and t in self.template:
                other = alive & ~sl.session & (bits != bool(self.template[t] ^ self.pn[t]))
                if other.sum() > max(1, 0.05 * alive.sum()):
                    continue
                alive &= ~other
                new_live = _pack(alive)
                if _pc(new_live) < self.floor:
                    continue
            cons, surprise = node['cons'], 0.0
            if t is not None and cons is not None and t < self.content['bits'].shape[1]:
                # Each frame keeps the dictionary contents its bits still fit,
                # and the reading pays the bits of surprise its reading costs
                # under them. A frame that fits none leaves.
                fit = ~self.content['known'][:, t] | (self.content['bits'][:, t] == (bits ^ self.pn[t])[:, None])
                fit |= sl.session[:, None]
                share = (cons & fit).sum(1) / np.maximum(cons.sum(1), 1)
                cons = cons & fit
                lost = alive & (share == 0)
                surprise = float(-np.log2(share[alive & ~lost]).sum())
                dropped += int(lost.sum())
                alive &= ~lost
                new_live = _pack(alive)
                if _pc(new_live) < self.floor:
                    continue
            variants = []
            for v in node['variants']:
                # Any pair of this reading still free in this history; the pair
                # is spent, its equals stay free for whatever reads alike later.
                usable = same[v['free'][i[same]] & v['free'][j[same]] & allow[i[same]] & allow[j[same]]]
                if not len(usable):
                    continue
                e_s, e_p = i[usable[0]], j[usable[0]]
                own = v['free'].copy()
                own[self.emitted == self.emitted[e_s]] = False
                own[self.emitted == self.emitted[e_p]] = False
                U = v['U'].copy()
                if t is not None:
                    U[:, t] = bits & alive
                variants.append(dict(U=U, free=own, pairs=v['pairs'] + [(int(e_s), int(e_p))]))
            if not variants:
                continue
            read = slice(0, t) if not self.backward else slice((t if t is not None else self.n - 1) + 1, self.n)
            basis = node['basis'] if node['live'].tobytes() == new_live.tobytes() else \
                _basis(variants[0]['U'][alive][:, read])
            vec = _vector(bits[alive])
            derived = t is not None and not constant and _reduce(basis, vec) == 0
            states = np.where(alive, self._advance(node['states'], bits), 0).astype(np.int8)
            children.append(dict(states=states, live=new_live, variants=variants, cons=cons,
                                 basis=basis if derived else _insert(basis, vec),
                                 derived=node['derived'] + derived,
                                 cost=node['cost'] + 8 * dropped + surprise))
        return children, more

    def soft_scores(self, states, live, i, j):
        """Bits of likelihood that slots i (systematic) and j (first parity)
        carry this step, per candidate pair, against two unrelated slots: the
        BCJR branch metric of each frame's known state, summed over live
        frames. Also each frame's reading of the bit, its LLR, and each
        frame's bits."""
        Ls, Lp = self.slots.llr[i][:, live], self.slots.llr[j][:, live]
        # The parity reads u ^ kappa: its sign under u = 0 and u = 1.
        sgn0 = 1.0 - 2.0 * self._kappa(states)[live]
        sgn1 = -sgn0
        g0 = 0.5 * (_SGN_U[0] * Ls + sgn0 * Lp)
        g1 = 0.5 * (_SGN_U[1] * Ls + sgn1 * Lp)
        norm = np.logaddexp(Ls / 2, -Ls / 2) + np.logaddexp(Lp / 2, -Lp / 2)
        ll = (np.logaddexp(g0, g1) - norm + np.log(2)) / np.log(2)
        return ll.sum(1), g0 - g1, ll

    def _soft_children(self, node, t, limit, free):
        """Candidate pairs from the hard readings, ranked by soft score; the
        best is taken alone when it clears SOFT_MARGIN over every other
        reading, else every reading within the margin goes on. A frame whose
        reading is weak stays live on its likelier bit; one whose two slots
        both disagree with every reading (SOFT_CONFLICT) has left the true
        trellis path, by noise or an earlier weak bit, and leaves."""
        sl = self.slots
        V, F = sl.values, sl.frames
        L = node['live']
        live = _unpack(L, F)
        k = _pack(self._kappa(node['states']))
        cand = np.flatnonzero(free)
        mism = _pc((V[cand][:, None] ^ V[cand][None, :] ^ k) & L)
        ok = ~self.exclude[np.ix_(cand, cand)] & (mism <= max(1, int(0.3 * live.sum())))
        a, b = np.nonzero(ok)
        i, j = cand[a], cand[b]
        if t is not None:
            i, j = self._held(t, i, j)
        if not len(i):
            return [], False
        best = np.argsort(_pc((V[i] ^ V[j] ^ k) & L), kind='stable')[:16 * limit]
        i, j = i[best], j[best]
        score, lu, ll = self.soft_scores(node['states'], live, i, j)
        # A true pair earns up to a bit per frame; one earning less than half
        # that is two unrelated slots that happen to agree in most frames.
        fit = score >= 0.5 * live.sum()
        if not fit.any():
            return [], False
        i, j, score, lu, ll = i[fit], j[fit], score[fit], lu[fit], ll[fit]
        # Readings within SOFT_APART frames of a better one are that reading
        # with a weak frame or two, not another.
        ranked = []
        for r in np.argsort(-score, kind='stable'):
            if all(((lu[r] < 0) != (lu[q] < 0)).sum() >= SOFT_APART for q in ranked):
                ranked.append(r)
            if score[r] < score[ranked[0]] - SOFT_MARGIN:
                break
        top = score[ranked[0]]
        take = [r for r in ranked if top - score[r] < SOFT_MARGIN]
        more = len(take) > limit
        children = []
        for r in take[:limit]:
            bits = np.zeros(F, bool)
            bits[live] = lu[r] < 0
            alive = live.copy()
            alive[live] = ll[r] > -SOFT_CONFLICT
            if alive.sum() < self.floor:
                continue
            variants = []
            for v in node['variants']:
                e_s, e_p = int(i[r]), int(j[r])
                if not (v['free'][e_s] and v['free'][e_p]):
                    continue
                own = v['free'].copy()
                own[self.emitted == self.emitted[e_s]] = False
                own[self.emitted == self.emitted[e_p]] = False
                U = v['U'].copy()
                if t is not None:
                    U[:, t] = bits & alive
                variants.append(dict(U=U, free=own, pairs=v['pairs'] + [(e_s, e_p)]))
            if not variants:
                continue
            states = np.where(alive, self._advance(node['states'], bits), 0).astype(np.int8)
            children.append(dict(node, states=states, live=_pack(alive), variants=variants,
                                 cost=node['cost'] + float(top - score[r]) + 8 * int(live.sum() - alive.sum())))
        return children, more

    def expand2(self, node, pair, limit):
        """Two bits at once, for a punctured record whose first parity is sent
        every other bit: slots a, b, f with V[a] ^ V[b] ^ V[f] = CARRY[state]
        in every live frame read u_t, u_t+1 and the parity after them."""
        sl = self.slots
        V, M, F = sl.values, sl.mask, sl.frames
        L = node['live']
        allow = self.allowed(pair)
        free = np.any([v['free'] for v in node['variants']], axis=0) & allow & (_pc((M & L) ^ L) == 0)
        cand = np.flatnonzero(free)
        carry = _pack(CARRY[node['states']]) & L
        h = _hash(V[cand] & L)
        order = np.argsort(h, kind='stable')
        x = h[:, None] ^ h[None, :] ^ _hash(carry)
        lo, hi = np.searchsorted(h[order], x, 'left'), np.searchsorted(h[order], x, 'right')
        held = [self.fixed.get(c) for c in self.own(pair)]
        hits = np.nonzero(hi > lo)
        if len(hits[0]) > 32 * limit:
            # Too few frames for three slots to single out a step.
            return [], True
        readings = {}
        for a, b in zip(*hits):
            for f in order[lo[a, b]:hi[a, b]]:
                A, B, P = (int(cand[a]), int(cand[b]), int(cand[f]))
                if len({A, B, P}) < 3 or self.exclude[A, B] or self.exclude[A, P] or self.exclude[B, P]:
                    continue
                if any(want is not None and want != got for want, got in zip(held, (A, B, P))):
                    continue
                if _pc((V[A] ^ V[B] ^ V[P] ^ carry) & L):
                    continue
                key = ((V[A] & L).tobytes(), (V[B] & L).tobytes())
                readings.setdefault(key, []).append((A, B, P))
        more = len(readings) > limit
        children = []
        alive = _unpack(L, F)
        for triples in list(readings.values())[:limit]:
            A, B, _ = triples[0]
            u0, u1 = _unpack(V[A], F) & alive, _unpack(V[B], F) & alive
            variants = []
            for v in node['variants']:
                usable = [tr for tr in triples if v['free'][list(tr)].all()]
                if not usable:
                    continue
                own = v['free'].copy()
                for e in usable[0]:
                    own[self.emitted == self.emitted[e]] = False
                U = v['U'].copy()
                U[:, pair[0]], U[:, pair[1]] = u0, u1
                variants.append(dict(U=U, free=own, pairs=v['pairs'] + [usable[0]]))
            if not variants:
                continue
            states = self._advance(self._advance(node['states'], u0), u1)
            children.append(dict(node, states=np.where(alive, states, 0).astype(np.int8), variants=variants))
        return children, more

    def _held(self, t, i, j):
        s, p = (self.fixed.get(c) for c in self.own(t))
        keep = ((i == s) if s is not None else True) & ((j == p) if p is not None else True)
        keep = np.broadcast_to(keep, i.shape)
        return i[keep], j[keep]

    def merge(self, children, beam):
        """Children that reach the same states pool their histories. Among
        equal evidence, a node whose readings were new information goes first:
        a reading that only repeats a sum of bits already read is how a slot
        pair from a shared stretch imitates the true one. (A varying frame bit
        is new unless it is the CRC or too few frames differ; a shared bit is
        the constant it reads as.)"""
        F = self.slots.frames
        nodes = {}
        for c in sorted(children, key=lambda c: (c['cost'], c['derived'])):
            alive = _unpack(c['live'], F)
            key = (c['live'].tobytes(), c['states'][alive].tobytes())
            if key not in nodes:
                nodes[key] = c
                continue
            pool = nodes[key]['variants']
            seen = {np.packbits(v['U']).tobytes() for v in pool}
            for v in c['variants']:
                if len(pool) < self.keep and np.packbits(v['U']).tobytes() not in seen:
                    pool.append(v)
        merged = list(nodes.values())
        return merged[:beam], len(merged) > beam

    def _kappa(self, states):
        """Parity minus input at this step: r0^r1 before it, which walking back
        are bits 1 and 2 of the state after it."""
        s = states.astype(int)
        return (((s >> 1) ^ (s >> 2)) & 1).astype(bool) if self.backward else KAPPA[s]

    def _advance(self, states, bits):
        s, u = states.astype(int), bits.astype(int)
        if not self.backward:
            return NS[s, u]
        b0, b1, b2 = s & 1, (s >> 1) & 1, (s >> 2) & 1
        return b1 | b2 << 1 | (b0 ^ u ^ b2) << 2

    def run(self, nodes, times, beam):
        """Walk the given positions (None: a termination step, walking back)."""
        overflow = False
        for step, t in enumerate(times):
            # The last bits wait on the tail (forward) or on state 0 (back).
            # Walking back, the first two steps leave every frame in a state
            # with r0^r1 = 0, so any two slots that read alike fit them; the
            # third step tells those apart, so they are all kept until then.
            width = beam * 4 if step >= len(times) - 4 else beam
            if isinstance(t, tuple) and step >= len(times) - 3:
                # The CRC and padding close a punctured frame: each of the last
                # pairs reads three ways or more until the tail decides.
                width = beam * 32
            if self.backward and step < 3:
                width = self.opening
            children = []
            for node in nodes:
                kids, more = self.expand(node, t, width)
                children += kids
                overflow |= more
            nodes, more = self.merge(children, width)
            overflow |= more
            if not nodes:
                return [], overflow, t
        end = self.start if self.backward else self.tail
        nodes = [n for n in (end(n) for n in nodes) if n is not None]
        return nodes, overflow, (None if nodes else self.n)

    def start(self, node):
        """Walking back, every frame must arrive at state 0 before bit 0."""
        F = self.slots.frames
        alive = _unpack(node['live'], F)
        wrong = alive & (node['states'] != 0)
        if wrong.sum() > max(1, 0.05 * alive.sum()):
            return None
        return dict(node, live=_pack(alive & ~wrong))

    def tail(self, node):
        """The three termination steps: inputs the final state fixes, so both
        slots of each are predicted. A walk whose last bits are wrong ends in
        the wrong state and finds no slots for them."""
        sl = self.slots
        V, M, F = sl.values, sl.mask, sl.frames
        L = node['live']
        alive = _unpack(L, F)
        s = node['states'].astype(int)
        free = np.any([v['free'] for v in node['variants']], axis=0) & self.allowed(None)
        readable = M & L
        supp = _pc(readable)
        need = max(self.min_frames, int(0.5 * _pc(L)))
        for _ in range(3):
            u = np.array([_term_u(int(x)) for x in s])
            for pattern in (u.astype(bool), PAR[s, u].astype(bool)):
                mism = _pc((V ^ _pack(pattern & alive)) & readable)
                hit = np.flatnonzero(free & (supp >= need) & (mism <= max(1, int(0.05 * need))))
                if not len(hit):
                    return None
                free[self.emitted == self.emitted[hit[0]]] = False
            s = NS[s, u]
        return node


def track_info(slots, n, *, live=None, template=None, pn=None, content=None, beam=8, starts=16,
               min_frames=6, forward=True, fixed=None, layout=None):
    """Walk RSC1 over the slots; return surviving nodes with their bit histories.

    Bit 0 opens from state 0 in every frame, where the systematic slot and its
    parity read alike. The second parity stream and the trellis walked back
    from its tail open the same way, so every opening gets a beam of its own
    and the frame CRC tells them apart at the end.

    Punctured at rate 1/2, the first parity is sent for even bits only; after
    bit 0 the walk goes forward two bits per step."""
    F = slots.frames
    live = _pack(np.ones(F, bool)) if live is None else live
    layout = layout or Layout.of(n, 3 * n + 12)
    survivors, lost, overflow = [], [], False
    if layout.stride == 2:
        if n % 2 == 0 or not (layout.p1[::2] >= 0).all():
            raise ValueError('the stride-2 walk reads rate 1/2 with an odd bit count')
        # Each pair step reads its three slots in any role that fits, and a
        # few of those histories run alongside the true one to the end.
        beam = max(beam, 32)
        walk = _Walk(slots, n, template=template, pn=pn, min_frames=min_frames, content=content, fixed=fixed,
                     layout=layout)
        openings, more = walk.expand(walk.root(live), 0, starts) if forward else ([], False)
        for opening in openings:
            nodes, step_more, at = walk.run([opening], [(t, t + 1) for t in range(1, n, 2)], beam)
            more |= step_more
            survivors += nodes
            if at is not None:
                lost.append(at[0] if isinstance(at, tuple) else at)
        return dict(status='walked' if survivors else 'lost', hypotheses=survivors, overflow=more,
                    openings=len(openings), at=max(lost) if lost and not survivors else None)
    # From the tail back, frames differ in state from the first step; forward,
    # frames that share an opening share a state until their bits part.
    back = _Walk(slots, n, template=template, pn=pn, min_frames=min_frames, content=content, backward=True,
                 fixed=fixed, layout=layout)
    nodes, more, at = back.run([back.root(live)], [None] * 3 + list(range(n - 1, -1, -1)), beam)
    overflow |= more
    survivors += nodes
    if at is not None:
        lost.append(at)
    walk = _Walk(slots, n, template=template, pn=pn, min_frames=min_frames, content=content, fixed=fixed,
                 layout=layout)
    openings, more = walk.expand(walk.root(live), 0, starts) if forward else ([], False)
    overflow |= more
    for opening in openings:
        nodes, more, at = walk.run([opening], range(1, n), beam)
        overflow |= more
        survivors += nodes
        if at is not None:
            lost.append(at)
    return dict(status='walked' if survivors else 'lost', hypotheses=survivors, overflow=overflow,
                openings=len(openings), at=max(lost) if lost and not survivors else None)


# --------------------------------------------------------------------------- #
# Which heard text each frame carries

def text_clusters(slots, *, near=0.27):
    """Frames grouped by the text they carry, and the slots the text alone decides.

    Two beacons with one text differ only in the slots the caller byte, the
    marker and the CRC reach; two with different texts differ in those and in
    text slots besides. Frames closer than `near` of the settled slots are
    read as one text; every slot that differs within such a pair is not a
    text slot. The rest are the text slots, equal across a text's frames, and
    frames equal on them form one cluster. A pair read wrongly as one text
    only removes text slots, which merges texts and their frames then fail
    their CRC.
    """
    settled = np.array([len(slots.other['allocation_candidates'][c]) == 1 for c in slots.column])
    Y = _unpack(slots.values[settled], slots.frames)                 # slots x frames
    D = (Y[:, :, None] != Y[:, None, :]).sum(0)
    close = (D > 0) & (D <= near * len(Y))
    varies = np.zeros(len(Y), bool)
    for i, j in zip(*np.nonzero(np.triu(close))):
        varies |= Y[:, i] != Y[:, j]
    text = Y[~varies]
    _, labels = np.unique(text.T, axis=0, return_inverse=True)
    labels = labels.ravel()
    # Slots that change only between texts, under any reading of their
    # column, belong to the text; a slot no frame changes may be any constant
    # bit, after the text too.
    every = _unpack(slots.values, slots.frames)
    within = np.zeros(len(every), bool)
    for c in np.unique(labels):
        group = every[:, labels == c]
        within |= group.any(1) & ~group.all(1)
    constant = every.all(1) | ~every.any(1)
    return text, labels, np.flatnonzero(~within & ~constant)


def text_codes(content, pn):
    """Systematic and first-parity bits of each text's known prefix, in coded
    order (sys t, par1 t), t below the prefix."""
    n = content['prefix']
    u = content['bits'][:, :n] ^ pn[:n]
    X = np.zeros((len(u), 2 * n), bool)
    s = np.zeros(len(u), int)
    for t in range(n):
        X[:, 2 * t], X[:, 2 * t + 1] = u[:, t], u[:, t] ^ KAPPA[s]
        s = NS[s, u[:, t].astype(int)]
    return X


def _patterns(rows, columns):
    p = np.zeros(columns.shape[1], np.int64)
    for r in rows:
        p = p * 2 + columns[r]
    return p


def _explained(Yk, X, rows, texts):
    """Text slots whose pattern over the assigned clusters some text position
    of the assigned texts also has, counted as multisets."""
    if not rows:
        return Yk.shape[1]
    n = Counter(_patterns(rows, Yk).tolist())
    m = Counter(_patterns(texts, X).tolist())
    return sum(min(v, m[k]) for k, v in n.items())


def _core_beam(Yk, X, core, width):
    """Texts for the core clusters by beam over the pattern likelihood: text
    slots are a random part of the text positions, so their patterns over the
    clusters are drawn from the texts' position patterns."""
    states = [((), 0.0)]
    T = len(X)
    for c in core:
        k = len(states[0][0]) + 1
        grown = []
        for A, _ in states:
            n = np.bincount(_patterns(core[:k - 1], Yk) * 2 + Yk[c], minlength=2 ** k)
            P = _patterns(A, X)[None, :] * 2 + X                     # texts x positions
            M = np.zeros((T, 2 ** k))
            np.add.at(M, (np.repeat(np.arange(T), X.shape[1]), P.ravel()), 1)
            L = (n[None, :] * np.log((M + 0.5) / (X.shape[1] + 0.5 * 2 ** k))).sum(1)
            for a in np.argsort(-L)[:width]:
                if a not in A:
                    grown.append((A + (int(a),), float(L[a])))
        grown.sort(key=lambda g: -g[1])
        states = grown[:width]
    return list(states[0][0]) if states else []


def _likelihood(Yk, X, rows, texts):
    k = len(rows)
    n = np.bincount(_patterns(rows, Yk), minlength=2 ** k)
    m = np.bincount(_patterns(texts, X), minlength=2 ** k)
    return float((n * np.log((m + 0.5) / (X.shape[1] + 0.5 * 2 ** k))).sum())


def _core(Yk, X, rows, width, orders):
    """The beam ranks partial assignments myopically and can drop the true one
    early, depending on the order clusters join it; several orders, each
    finished by coordinate ascent on the whole core, keep the likeliest."""
    rng = np.random.default_rng(0)
    best = (-np.inf, rows, [])
    for trial in range(orders):
        order = list(rows) if trial == 0 else [int(c) for c in rng.permutation(rows)]
        texts = _core_beam(Yk, X, order, width)
        if len(texts) < len(order):
            continue
        while True:
            moved = False
            for i in range(len(order)):
                rest = texts[:i] + texts[i + 1:]
                here = _likelihood(Yk, X, order, texts)
                score, a = max((_likelihood(Yk, X, order, texts[:i] + [a] + texts[i + 1:]), a)
                               for a in range(len(X)) if a not in rest)
                if score > here + 1e-9:
                    texts[i], moved = a, True
            if not moved:
                break
        score = _likelihood(Yk, X, order, texts)
        if score > best[0]:
            best = (score, order, texts)
    return list(best[1]), list(best[2])


def assign_texts(Yk, labels, X, *, core=8, width=1000, orders=4, explained=0.93, margin=None):
    """Heard text per cluster (index into X), or None. An assignment stands only
    when it explains the text slots and no other text comes within `margin`
    slots of it; anything less is left out, never guessed."""
    C = len(Yk)
    sizes = np.bincount(labels, minlength=C)
    order = [int(c) for c in np.argsort(-sizes, kind='stable')]
    margin = margin or max(6, int(0.04 * Yk.shape[1]))
    if C < core:
        return [None] * C
    # Fewer clusters than this explain the text slots under any texts at all.
    # A core cluster whose text was never heard spoils the search for the
    # rest, so cores are tried in turn, each with one of the core swapped for
    # the next-largest cluster, until one explains the text slots.
    pool = order[:core + 3]
    tries = [pool[:core]] + [pool[:core][:i] + pool[:core][i + 1:] + [extra]
                             for extra in pool[core:] for i in reversed(range(core))]
    for rows in tries:
        rows, texts = _core(Yk, X, rows, width, orders)
        if _explained(Yk, X, rows, texts) >= explained * Yk.shape[1]:
            break
    else:
        return [None] * C
    sigma = [None] * C
    for r, a in zip(rows, texts):
        sigma[r] = a

    def fits(c):
        others = [r for r in range(C) if sigma[r] is not None and r != c]
        used = {sigma[r] for r in others}
        base = _explained(Yk, X, others, [sigma[r] for r in others])
        score = sorted(((_explained(Yk, X, others + [c], [sigma[r] for r in others] + [a]), a)
                        for a in range(len(X)) if a not in used), reverse=True)
        best = score[0] if score else (0, None)
        second = score[1][0] if len(score) > 1 else 0
        return best[1] if best[0] >= base - margin // 2 and best[0] - second >= margin else None

    for c in order:
        if sigma[c] is None:
            sigma[c] = fits(c)
    for c in order:                       # every assignment re-checked against all the others
        if sigma[c] is not None and fits(c) != sigma[c]:
            sigma[c] = None
    return sigma


def known_prefix(slots, content, pn, **options):
    """Frame bits below the content's prefix for every frame whose text is
    assigned, with the assignment evidence."""
    Yk_slots, labels, index = text_clusters(slots)
    C = labels.max() + 1 if len(labels) else 0
    Yk = np.array([Yk_slots[:, np.flatnonzero(labels == c)[0]] for c in range(C)])
    X = text_codes(content, pn)
    sigma = assign_texts(Yk, labels, X, **options) if C else []
    n = content['prefix']
    U = np.zeros((slots.frames, n), bool)
    known = np.zeros(slots.frames, bool)
    for c, a in enumerate(sigma):
        if a is not None:
            frames = labels == c
            U[frames] = content['bits'][a, :n] ^ pn[:n]
            known |= frames
    evidence = dict(clusters=int(C), text_slots=int(len(Yk_slots)), assigned=int(sum(a is not None for a in sigma)),
                    frames=int(known.sum()),
                    texts=sorted({content['texts'][a] for a in sigma if a is not None}))
    return U, known, index, evidence


def track_from(slots, n, U0, known, t0, spent, *, template, pn, beam=8, min_frames=6, fixed=None,
               layout=None):
    """Walk RSC1 forward from bit t0 with the bits before it known per frame."""
    walk = _Walk(slots, n, template=template, pn=pn, min_frames=min_frames, fixed=fixed, layout=layout)
    root = walk.root(_pack(known))
    walk.floor = max(min_frames, int(0.6 * known.sum()))
    states = np.zeros(slots.frames, int)
    for t in range(t0):
        states = NS[states, U0[:, t].astype(int)]
    U = np.zeros((slots.frames, n), bool)
    U[:, :t0] = U0
    free = np.ones(len(slots.values), bool)
    free[spent] = False
    root.update(states=np.where(known, states, 0).astype(np.int8),
                variants=[dict(U=U, free=free, pairs=[])],
                basis=_basis(U[known]), basis_live=root['live'].tobytes())
    nodes, overflow, at = walk.run([root], range(t0, n), beam)
    return dict(status='walked' if nodes else 'lost', hypotheses=nodes, overflow=overflow,
                openings=1, at=at)


def choose_info(walk, pn, *, min_frames=6, share=0.9):
    """The one bit history that passes the frame CRC in `share` of its live
    frames; otherwise UNRESOLVED."""
    passing = []
    for node in walk['hypotheses']:
        F = len(node['states'])
        alive = _unpack(node['live'], F)
        for v in node['variants']:
            good = alive.copy()
            good[alive] = crc_ok(v['U'][alive] ^ pn[None, :])
            if good.sum() >= max(min_frames, share * alive.sum()):
                passing.append((node, v, good))
    if not passing:
        return None, 'no hypothesis passes the frame CRC'
    node, v, good = passing[0]
    for _, other, og in passing[1:]:
        common = good & og
        if (v['U'][common] != other['U'][common]).any():
            return None, 'two CRC-clean hypotheses disagree'
    return dict(U=v['U'], good=good, states=node['states'], free=v['free']), None


# --------------------------------------------------------------------------- #
# The RSC2 walk: the turbo permutation

def _snap(patterns, predicted, tol):
    """Each pattern's bytes, or a predicted pattern's within `tol` bits of it:
    a soft-read slot keeps the odd wrong hard bit in a CRC-clean frame."""
    P = np.asarray(predicted)
    d = _pc(patterns[:, None] ^ P[None])
    near = d.argmin(1)
    return [(P[n] if d[e, n] <= tol else patterns[e]).tobytes() for e, n in enumerate(near)]


def settle_readings(slots, predicted, G, tol=0):
    """Readings to count per slot: a column whose allocation is still open keeps
    the one reading whose bits match the most predicted patterns, when that
    reading is unique and matches at least one; otherwise every reading. A
    wrong reading's bits are sums of the true ones, which predicted bits
    rarely are, while two of every three coded bits are predicted."""
    known = {p.tobytes() for p in predicted}
    keep = np.ones(len(slots.values), bool)
    pending = {}
    for k, cands in enumerate(slots.other['allocation_candidates']):
        if len(cands) < 2:
            continue
        mine = slots.column == k
        bits = {a: _snap(slots.values[mine & (slots.candidate == a)] & G, predicted, tol) if tol else
                [(slots.values[e] & G).tobytes() for e in np.flatnonzero(mine & (slots.candidate == a))]
                for a in cands}
        score = {a: sum(b in known for b in bits[a]) for a in cands}
        best = max(score.values())
        if best and list(score.values()).count(best) == 1:
            keep[mine] = slots.candidate[mine] == max(score, key=score.get)
        else:
            # Still open: its readings wait for the walk to call for one.
            keep[mine] = False
            pending[k] = {a: (bits[a], [b in known for b in bits[a]])
                          for a in cands if score[a] == best}
    return keep, pending


def _pattern_counts(slots, G, keep=None, predicted=None, tol=0):
    """Distinct emitted bits per exact slot pattern over the frames in G
    (snapped to `predicted` within `tol` bits, when given)."""
    V, M = slots.values, slots.mask
    whole = _pc((M & G) ^ G) == 0
    if keep is not None:
        whole &= keep
    rows = np.flatnonzero(whole)
    keys = _snap(V[rows] & G, predicted, tol) if tol else [(V[e] & G).tobytes() for e in rows]
    bits = {}
    for e, key in zip(rows, keys):
        bits.setdefault(key, set()).add(3 * int(slots.column[e]) + int(slots.bit[e]))
    return Counter({k: len(v) for k, v in bits.items()})


def _nearest(left, pattern, tol, offers=()):
    """A slot pattern still unspent, or offered by a column still open, that
    reads like `pattern`, allowing a few frames a wrong second-parity bit (the
    CRC covers only frame bits)."""
    key = pattern.tobytes()
    if left[key] > 0:
        return key
    best, found = tol + 1, None
    for other, count in list(left.items()) + [(k, 1) for k in offers]:
        if count > 0:
            d = int(_pc(np.frombuffer(other, np.uint64) ^ pattern))
            if d < best:
                best, found = d, other
    return found


def track_turbo(slots, U, good, states1, *, beam=64, prior=None, layout=None, tolerance=0.03, snap=False):
    """Walk RSC2 with the frame bits known.

    Slots are counted by pattern: every pattern the systematic bits, first
    parity and first tail account for is spent, and second parity takes what
    is left, so a parity that reads like a systematic bit (RSC2 still in
    state 0) keeps its own slot. A walk counts only if it ends in the state
    its three tail steps confirm: a bit that is 0 in every frame leaves state 0
    unchanged, so moving it to the end gives an order that matches every slot
    until the tail. A `prior` order holds its exact positions to their bit's
    class. Where the second parity of one position is punctured, the walk
    takes it with the next: the pair's parity checks both."""
    F = len(good)
    n = U.shape[1]
    G = _pack(good)
    lay = layout or Layout.of(n, 3 * n + 12)
    _, cls, size = np.unique(U[good].T, axis=0, return_inverse=True, return_counts=True)
    cls = cls.ravel()
    first, _ = predicted_patterns(U, good, states1, dict(par2=[], T=[]), n, None, layout=lay)
    spent = [int(c) for c in np.r_[lay.sys, lay.p1[lay.p1 >= 0]]]
    tol = max(1, int(tolerance * good.sum()))
    predicted = [first[c] for c in spent + [lay.tail + 4 * k + i for k in range(3) for i in (0, 1)]]
    keep, pending = settle_readings(slots, predicted[:len(spent)], G, tol if snap else 0)
    left = _pattern_counts(slots, G, keep, predicted, tol if snap else 0)
    # A column still open offers each reading's bits (early second parity
    # reads like a systematic bit, so none is held back); the walk reading
    # one settles the column, and its other bits join the count.
    offers = {}
    for k, readings in pending.items():
        for a, (bits, _) in readings.items():
            for key in bits:
                offers.setdefault(key, []).append((k, a))

    def settle(h, key, take):
        """Children of walk h reading pattern `key`: from a counted slot, or
        by settling an open column whose reading has it."""
        out = []
        if h['left'][key] > 0:
            left = h['left'].copy()
            left[key] -= 1
            out.append((left, h['settled'], 0))
        for k, a in offers.get(key, ()):
            if k in h['settled']:
                continue
            left = h['left'].copy()
            for bit in pending[k][a][0]:
                left[bit] += 1
            left[key] -= 1
            out.append((left, h['settled'] | {k: a}, 1))
        return out[:take]
    for c in spent + [lay.tail + 4 * k + i for k in range(3) for i in (0, 1)]:
        left[first[c].tobytes()] -= 1
    held = list(prior) if prior is not None else [None] * n
    Upk = _pack(U) & G
    head = np.array([np.flatnonzero(cls == c)[0] for c in range(len(size))])
    hyps = [dict(s2=np.zeros(F, np.int8), used=np.zeros(len(size), int), T=[], par2=[], left=left,
                 cost=0, settled={})]
    t = 0
    while t < n:
        width = beam * 4 if t >= n - 4 else beam
        step = 2 if lay.p2[t] < 0 and t + 1 < n else 1
        children = []
        for h in hyps:
            if step == 2:
                children += _turbo_pairs(h, t, U, Upk, G, good, cls, size, head, held, offers, settle)
                continue
            k = KAPPA[h['s2']]
            P = _pack(U ^ k[:, None]) & G                              # (n, W)
            open_ = [j for j in range(n) if h['used'][cls[j]] < size[cls[j]]
                     and (held[t] is None or cls[j] == cls[held[t]])]
            if lay.p2[t] < 0:
                # The last position's parity is punctured: the tail checks it.
                for j in {cls[j]: j for j in open_}.values():
                    used = h['used'].copy()
                    used[cls[j]] += 1
                    s2 = np.where(good, NS[h['s2'], U[:, j].astype(int)], 0).astype(np.int8)
                    children.append(dict(h, s2=s2, used=used, T=h['T'] + [int(cls[j])], par2=h['par2'] + [P[j]]))
                continue
            hits = [(j, P[j].tobytes()) for j in open_
                    if h['left'][P[j].tobytes()] > 0 or P[j].tobytes() in offers]
            if snap and open_:
                # Read softly, the true parity's slot may carry a wrong bit
                # while another position's reads exactly: every position
                # within `tol` of a counted pattern is a candidate.
                keys = [k for k, v in h['left'].items() if v > 0] + list(offers)
                K = np.array([np.frombuffer(k, np.uint64) for k in keys])
                d = _pc(P[open_][:, None] ^ K[None])
                exact = {j for j, _ in hits}
                hits += [(j, keys[int(d[r].argmin())]) for r, j in enumerate(open_)
                         if j not in exact and d[r].min() <= tol]
            if not hits:      # a few frames may read a wrong second-parity bit
                hits = [(j, key) for j in open_ for key in [_nearest(h['left'], P[j], tol, offers)] if key]
            seen = set()
            for j, key in hits:
                if cls[j] in seen:
                    continue
                seen.add(cls[j])
                used = h['used'].copy()
                used[cls[j]] += 1
                s2 = np.where(good, NS[h['s2'], U[:, j].astype(int)], 0).astype(np.int8)
                miss = int(_pc(np.frombuffer(key, np.uint64) ^ P[j]))
                for left, settled, opened in settle(h, key, 8):
                    children.append(dict(s2=s2, used=used, T=h['T'] + [int(cls[j])], left=left,
                                         par2=h['par2'] + [P[j]], settled=settled,
                                         cost=h['cost'] + miss + opened))
        if not children:
            return dict(classes=cls, sizes=size, T=[None] * n, par2=[], s2=None, stopped=t)
        t += step
        # Walks in the same states with the same bits spent have the same
        # future: one goes on, and where their orders differ the position is
        # open, since both fit.
        merged = {}
        for c in sorted(children, key=lambda c: c['cost']):
            key = (c['s2'][good].tobytes(), c['used'].tobytes(), tuple(sorted(c['settled'].items())))
            if key in merged:
                kept = merged[key]
                kept['T'] = [a if a == b else None for a, b in zip(kept['T'], c['T'])]
            else:
                merged[key] = c
        hyps = list(merged.values())[:width]
    ended = []
    for h in hyps:
        s, ok = h['s2'].astype(int), True
        for _ in range(3):
            u = np.array([_term_u(int(x)) for x in s])
            for pattern in (u.astype(bool), PAR[s, u].astype(bool)):
                key = (_pack(pattern) & G).tobytes()
                found = settle(h, key, 1)
                if not found:
                    near = _nearest(h['left'], _pack(pattern) & G, tol, offers)
                    found = settle(h, near, 1) if near else []
                ok &= bool(found)
                if found:
                    h = dict(h, left=found[0][0], settled=found[0][1])
            s = NS[s, u]
        if ok:
            ended.append(h)
    if not ended:
        return dict(classes=cls, sizes=size, T=[None] * n, par2=[], s2=None, stopped=n)
    best = ended[0]
    T = list(best['T'])
    for h in ended[1:]:
        T = [a if a == b else None for a, b in zip(T, h['T'])]
    return dict(classes=cls, sizes=size, T=T, par2=best['par2'], s2=best['s2'], stopped=None)


def _turbo_pairs(h, t, U, Upk, G, good, cls, size, head, held, offers, settle):
    """Children of RSC2 walk h taking positions t and t+1 together, t's
    second parity punctured: info bits j, j2 whose pair parity
    U[j2] ^ U[j] ^ CARRY[state] is a pattern still counted."""
    remaining = size - h['used']
    reps = head[remaining > 0]
    first = reps if held[t] is None else reps[cls[reps] == cls[held[t]]]
    second = reps if held[t + 1] is None else reps[cls[reps] == cls[held[t + 1]]]
    if not len(first) or not len(second):
        return []
    carry = _pack(CARRY[h['s2']]) & G
    keys = [k for k, v in h['left'].items() if v > 0] + list(offers)
    wanted = np.unique(_hash(np.array([np.frombuffer(k, np.uint64) for k in keys])))
    x = _hash(Upk[first])[:, None] ^ _hash(Upk[second])[None, :] ^ _hash(carry)
    out = []
    for a, b in zip(*np.nonzero(np.isin(x, wanted))):
        j, j2 = int(first[a]), int(second[b])
        if cls[j] == cls[j2] and remaining[cls[j]] < 2:
            continue
        key = (Upk[j] ^ Upk[j2] ^ carry).tobytes()
        if h['left'][key] <= 0 and key not in offers:
            continue
        used = h['used'].copy()
        used[cls[j]] += 1
        used[cls[j2]] += 1
        s1 = np.where(good, NS[h['s2'], U[:, j].astype(int)], 0)
        s2 = np.where(good, NS[s1, U[:, j2].astype(int)], 0).astype(np.int8)
        skipped = _pack(U[:, j] ^ KAPPA[h['s2']]) & G
        for left, settled, opened in settle(h, key, 8):
            out.append(dict(s2=s2, used=used, T=h['T'] + [int(cls[j]), int(cls[j2])], left=left,
                            par2=h['par2'] + [skipped, np.frombuffer(key, np.uint64).copy()],
                            settled=settled, cost=h['cost'] + opened))
    return out


# --------------------------------------------------------------------------- #
# Placement

def predicted_patterns(U, good, states1, turbo, n, coded, *, layout=None):
    """Coded-position patterns across the good frames; unknown rows are masked off."""
    F = len(good)
    G = _pack(good)
    lay = layout or Layout.of(n, coded)
    C = np.zeros((lay.tail + 12,) + G.shape, np.uint64)
    K = np.zeros_like(C)
    s1 = np.zeros(F, np.int8)
    for t in range(n):
        C[lay.sys[t]], K[lay.sys[t]] = _pack(U[:, t]), G
        if lay.p1[t] >= 0:
            C[lay.p1[t]], K[lay.p1[t]] = _pack(U[:, t] ^ KAPPA[s1]), G
        s1 = np.where(good, NS[s1, U[:, t].astype(int)], 0)
    # Second parity only where every surviving walk agrees on the order: where
    # they differ, the best walk's pattern is one guess among several. A
    # parity after a punctured one needs both positions agreed.
    for t, p in enumerate(turbo['par2']):
        before = t > 0 and lay.p2[t - 1] < 0
        if lay.p2[t] >= 0 and turbo['T'][t] is not None and not (before and turbo['T'][t - 1] is None):
            C[lay.p2[t]], K[lay.p2[t]] = p, G
    tails = [(0, 1, s1)]
    if len(turbo['par2']) == n and None not in turbo['T']:
        tails.append((2, 3, turbo['s2']))
    for ts, tp, s in tails:
        s = s.astype(int).copy()
        for k in range(3):
            u = np.array([_term_u(int(x)) for x in s])
            C[lay.tail + 4 * k + ts], K[lay.tail + 4 * k + ts] = _pack(u.astype(bool)), G
            C[lay.tail + 4 * k + tp], K[lay.tail + 4 * k + tp] = _pack(PAR[s, u].astype(bool)), G
            s = NS[s, u]
    return C & G, K


def _components(match):
    """Connected components of a bipartite match matrix (coded x slot)."""
    rows, cols = match.shape
    seen_r, seen_c, out = np.zeros(rows, bool), np.zeros(cols, bool), []
    for r0 in range(rows):
        if seen_r[r0] or not match[r0].any():
            continue
        rs, cs, frontier = {r0}, set(), [('r', r0)]
        seen_r[r0] = True
        while frontier:
            side, x = frontier.pop()
            nxt = np.flatnonzero(match[x]) if side == 'r' else np.flatnonzero(match[:, x])
            for y in nxt:
                if side == 'r' and not seen_c[y]:
                    seen_c[y] = True
                    cs.add(int(y))
                    frontier.append(('c', y))
                elif side == 'c' and not seen_r[y]:
                    seen_r[y] = True
                    rs.add(int(y))
                    frontier.append(('r', y))
        out.append((sorted(rs), sorted(cs)))
    return out


def place(slots, C, K, good, geom, *, min_frames=6, tolerance=0.05):
    """Channel permutation (emitted -> coded) and allocations; exact, class or None."""
    V, M = slots.values, slots.mask
    G = _pack(good)
    need = max(min_frames, int(0.5 * good.sum()))
    readable = M & G
    supp = _pc(K[:, None, :] & readable[None, :, :])
    mism = _pc((C[:, None, :] ^ V[None, :, :]) & K[:, None, :] & readable[None, :, :])
    match = (supp >= need) & (mism <= (tolerance * supp).astype(int))
    keep = np.zeros(len(V), bool)
    allocation = []
    for k, cands in enumerate(slots.other['allocation_candidates']):
        mine = slots.column == k
        valid = cands if len(cands) == 1 else [
            a for a in cands if all(match[:, mine & (slots.candidate == a) & (slots.bit == b)].any()
                                    for b in range(3))]
        if len(valid) == 1:
            keep |= mine & (slots.candidate == valid[0])
            allocation.append(geom.first + valid[0])
        else:
            allocation.append(None)
    # A coded bit is placed only if no other emitted bit, under any reading of
    # its column, reads alike: a twin (second parity equal to a systematic bit
    # while RSC2 is still in state 0) or an unsettled column would otherwise
    # leave the wrong slot alone in its component.
    bit_id = 3 * slots.column + slots.bit
    anywhere = np.array([len(set(bit_id[row].tolist())) for row in match])
    match = match & keep[None, :]
    chan = [None] * geom.coded
    classes = []
    for rs, cs in _components(match):
        emitted = [3 * int(slots.column[c]) + int(slots.bit[c]) for c in cs]
        if len(rs) == len(cs) == 1:
            if emitted[0] < geom.coded and anywhere[rs[0]] == 1:
                chan[emitted[0]] = rs[0]
        elif len(rs) == len(cs) and match[np.ix_(rs, cs)].all():
            classes.append(dict(coded=rs, emitted=emitted))
    exact = [c for c in chan if c is not None]
    if len(exact) != len(set(exact)):
        raise AssertionError('placement assigned one coded bit twice')
    return chan, classes, allocation


def structural_twins(turbo, n, trials=96, *, coded=None):
    """Groups of coded positions that agree for every input under this turbo order."""
    from hfmodem.kestrel.coding.turbo import encode_punctured, encode_r13
    coded = coded or 3 * n + 12
    encode = encode_r13 if coded == 3 * n + 12 else lambda u, p: encode_punctured(u, p, coded)
    rng = np.random.default_rng(0)
    words = np.array([encode(rng.integers(0, 2, n), np.asarray(turbo)) for _ in range(trials)])
    groups = {}
    for c, column in enumerate(words.T):
        groups.setdefault(column.tobytes(), set()).add(c)
    return [g for g in groups.values() if len(g) > 1]


# --------------------------------------------------------------------------- #

def recover_record(rows, geom, pn, *, template=None, content=None, beam=8, min_frames=6, prior=None,
                   soft=False):
    """Every table of one record that the frames determine, with what stays open.

    `prior` is an earlier result for the record: its exact entries are held,
    their slots spent, and the walk searches only what it left open. An entry
    the frames read otherwise than the prior is left open. `soft` reads the
    frames through their tone energies (rate 1/3 only)."""
    if soft and geom.rate != 3:
        raise ValueError('soft steps read rate-1/3 records only')
    result = dict(bw=geom.bw, record=geom.record, frames=len(rows), status='UNRESOLVED')
    if len(rows) < min_frames:
        result['reason'] = 'too few frames'
        return result
    slots = index_slots(rows, geom, soft=soft)
    pn = np.asarray(pn[:geom.n], bool)
    # Soft reading keeps frames with weak symbols: some fail their CRC, and
    # their good frames' slots carry the odd wrong hard bit.
    share, tolerance = (0.5, 0.1) if soft else (0.9, 0.05)
    fixed = {}
    if prior is not None and 'chan' in prior:
        slots = restrict(slots, prior['other']['allocation'], geom.first)
        fixed = prior_slots(slots, prior['chan'])
    lay = geom.layout
    relabelled = beacon_like(slots, fixed, template, pn, lay) if template else np.zeros(slots.frames, bool)
    slots.session = slots.session & ~relabelled
    result['families'] = dict(session=int(slots.session.sum()), protocol=int((~slots.session).sum()),
                              relabelled=int(relabelled.sum()))
    result['other'] = {k: v for k, v in slots.other.items() if k != 'allocation_candidates'}
    result['other']['allocation'] = [geom.first + c[0] if len(c) == 1 else None
                                     for c in slots.other['allocation_candidates']]
    if slots.other['structure'] == 'free':
        result['reason'] = 'reference columns moved'
        return result
    info = None
    if content is not None and content.get('prefix'):
        # Text assigned per frame: the bits before the prefix are known
        # plaintext, and the walk reads only what follows it. Session frames
        # carry no heard text.
        protocol = ~slots.session
        U0 = np.zeros((slots.frames, content['prefix']), bool)
        known = np.zeros(slots.frames, bool)
        U0[protocol], known[protocol], spent, result['assignment'] = known_prefix(
            frame_subset(slots, protocol), content, pn)
        if known.sum() >= min_frames:
            # After the text, readings stay ambiguous for a few bits at a
            # time, until the zero byte or the next shared field settles them.
            walk = track_from(slots, geom.n, U0, known, content['prefix'], spent, template=template, pn=pn,
                              layout=lay,
                              beam=max(beam, 512), min_frames=min_frames, fixed=fixed)
            info, reason = choose_info(walk, pn, min_frames=min_frames, share=share) if walk['hypotheses'] \
                else (None, 'walk lost')
    if info is None:
        walk = track_info(slots, geom.n, template=template, pn=pn, content=content, beam=beam,
                          min_frames=min_frames, forward=False, fixed=fixed, layout=lay)
        info, reason = choose_info(walk, pn, min_frames=min_frames, share=share) if walk['hypotheses'] else (None, 'walk lost')
    if info is None:
        walk = track_info(slots, geom.n, template=template, pn=pn, content=content, beam=beam,
                          min_frames=min_frames, fixed=fixed, layout=lay)
    result['walk'] = dict(status=walk['status'], at=walk.get('at'), overflow=walk['overflow'],
                          openings=walk['openings'], survivors=len(walk['hypotheses']))
    info, reason = choose_info(walk, pn, min_frames=min_frames, share=share) if walk['hypotheses'] else (None, 'walk lost')
    if info is None:
        result['reason'] = reason
        return result
    good = info['good']
    if template:
        # A session frame that read every fixed beacon bit was a beacon all along.
        frame_bits = info['U'] ^ pn
        beacon = np.all([frame_bits[:, t] == v for t, v in template.items() if t < geom.n], axis=0)
        result['families']['beacon_content'] = int((beacon & good & slots.session).sum())
    contents = {np.packbits(row).tobytes() for row in info['U'][good]}
    result.update(crc_clean=int(good.sum()), distinct_contents=len(contents),
                  session_clean=int((good & slots.session).sum()))
    turbo = track_turbo(slots, info['U'], good, info['states'], layout=lay, tolerance=tolerance * 0.6, snap=soft,
                        prior=None if prior is None else prior.get('turbo'))
    members = {c: np.flatnonzero(turbo['classes'] == c).tolist() for c in set(turbo['T']) - {None}}
    T = [None] * geom.n
    turbo_classes = []
    for t, c in enumerate(turbo['T']):
        if c is not None and len(members[c]) == 1:
            T[t] = members[c][0]
        elif c is not None:
            turbo_classes.append(dict(position=t, info=members[c]))
    C, K = predicted_patterns(info['U'], good, info['states'], turbo, geom.n, geom.coded, layout=lay)
    chan, chan_classes, allocation = place(slots, C, K, good, geom, min_frames=min_frames, tolerance=tolerance)
    # Coded bits equal for every frame there could ever be (bit 0 and its
    # first parity; the first second parity and the bit it reads; the last
    # termination pairs) can sit in either slot of their pair: the decoder
    # sees the same thing. They are filled in, and said so.
    equivalent = []
    if None not in T:
        twins = structural_twins(T, geom.n, coded=geom.coded)
        for cls in list(chan_classes):
            if any(set(cls['coded']) <= g for g in twins):
                for e, c in zip(sorted(cls['emitted']), sorted(cls['coded'])):
                    chan[e] = c
                equivalent.append(cls)
                chan_classes.remove(cls)
    # A turbo position counts only once its second-parity bit has a slot; a
    # punctured one, once the parity after it does.
    placed = {c for c in chan if c is not None}
    check = np.where(lay.p2 >= 0, lay.p2, np.r_[lay.p2[1:], lay.tail + 3])
    T = [j if check[t] in placed else None for t, j in enumerate(T)]
    if prior is not None and 'chan' in prior:
        for cls in equivalent:
            # Either filling is right; the prior's choice stands.
            held = {e: prior['chan'][e] for e in cls['emitted'] if prior['chan'][e] is not None}
            if held and set(held.values()) <= set(cls['coded']):
                rest = iter(sorted(set(cls['coded']) - set(held.values())))
                for e in sorted(cls['emitted']):
                    chan[e] = held[e] if e in held else next(rest)
        chan, T, allocation, result['conflicts'] = _held_entries(prior, chan, T, allocation)
    result['other']['allocation'] = allocation
    result.update(chan=chan, chan_classes=chan_classes, chan_equivalent=equivalent, turbo=T,
                  turbo_classes=turbo_classes, turbo_stopped=turbo['stopped'])
    open_ = dict(chan=sum(c is None for c in chan), turbo=sum(t is None for t in T),
                 allocation=sum(a is None for a in allocation),
                 reference_bins=sum(b is None for b in slots.other['reference_bins']))
    result['open'] = open_
    result['status'] = 'COMPLETE' if not any(open_.values()) else 'PARTIAL'
    return result


def _held_entries(prior, chan, turbo, allocation):
    """Each table with the prior's exact entries kept where the frames left
    them open, and opened where the frames read them otherwise."""
    conflicts = 0
    out = []
    for new, old in ((chan, prior['chan']), (turbo, prior['turbo']), (allocation, prior['other']['allocation'])):
        merged = []
        for a, b in zip(new, old):
            if a is not None and b is not None and a != b:
                conflicts += 1
                merged.append(None)
            else:
                merged.append(a if a is not None else b)
        out.append(merged)
    # A coded position or info bit claimed twice is not exact in either place.
    for table in out[:2]:
        seen = Counter(x for x in table if x is not None)
        for i, x in enumerate(table):
            if x is not None and seen[x] > 1:
                table[i] = None
                conflicts += 1
    return (*out, conflicts)


def record_tables(result):
    """A COMPLETE result as bank (chan, turbo, other). Reference columns keep only
    their lit bin; the base/class split there is not identifiable and a
    generation-valid representative stands in."""
    geom = GEOMETRIES[(result['bw'], result['record'])]
    if result['status'] != 'COMPLETE':
        raise ValueError('only a complete record has tables')
    bases = np.zeros(geom.ncols, int)
    other = result['other']
    for col, alloc in zip(other['data_columns'], other['allocation']):
        base = geom.hop_base(col, alloc)
        if base is None:
            raise ValueError(f'column {col}: allocation {alloc} breaks the placement rule (structure="free")')
        bases[col] = base
    classes = []
    for col, ref_bin in zip(other['references'], other['reference_bins']):
        for cls in range(8):
            alloc = geom.first + (ref_bin - geom.first - geom.stride * cls) % geom.span
            base = geom.hop_base(col, alloc)
            if base is not None:
                bases[col] = base
                classes.append(cls)
                break
    chan = np.asarray(result['chan'])
    turbo = np.asarray(result['turbo'])
    return chan, turbo, tables_to_other(geom.bw, geom.record,
                                        dict(hop_bases=bases, reference_classes=classes))


def observation_rows(paths, geom):
    out = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('kind') != 'index':
                continue
            if geom.record == 14 and row.get('bw') == 'cq':
                out.append(row)
            elif row.get('bw') == geom.bw and row.get('record') == geom.record:
                out.append(row)
    return out


def recover(paths, pn=None, records=((500, 1), (500, 0), (500, 14)), contents=None, **options):
    """Each record's result by name; `pn` defaults to the bank in effect's whitener."""
    pn = whitener(512) if pn is None else pn
    results = {}
    for key in records:
        geom = GEOMETRIES[key]
        results[f'{key[0]}/r{key[1]:02d}'] = recover_record(
            observation_rows(paths, geom), geom, pn, template=TEMPLATES.get(key),
            content=(contents or {}).get(key), **options)
    return results
