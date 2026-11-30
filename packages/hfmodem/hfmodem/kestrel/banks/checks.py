# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Table estimation for a rate-1/3 record using weight-6 parity checks.

Each (13,15) constituent obeys p[t] ^ p[t-2] ^ p[t-3] = u[t] ^ u[t-1] ^ u[t-3]:
three systematic and three parity bits XOR to zero in every codeword. After
the channel permutation they are six slots whose bits XOR to one constant in
every frame heard. A 3+3 collision search (the native ``fit.checks``) proposes
such sets over frames XORed with a reference frame, which cancels any constant
mask on the codeword: a cell flip, a constant header. A whitener applied
before encoding is itself a codeword and cancels in every check regardless.
Every proposal is then tested on all frames, and accepted only under the
bound in :func:`tolerance`.

The accepted checks of one constituent lie along its trellis (Cluzeau,
Finiasz and Tillich; assembled as Tixier does): laying them out orders that
constituent's systematic and parity slots. The systematic slots the two
constituents share give the turbo order, and the frame CRC tells which
constituent reads the frame in order.

Slots that read alike in every frame (bit 0 and its first parity, the last
termination pair) form one class. They are filled either way and listed as
equivalent. Whatever the checks do not pin stays open.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import combinations, permutations, product
import math

import numpy as np

from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.coding.turbo import decode_r13, encode_r13

from . import fit
from .bank import layouts
from .plaintext import Geometry, Slots, index_slots

# The weight-6 checks of one (13,15) constituent, as (systematic, parity) lags
# back from the step they close: g_ff = 1+D+D^3 against g_fb = 1+D^2+D^3, and
# its sum over three consecutive steps, (1+D+D^2) times the same.
SHAPES = {'a': ((0, 1, 3), (0, 2, 3)), 'b': ((0, 4, 5), (0, 1, 5))}
FALSE_CHECKS = 1e-3                        # expected false checks accepted, at most
MISSED = 1e-3                              # chance a typical check is never proposed
INSUFFICIENT = 'insufficient frames'


# --------------------------------------------------------------------------- #
# Frames

def _unpack(values, frames):
    """(slots, words) packed rows -> (slots, frames) bool."""
    return np.unpackbits(np.ascontiguousarray(values).view(np.uint8), axis=-1,
                         bitorder='little')[:, :frames].astype(bool)


def differenced(slots, ref):
    """Every frame XOR frame `ref`, which is dropped: any constant mask on the codeword cancels."""
    bits, mask = _unpack(slots.values, slots.frames), _unpack(slots.mask, slots.frames)
    keep = np.arange(slots.frames) != ref
    return replace(slots, values=fit._pack_rows((bits ^ bits[:, [ref]])[:, keep]),
                   mask=fit._pack_rows((mask & mask[:, [ref]])[:, keep]),
                   frames=slots.frames - 1, session=slots.session[keep])


def bit_slots(bits, cell):
    """Hard decisions, (frames, coded) in emitted order, as slots of `cell`-bit cells."""
    bits = np.asarray(bits, bool)
    frames, width = bits.shape
    if width % cell:
        raise ValueError(f'{width} bits do not fill {cell}-bit cells')
    e = np.arange(width)
    return Slots(fit._pack_rows(bits.T), fit._pack_rows(np.ones_like(bits.T)), e // cell,
                 np.zeros(width, int), e % cell, frames, dict(cell=cell), np.ones(frames, bool))


def index_geometry(bw, record):
    """The layout of a rate-1/3 index record at any bandwidth."""
    l = layouts()[bw][record]
    if l.kind != 'fsk' or l.n != 3 * l.k + 12:
        raise ValueError(f'{bw}/r{record:02d} is not a rate-1/3 index record')
    return Geometry(bw, record)


def _minority(rows, frames):
    """Frames that disagree with the majority value of each packed row."""
    ones = np.bitwise_count(rows).sum(-1, dtype=np.int64)
    return np.minimum(ones, frames - ones)


def _gf2_rank(columns):
    pivots = {}
    for v in columns:
        while v:
            top = v.bit_length() - 1
            if top not in pivots:
                pivots[top] = v
                break
            v ^= pivots[top]
    return len(pivots)


def _distinct_frames(bits):
    """Frames that are not near-copies of an earlier one: a repeated frame adds no evidence."""
    width = len(bits)
    keep = []
    for f in range(bits.shape[1]):
        if all(np.count_nonzero(bits[:, f] ^ bits[:, g]) > width // 8 for g in keep):
            keep.append(f)
    return np.array(keep, int)


# --------------------------------------------------------------------------- #
# The check search

def _log2_false(width, frames, tol):
    """log2 of the expected false checks: C(width, 6) six-slot sets, each a
    uniform bit per frame, any of them reading one value in all but `tol` frames."""
    tail = sum(math.comb(frames, j) for j in range(tol + 1))
    return math.log2(math.comb(width, 6)) + 1 + math.log2(tail) - frames


def tolerance(width, frames):
    """The most disagreeing frames a check may show, keeping the expected number
    of false checks among C(width, 6) below FALSE_CHECKS; None if even a check
    exact in every frame is not enough (57 varied frames at 612 slots).
    The bound holds for frames whose information bits vary independently, as
    session traffic and compressed payloads do. A frame that repeats another
    adds nothing and is counted once; frames that span few dimensions count
    as that many."""
    limit = math.log2(FALSE_CHECKS)
    if width < 6 or frames < 1 or _log2_false(width, frames, 0) >= limit:
        return None
    tol = 0
    while 2 * (tol + 1) < frames and _log2_false(width, frames, tol + 1) < limit:
        tol += 1
    return tol


def _exclusion(slots):
    """Pairs that read one column under two allocations may not share a check."""
    col, cand = slots.column, slots.candidate
    exclude = (col[:, None] == col[None, :]) & (cand[:, None] != cand[None, :])
    return exclude if exclude.any() else None


def _correct(bits, found, majority, *, rounds=12):
    """Flip, frame by frame, the bits most accepted checks contradict, while
    any do: frames for the next proposal pass, never for acceptance."""
    width = len(bits)
    incidence = np.zeros((len(found), width), np.int32)
    np.put_along_axis(incidence, found, 1, axis=1)
    degree = incidence.sum(0)[:, None]
    work = bits.copy()
    for _ in range(rounds):
        wrong = (np.bitwise_xor.reduce(work[found], axis=1) ^ majority[:, None]).astype(np.int32)
        if not wrong.any():
            break
        votes = incidence.T @ wrong
        flip = (2 * votes > degree) & (votes == votes.max(0))
        if not flip.any():
            break
        work ^= flip
    wrong = np.bitwise_xor.reduce(work[found], axis=1) ^ majority[:, None]
    return work, wrong.sum(0)


class _TooAlike(Exception):
    pass


def find_checks(slots, *, threads=1, memory=1 << 30, seed=0, rounds=96, patience=2):
    """Every weight-6 check the frames establish, by slot index; a dict with
    'status' ('FOUND' or INSUFFICIENT), 'checks' (n, 6), their disagreeing
    frames and majority values, the frames used, the tolerance and the bound.

    Each round proposes checks twice, over frames corrected by the checks
    accepted so far: once over a random subset, differenced against a random
    reference and sized so chance survivors number about 2**16, and once over
    every frame the correction left consistent. Either way a proposal is
    accepted only on every distinct frame as read, with at most `tolerance`
    disagreeing. The search stops after `patience` rounds that add nothing
    (four times as many while a slot is in no check), once enough rounds have
    passed that a check disagreeing as often as the typical one would have
    survived some random subset (all but MISSED), or after `rounds`."""
    if fit.backend is None:
        raise fit.NativeUnavailable('the weight-6 check search')
    raw = _unpack(slots.values, slots.frames)
    frames = _distinct_frames(raw)
    bits = raw[:, frames]
    m = len(frames)
    rank = _gf2_rank(int.from_bytes(np.packbits(c).tobytes(), 'big')
                     for c in (bits[:, 1:] ^ bits[:, :1]).T) + 1 if m else 0
    width = len(bits)
    report = dict(frames=m, used=frames, rank=rank, slots=width, rounds=0)
    tol = tolerance(width, min(m, rank))
    if tol is None:
        return dict(report, status=INSUFFICIENT, checks=np.zeros((0, 6), int),
                    reason=f'{min(m, rank)} varied frames cannot hold the false checks among '
                           f'C({width}, 6) below {FALSE_CHECKS}')
    packed = fit._pack_rows(bits)
    # A slot that reads one value in nearly every frame carries no evidence,
    # and six of them would pass as a check.
    still = _minority(packed, m) <= tol
    active = np.flatnonzero(~still)
    exclude = _exclusion(slots)
    if exclude is not None:
        exclude = exclude[np.ix_(active, active)]
    rng = np.random.default_rng(seed)
    subset = int(np.clip(math.ceil(math.log2(math.comb(len(active), 6))) - 16, 8, m - 1))
    accepted = {}

    def propose(source, columns, ref):
        work = source[np.ix_(active, columns)] ^ source[active][:, [ref]]
        try:
            hits = fit.checks(fit._pack_rows(work), len(columns), exclude, threads=threads, memory=memory)
        except ValueError as error:
            if 'more than' in str(error):
                raise _TooAlike(str(error)) from None
            raise
        hits = active[hits]
        rows = np.bitwise_xor.reduce(packed[hits], axis=1)
        wrong, ones = _minority(rows, m), np.bitwise_count(rows).sum(-1)
        added = 0
        for h, w, o in zip(map(tuple, hits.tolist()), wrong, ones):
            if w <= tol and h not in accepted:
                accepted[h] = (int(w), int(2 * o > m))
                added += 1
        return added

    source, quiet, pool, needed, bare = bits, 0, np.arange(m), 1, active
    try:
        for round_ in range(rounds):
            ref, *drawn = rng.choice(pool, subset + 1, replace=False)
            added = propose(source, np.sort(drawn), int(ref))
            if accepted:
                # Proposals come from frames corrected by the checks so far;
                # acceptance stays on the frames as read.
                found = np.array(list(accepted))
                majority = np.array([b for _, b in accepted.values()], bool)
                source, wrong = _correct(bits, found, majority)
                order = np.argsort(wrong, kind='stable')
                use = order[:max(subset + 1, int((wrong == 0).sum()))][:fit.MAX_FRAMES]
                added += propose(source, np.sort(use[1:]), int(use[0]))
                # A slot in no check yet is never corrected. A misread symbol
                # mostly shows in the bits beside it, so random subsets keep
                # off the frames where those were corrected.
                bare = np.setdiff1d(active, found)
                touched = (source != bits)[np.isin(slots.column, slots.column[bare])].any(0)
                pool = np.flatnonzero(~touched) if (~touched).sum() > subset else np.arange(m)
                # A random pass finds a check only if none of its frames disagree.
                rate = _minority(np.bitwise_xor.reduce(fit._pack_rows(source)[found], axis=1), m).mean() / m
                survive = (1 - rate) ** (subset + 1)
                needed = 1 if survive >= 1 else math.ceil(math.log(MISSED) / math.log1p(-survive))
            report['rounds'] = round_ + 1
            quiet = 0 if added else quiet + 1
            # A slot in no check holds the search longer, not past what the
            # frames give.
            if accepted and quiet >= patience * (4 if len(bare) else 1) and round_ + 1 >= needed:
                break
    except _TooAlike as error:
        return dict(report, status=INSUFFICIENT, checks=np.zeros((0, 6), int),
                    reason=f'the frames do not separate the slots: {error}')
    found = sorted(accepted)
    return dict(report, status='FOUND', tolerance=tol,
                log2_false=_log2_false(width, min(m, rank), tol), set_aside=np.flatnonzero(still).tolist(),
                checks=np.array(found, int).reshape(-1, 6),
                disagree=np.array([accepted[h][0] for h in found], int),
                majority=np.array([accepted[h][1] for h in found], int),
                classes=_classes(packed, m, tol))


def _classes(packed, frames, tol):
    """Slots whose rows agree (or disagree) in all but `tol` frames share a class id."""
    width = len(packed)
    parent = list(range(width))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(width):
        near = np.flatnonzero(_minority(packed[a + 1:] ^ packed[a], frames) <= tol) + a + 1
        for b in near:
            parent[root(int(b))] = root(a)
    roots = [root(a) for a in range(width)]
    ids = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


# --------------------------------------------------------------------------- #
# Assembly: the checks of each constituent laid along its trellis

class _Conflict(Exception):
    pass


def _roles(key):
    shape, tau = key
    u, p = SHAPES[shape]
    return [('u', tau - a) for a in u] + [('p', tau - a) for a in p]


def _keys(role):
    """Every check key whose roles include `role`."""
    kind, t = role
    return [(shape, t + a) for shape, lags in SHAPES.items() for a in lags[kind == 'p']]


class _Chain:
    """One constituent: role (kind, t) -> slot class, and check key (shape, tau)
    -> check id.

    A check is matched to a key only when it is the one unused check holding
    the key's known roles; a role is filled when every matched check holding
    it leaves the same single class. Matching needs a parity role or three
    roles known, since two systematic slots can share a check of the other
    constituent."""

    def __init__(self, checks, containing, size, taken):
        self.checks, self.containing, self.size, self.taken = checks, containing, size, taken
        self.role, self.load, self.match, self.owner = {}, Counter(), {}, {}

    def assign(self, r, c):
        if self.load[c] >= self.size[c]:
            raise _Conflict
        self.role[r] = c
        self.load[c] += 1

    def left(self, key):
        rest = Counter(self.checks[self.match[key]])
        rest.subtract(self.role[r] for r in _roles(key) if r in self.role)
        if min(rest.values(), default=0) < 0:
            raise _Conflict
        return +rest

    def seed(self, check, key, labels):
        for r, c in zip(_roles(key), labels):
            self.assign(r, c)
        self.match[key], self.owner[check] = check, key
        self.grow()
        return self

    def grow(self):
        while self._match() | self._resolve():
            pass

    def _match(self):
        progress = False
        frontier = {key for r in self.role for key in _keys(r)} - self.match.keys()
        for key in sorted(frontier):
            known = [r for r in _roles(key) if r in self.role]
            if len(known) < 3 and not (len(known) == 2 and any(k == 'p' for k, _ in known)):
                continue
            need = Counter(self.role[r] for r in known)
            ids = set.intersection(*(self.containing[c] for c in need)) - self.owner.keys() - self.taken
            fits = [i for i in ids if self._fits(i, need)]
            if len(fits) == 1:
                self.match[key], self.owner[fits[0]] = fits[0], key
                progress = True
        return progress

    def _fits(self, i, need):
        have = Counter(self.checks[i])
        if any(have[c] < m for c, m in need.items()):
            return False
        return all(self.load[c] + m <= self.size[c] for c, m in (have - need).items())

    def _resolve(self):
        progress = False
        for key in list(self.match):
            for r in _roles(key):
                if r in self.role:
                    continue
                domain = None
                for other in _keys(r):
                    if other in self.match:
                        here = set(self.left(other))
                        domain = here if domain is None else domain & here
                domain = {c for c in domain if self.load[c] < self.size[c]}
                if not domain:
                    raise _Conflict
                if len(domain) == 1:
                    self.assign(r, domain.pop())
                    progress = True
        return progress

def _aligned(x, y):
    """`y` in the frame of `x`, read whichever way agrees with `x` on more roles."""
    where = {(k, c): t for (k, t), c in x.items()}
    best = {}
    for z in (y, _mirror(y)):
        shifts = Counter(where[(k, c)] - t for (k, t), c in z.items() if (k, c) in where)
        if shifts:
            o = shifts.most_common(1)[0][0]
            moved = {(k, t + o): c for (k, t), c in z.items()}
            if sum(x.get(r) == c for r, c in moved.items()) > sum(x.get(r) == c for r, c in best.items()):
                best = moved
    return best


def _family(checks, containing, size, taken, seed):
    """The chain grown from `seed` under every labelling of its six slots, as
    (roles, checks used). The largest chains must be one chain, read either
    way: they may differ only in a few roles, at a trellis end, where those
    stay unlabelled. None otherwise."""
    best, chains = 0, []
    for shape, labels in product(SHAPES, set(permutations(checks[seed]))):
        try:
            chain = _Chain(checks, containing, size, taken).seed(seed, (shape, 0), labels)
        except _Conflict:
            continue
        if len(chain.match) > best:
            best, chains = len(chain.match), [chain]
        elif len(chain.match) == best:
            chains.append(chain)
    if not chains:
        return None
    roles = chains[0].role
    for other in chains[1:]:
        moved = _aligned(chains[0].role, other.role)
        agree = {r for r, c in moved.items() if roles.get(r) == c}
        if len(agree) < 0.9 * len(other.role):
            return None
        roles = {r: roles[r] for r in agree}
    return roles, set(chains[0].owner)


def _composite(check, cls, packed, frames, tol):
    """A check that splits into two smaller relations is a sum of two, and
    would put slots where no single trellis step does. A pair of slots that read
    alike is the one split a trellis step may hold (bit 0 and its parity)."""
    def pairs_only(part):
        return all(v % 2 == 0 for v in Counter(int(cls[s]) for s in part).values())
    for size in (2, 3, 4):
        for sub in combinations(range(6), size):
            part = [check[i] for i in sub]
            rest = [check[i] for i in range(6) if i not in sub]
            if pairs_only(part) or pairs_only(rest):
                continue
            if _minority(np.bitwise_xor.reduce(packed[part], axis=0)[None], frames)[0] <= tol:
                return True
    return False


def _mirror(roles):
    """A chain read backwards with systematic and parity exchanged. 13 and 15
    are reverses of each other, so its checks alone cannot tell it from the
    chain itself."""
    return {('p' if k == 'u' else 'u', -t): c for (k, t), c in roles.items()}


def _end_keys(n):
    """Every check key of a terminated constituent with the roles inside its
    trellis. Before step 0 and after the tail the encoder rests in state zero
    with zero input, so a key reaching past an end is still a relation over the
    roles it keeps: these are the low-weight checks at the ends."""
    out = []
    for shape, (u, p) in SHAPES.items():
        for tau in range(n + 3 + max(u + p)):
            roles = [(k, t) for k, t in _roles((shape, tau)) if 0 <= t <= n + 2]
            if len(roles) >= 2:
                out.append(roles)
    return out


class _Fill:
    """Roles of one anchored constituent completed from the frames: a check key
    with all its roles known must hold; one with one or two unknown must be
    completed by available classes, and a role takes a class when every such
    key leaves it only that one. Class capacity counts coded positions: a
    systematic slot is one position however many constituents read it."""

    def __init__(self, rows, frames, tol, size, n):
        self.rows, self.frames, self.tol, self.n = rows, frames, tol, n
        self.size = np.array([size.get(c, 0) for c in range(len(rows))])
        self.keys = _end_keys(n)

    def holds(self, target):
        return _minority(target[None], self.frames)[0] <= self.tol

    def _uses(self, mine, theirs):
        sys_ = [np.zeros(len(self.rows), int) for _ in range(2)]
        other = np.zeros(len(self.rows), int)
        for side, roles in enumerate((mine, theirs)):
            for (k, t), c in roles.items():
                if k == 'u' and t < self.n:
                    sys_[side][c] += 1
                else:
                    other[c] += 1
        return sys_[0], sys_[1], other

    def _room(self, kind, t, mine, theirs):
        """Classes a role may still take, as a mask."""
        mine_sys, their_sys, other = self._uses(mine, theirs)
        if kind == 'u' and t < self.n:
            return np.maximum(mine_sys + 1, their_sys) + other <= self.size
        return np.maximum(mine_sys, their_sys) + other + 1 <= self.size

    def _complete(self, target, unknown, mine, theirs, *, alone=False):
        """Classes completing a relation over one or two unknown roles. `alone`
        allows a class once in this constituent: a pair that read alike fills
        two roles of one step only at a trellis end."""
        rooms = [self._room(k, t, mine, theirs) for k, t in unknown]
        if alone:
            used = np.zeros(len(self.rows), bool)
            used[list(set(mine.values()))] = True
            rooms = [room & ~used for room in rooms]
        rooms = [np.flatnonzero(room) for room in rooms]
        if len(unknown) == 1:
            hit = _minority(self.rows[rooms[0]] ^ target, self.frames) <= self.tol
            return [(int(c),) for c in rooms[0][hit]]
        a, b = rooms
        mixed = (self.rows[a] ^ target)[:, None, :] ^ self.rows[b][None, :, :]
        ones = np.bitwise_count(mixed).sum(-1)
        hit = np.minimum(ones, self.frames - ones) <= self.tol
        return [(int(a[i]), int(b[j])) for i, j in zip(*np.nonzero(hit))
                if a[i] != b[j] or (self.size[a[i]] >= 2 and not alone)]

    def run(self, mine, theirs, *, anchored=True):
        """Complete `mine` against the other constituent `theirs`.

        Each key with at most two roles free (unknown, with no narrower
        candidates yet) is completed over the frames, the narrower roles tried
        in turn; every role keeps the classes some completion of every such key
        gives it, and takes the last one left. Anchored, the end keys apply and
        a key nothing completes is a contradiction. Not anchored, only full keys
        around the roles known apply, and a class fills one role at most."""
        mine, domain, verified = dict(mine), {}, set()
        while True:
            progress = False
            for roles in self.keys if anchored else _full_keys(mine):
                unknown = [r for r in roles if r not in mine]
                if len(unknown) == len(roles):
                    continue
                target = np.bitwise_xor.reduce([self.rows[mine[r]] for r in roles if r in mine], axis=0)
                if not unknown:
                    if tuple(roles) not in verified:
                        if not self.holds(target):
                            raise _Conflict
                        verified.add(tuple(roles))
                    continue
                narrow = [r for r in unknown if len(domain.get(r, ())) == 2]
                wide = [r for r in unknown if r not in narrow]
                if len(wide) > 2:
                    continue
                options = []
                for pick in product(*(sorted(domain[r]) for r in narrow)):
                    rest = np.bitwise_xor.reduce([target, *(self.rows[c] for c in pick)], axis=0)
                    found = (self._complete(rest, wide, mine, theirs, alone=not anchored) if wide
                             else [()] if self.holds(rest) else [])
                    options += [pick + o for o in found]
                if not options:
                    if anchored:
                        raise _Conflict
                    continue
                for i, r in enumerate(narrow + wide):
                    allowed = {o[i] for o in options}
                    narrowed = allowed if r not in domain else domain[r] & allowed
                    if not narrowed:
                        if anchored:
                            raise _Conflict
                        continue
                    if narrowed != domain.get(r):
                        domain[r] = narrowed
                        progress = True
            for r, allowed in list(domain.items()):
                if len(allowed) == 1 and r not in mine:
                    c = next(iter(allowed))
                    if not self._room(*r, mine, theirs)[c]:
                        if anchored:
                            raise _Conflict
                        continue
                    mine[r] = c
                    progress = True
            if not progress:
                return mine

    def ends(self, mine, theirs, limit=64):
        """Every completion of the steps missing at each end, found step by step
        outward from the steps known: each step's two roles take a pair of
        classes completing every key they close, and the end keys must hold.
        At most `limit` completions; an empty list if a step is missing
        between known ones or none completes."""
        known = sorted(t for t in range(self.n + 3) if ('u', t) in mine and ('p', t) in mine)
        if not known or known[-1] - known[0] + 1 != len(known):
            return []
        steps = list(range(known[0] - 1, -1, -1)) + list(range(known[-1] + 1, self.n + 3))
        out = []

        def search(mine, i):
            if len(out) >= limit:
                return
            if i == len(steps):
                if all(self.holds(np.bitwise_xor.reduce([self.rows[mine[r]] for r in roles], axis=0))
                       for roles in self.keys):
                    out.append(dict(mine))
                return
            t = steps[i]
            pair = [('u', t), ('p', t)]
            options = None
            for roles in self.keys:
                if not set(pair) & set(roles) or any(r not in mine for r in roles if r not in pair):
                    continue
                unknown = [r for r in roles if r not in mine]
                target = (np.bitwise_xor.reduce([self.rows[mine[r]] for r in roles if r in mine], axis=0)
                          if len(unknown) < len(roles) else np.zeros_like(self.rows[0]))
                found = self._complete(target, unknown, mine, theirs)
                here = {tuple(dict(zip(unknown, o)).get(r) for r in pair) for o in found}
                options = here if options is None else {
                    o for o in options for h in here if all(x is None or x == y for x, y in zip(h, o))}
            for cu, cp in sorted(o for o in options or () if None not in o):
                trial = dict(mine)
                for r, c in ((pair[0], cu), (pair[1], cp)):
                    if not self._room(*r, trial, theirs)[c]:
                        break
                    trial[r] = c
                else:
                    search(trial, i + 1)

        search(dict(mine), 0)
        return out

    def confirmed(self, roles):
        """The roles every full key holding them confirms on the frames, over the
        longest run of steps whose two roles both are. Near a trellis end the
        full keys run past it, so the ends are left to the anchored fill."""
        def holds(key):
            rs = _roles(key)
            return all(r in roles for r in rs) and self.holds(
                np.bitwise_xor.reduce([self.rows[roles[r]] for r in rs], axis=0))
        ok = {r for r in roles if all(holds(key) for key in _keys(r))}
        best, run = [], []
        for t in sorted({t for _, t in ok}):
            if ('u', t) in ok and ('p', t) in ok:
                run = run + [t] if run and t == run[-1] + 1 else [t]
                best = max(best, run, key=len)
        return {r: c for r, c in roles.items() if r[1] in set(best)}


def _full_keys(roles):
    ts = [t for _, t in roles]
    return [_roles((shape, tau)) for shape in SHAPES for tau in range(min(ts) - 1, max(ts) + 7)]


def _anchored(fill, roles, theirs, n):
    """The constituent at the one offset whose trellis ends some search
    completes; roles on which the completions differ stay open. None if no
    offset, or more than one, completes."""
    ts = [t for _, t in roles]
    results = []
    for o in range(-min(ts), n + 3 - max(ts)):
        try:
            mine = fill.run({(k, t + o): c for (k, t), c in roles.items()}, theirs)
        except _Conflict:
            continue
        if found := fill.ends(mine, theirs):
            results.append(found)
    if len(results) != 1:
        return None
    first, *rest = results[0]
    return {r: c for r, c in first.items() if all(other.get(r) == c for other in rest)}


def _coded(order, kind, t, n):
    """Coded position of a role of constituent `order` (0 or 1); None for the
    second constituent's systematic inputs, which are the first's."""
    if t >= n:
        return 3 * n + 4 * (t - n) + 2 * order + (kind == 'p')
    if order and kind == 'u':
        return None
    return 3 * t + (1 + order if kind == 'p' else 0)


def _tables(first, second, members, n):
    """chan/turbo with classes, from two anchored constituents."""
    coded = 3 * n + 12
    positions = {c: [] for c in members}
    for order, roles in enumerate((first, second)):
        for (k, t), c in roles.items():
            p = _coded(order, k, t, n)
            if p is not None:
                positions[c].append(p)
    chan, equivalent, classes = {}, [], []
    for c, ps in positions.items():
        ps = sorted(set(ps))
        if len(ps) > len(members[c]):
            raise _Conflict
        if len(ps) == len(members[c]):
            for e, p in zip(sorted(members[c]), ps):
                chan[e] = p
            if len(ps) > 1:
                equivalent.append(dict(coded=ps, emitted=sorted(members[c])))
    # The channel order is a bijection: slots no check placed fill the
    # positions no check reached. One slot left, or one class of slots that
    # read alike, is placed; anything more stays one open class.
    free_p = sorted(set(range(coded)) - set(chan.values()))
    free_e = sorted(e for c, es in members.items() for e in es if e not in chan)
    if free_p and len(free_p) == len(free_e):
        owners = {c for c, es in members.items() if set(es) & set(free_e)}
        if len(owners) == 1:
            for e, p in zip(free_e, free_p):
                chan[e] = p
            if len(free_e) > 1:
                equivalent.append(dict(coded=free_p, emitted=free_e))
            free_p = free_e = []
    if free_p or free_e:
        classes.append(dict(coded=free_p, emitted=free_e))
    sys_of = {}
    for e, p in chan.items():
        if p < 3 * n and p % 3 == 0:
            sys_of[e] = p // 3
    by_class = {c: next((sys_of[e] for e in es if e in sys_of), None) for c, es in members.items()}
    turbo = [None] * n
    for (k, t), c in second.items():
        if k == 'u' and t < n:
            turbo[t] = by_class[c]
    return chan, turbo, equivalent, classes


def _crc_rows(bits):
    """CRC-16/GENIBUS over a `bits`-bit frame, linear part: each row a parity
    that every difference of two valid frames meets."""
    nbytes = bits // 8
    zero = crc16_genibus(bytes(nbytes - 2))
    rows = [0] * 16
    for j in range(bits - 16):
        body = bytearray(nbytes - 2)
        body[j // 8] = 0x80 >> (j % 8)
        d = crc16_genibus(bytes(body)) ^ zero
        for r in range(16):
            if d >> (15 - r) & 1:
                rows[r] |= 1 << j
    for r in range(16):
        rows[r] |= 1 << (bits - 16 + r)
    return rows


def _eliminate(rows, unknown):
    """Combinations of `rows` free of the `unknown` positions."""
    rows = list(rows)
    for j in unknown:
        pivot = next((r for r in rows if r >> j & 1), None)
        if pivot is None:
            continue
        rows.remove(pivot)
        rows = [r ^ pivot if r >> j & 1 else r for r in rows]
    return [r for r in rows if r]


def _as_int(bits):
    """Bit j of the result is bits[j]."""
    return int.from_bytes(np.packbits(np.asarray(bits, bool), bitorder='little').tobytes(), 'little')


def _pairs(frames, count=16):
    return [(i, i + 1) for i in range(0, min(frames - 1, 2 * count), 2)]


def _decoded(chan, turbo, raw, n, i, j):
    """Frames i and j differenced and decoded under the placed tables: the
    difference of their information bits, and of their coded slots as read."""
    emitted = np.array(sorted(chan))
    delta = raw[emitted, i] ^ raw[emitted, j]
    llr = np.zeros(3 * n + 12)
    llr[[chan[e] for e in emitted]] = 4.0 * (1 - 2 * delta.astype(int))
    return np.asarray(decode_r13(llr, n, np.asarray(turbo), iters=8), bool), emitted, delta


def _crc_passes(rows, bits):
    value = _as_int(bits)
    return all(bin(r & value).count('1') % 2 == 0 for r in rows)


def _orientation(hypotheses, raw, n, frame_bits):
    """The hypothesis under which differenced frames pass the frame CRC, and how
    many pairs passed under each; None unless exactly one passes in at least
    two pairs, the other in none, and chance could not explain it. Complete
    tables decode each pair; partial ones read the systematic slots, with the
    CRC parities that touch an unread bit eliminated."""
    rows = _crc_rows(frame_bits)
    pairs = _pairs(raw.shape[1])
    passed, usable = [], []
    for chan, turbo in hypotheses:
        if len(chan) == 3 * n + 12 and None not in turbo:
            usable.append(16)
            passed.append(sum(_crc_passes(rows, _decoded(chan, turbo, raw, n, i, j)[0][:frame_bits])
                              for i, j in pairs))
            continue
        slot_of = {p // 3: e for e, p in chan.items() if p < 3 * frame_bits and p % 3 == 0}
        kept = _eliminate(rows, [t for t in range(frame_bits) if t not in slot_of])
        usable.append(len(kept))
        order = sorted(slot_of)
        count = 0
        for i, j in pairs:
            read = np.zeros(frame_bits, bool)
            read[order] = raw[[slot_of[t] for t in order], i] ^ raw[[slot_of[t] for t in order], j]
            count += bool(kept) and _crc_passes(kept, read)
        passed.append(count)
    for h in range(2):
        if (passed[h] >= 2 and passed[1 - h] == 0 and usable[1 - h]
                and math.comb(len(pairs), 2) * 2.0 ** (-2 * usable[1 - h]) < FALSE_CHECKS):
            return h, passed
    return None, passed


def _reproduces(chan, turbo, raw, n, frame_bits):
    """Complete tables re-encode every pair the CRC passes into the slots as
    read, but for scattered misreads: a slot placed wrongly disagrees in about
    half the pairs, one placed rightly in a quarter at most. False if fewer than
    eight pairs pass."""
    rows = _crc_rows(frame_bits)
    wrong, used = np.zeros(raw.shape[0], int), 0
    for i, j in _pairs(raw.shape[1], 64):
        bits, emitted, delta = _decoded(chan, turbo, raw, n, i, j)
        if _crc_passes(rows, bits[:frame_bits]):
            coded = encode_r13(bits.astype(int), np.asarray(turbo)).astype(bool)
            wrong[emitted] += coded[[chan[e] for e in emitted]] != delta
            used += 1
    return used >= 8 and bool((4 * wrong <= used).all())


def assemble(slots, found, n, *, frame_bits=None):
    """chan (emitted slot -> coded position, None open), turbo, and the classes
    left, from the checks :func:`find_checks` accepted. Emitted slot e is
    bit `bit` of column `column`, e = width*column + bit; columns read under
    more than one allocation stay open."""
    frame_bits = n if frame_bits is None else frame_bits
    coded = 3 * n + 12
    out = dict(chan=[None] * coded, chan_classes=[], chan_equivalent=[], turbo=[None] * n,
               turbo_classes=[], checks=dict(accepted=len(found['checks'])))
    readings = Counter(zip(slots.column.tolist(), slots.candidate.tolist()))
    per_column = Counter(c for c, _ in readings)
    settled = np.array([per_column[c] == 1 for c in slots.column])
    width = int(slots.bit.max()) + 1
    emitted = np.where(settled, width * slots.column + slots.bit, -1)
    raw = _unpack(slots.values, slots.frames)[:, found['used']]
    frames = raw.shape[1]
    packed = fit._pack_rows(raw)
    tol, cls = found['tolerance'], found['classes']
    pure = [h for h in found['checks'].tolist()
            if settled[h].all() and not _composite(h, cls, packed, frames, tol)]
    members, rep = {}, {}
    for s in np.flatnonzero(settled):
        members.setdefault(int(cls[s]), []).append(int(emitted[s]))
        rep.setdefault(int(cls[s]), s)
    size = {c: len(es) for c, es in members.items()}
    # Slots that read alike sit at the trellis ends, where checks also form
    # from a pair of them and a low-weight end relation: the chains grow over
    # the rest, and the ends are completed from the frames once anchored.
    checks = sorted({tuple(sorted(int(cls[s]) for s in h)) for h in pure
                     if all(size[int(cls[s])] == 1 for s in h)})
    out['checks']['chain'] = len(checks)
    containing = {}
    for i, h in enumerate(checks):
        for c in h:
            containing.setdefault(c, set()).add(i)
    # Seed from checks most of whose neighbours share two classes: interior steps.
    def interior(i):
        return sum(len(set(checks[i]) & set(checks[j])) == 2
                   for c in checks[i] for j in containing[c] if j != i)
    order = sorted(range(len(checks)), key=lambda i: (-interior(i), i))
    # A gap in the checks splits a constituent into fragments; the largest
    # pairs with the fragment of the other constituent that shares the most
    # systematic slots, and the frames rejoin the rest below.
    fragments, taken = [], set()
    for tries, i in enumerate(i for i in order if i not in taken):
        if tries == 32:
            break
        grown = _family(checks, containing, size, set(taken), i)
        if grown is None or len(grown[1]) < n // 8:
            taken.add(i)
            continue
        fragments.append(grown[0])
        taken |= grown[1]
    out['checks']['placed'] = len(taken)
    fragments.sort(key=len, reverse=True)

    # Systematic slots are the ones both constituents read; read the wrong way
    # round, a chain's "systematic" slots are its parity, which the other lacks.
    def sys(roles):
        return {c for (k, _), c in roles.items() if k == 'u'}
    best = (0, None)
    for f in fragments[1:]:
        ways = [(x, y) for x in (fragments[0], _mirror(fragments[0])) for y in (f, _mirror(f))]
        overlap = sorted(((len(sys(x) & sys(y)), i) for i, (x, y) in enumerate(ways)), reverse=True)
        if overlap[0][0] > max(overlap[1][0], best[0]):
            best = (overlap[0][0], ways[overlap[0][1]])
    if best[1] is None:
        out['reason'] = 'the checks do not form two constituents'
        return out
    a, b = best[1]
    rows = np.zeros((int(cls.max()) + 1, packed.shape[1]), np.uint64)
    for c, s in rep.items():
        rows[c] = packed[s]
    fill = _Fill(rows, frames, tol, size, n)
    try:
        for _ in range(2):
            a = fill.run(a, b, anchored=False)
            b = fill.run(b, a, anchored=False)
    except _Conflict:
        out['reason'] = 'the constituents disagree'
        return out
    a, b = fill.confirmed(a), fill.confirmed(b)
    if not a or not b:
        out['reason'] = 'no step of a constituent is confirmed'
        return out
    a = _anchored(fill, a, b, n)
    b = None if a is None else _anchored(fill, b, a, n)
    if a is None or b is None:
        out['reason'] = 'a constituent could not be anchored in its trellis'
        return out
    try:
        while True:
            a2 = fill.run(a, b)
            b2 = fill.run(b, a2)
            if (a2, b2) == (a, b):
                break
            a, b = a2, b2
    except _Conflict:
        out['reason'] = 'the constituents disagree'
        return out
    try:
        hypotheses = [_tables(a, b, members, n), _tables(b, a, members, n)]
    except _Conflict:
        out['reason'] = 'the constituents claim one slot twice'
        return out
    pick, passed = _orientation([h[:2] for h in hypotheses], raw, n, frame_bits)
    out['checks']['crc_pairs'] = passed
    if pick is None:
        out['reason'] = 'the frame CRC does not tell the constituents apart'
        return out
    chan, turbo, equivalent, classes = hypotheses[pick]
    if len(chan) == coded and None not in turbo and not _reproduces(chan, turbo, raw, n, frame_bits):
        out['reason'] = 'the placed tables do not reproduce the frames'
        return out
    for e, p in chan.items():
        out['chan'][e] = p
    out.update(turbo=turbo, chan_equivalent=equivalent, chan_classes=classes)
    if len({p for p in out['chan'] if p is not None}) != sum(p is not None for p in out['chan']):
        raise AssertionError('assembly placed one coded bit twice')
    return out


# --------------------------------------------------------------------------- #

def recover_record(rows, geom, *, threads=1, seed=0):
    """Every table of one FSK index record the checks determine, in the form
    :func:`plaintext.recover_record` gives and ``record_tables`` consumes."""
    result = dict(bw=geom.bw, record=geom.record, frames=len(rows), status='UNRESOLVED')
    if not rows:
        result['reason'] = INSUFFICIENT
        return result
    slots = index_slots(rows, geom)
    allocation = [geom.first + c[0] if len(c) == 1 else None
                  for c in slots.other['allocation_candidates']]
    result['other'] = {k: v for k, v in slots.other.items() if k != 'allocation_candidates'}
    result['other']['allocation'] = allocation
    if slots.other['structure'] == 'free':
        result['reason'] = 'reference columns moved'
        return result
    found = find_checks(slots, threads=threads, seed=seed)
    result['search'] = {k: found[k] for k in ('frames', 'rank', 'rounds', 'slots')}
    if found['status'] != 'FOUND':
        result['reason'] = found['reason']
        return result
    tables = assemble(slots, found, geom.n)
    result.update(tables)
    open_ = dict(chan=sum(c is None for c in result['chan']),
                 turbo=sum(t is None for t in result['turbo']),
                 allocation=sum(a is None for a in allocation),
                 reference_bins=sum(b is None for b in slots.other['reference_bins']))
    result['open'] = open_
    result['status'] = 'COMPLETE' if not any(open_.values()) else 'PARTIAL'
    return result


# --------------------------------------------------------------------------- #
# Frames read through placed tables, and the whitener

def _generator(turbo, n):
    """(n, 3n+12): row j is the codeword of information bit j alone."""
    eye = np.eye(n, dtype=int)
    return np.array([encode_r13(row, np.asarray(turbo)) for row in eye], bool)


def _solve(equations):
    """Reduced row echelon form over GF(2) of (coefficients, right-hand sides)
    pairs, each a Python int; the right-hand sides may carry many systems at
    once, one bit each. Returns the value of every unknown no free unknown
    touches, and the systems with an inconsistent equation."""
    pivots, bad = {}, 0
    for a, rhs in equations:
        for j, (pa, pr) in pivots.items():
            if a >> j & 1:
                a, rhs = a ^ pa, rhs ^ pr
        if not a:
            bad |= rhs
            continue
        j = a.bit_length() - 1
        for k, (pa, pr) in pivots.items():
            if pa >> j & 1:
                pivots[k] = (pa ^ a, pr ^ rhs)
        pivots[j] = (a, rhs)
    return {j: rhs for j, (a, rhs) in pivots.items() if a == 1 << j}, bad


def read_frames(slots, result):
    """Each frame's information bits as the placed tables read them, and one
    flip per cell (``slots.column``) held constant over all frames.

    Frame i reads G u_i ^ E f; solved frame by frame over GF(2), that gives u_i
    and f. A frame whose system is inconsistent was misread and is left out.
    What the system leaves free is None (-1 in `info`): with one-bit cells, a
    flip on a systematic slot cannot be told from the information bit it
    flips."""
    n, chan = len(result['turbo']), result['chan']
    if None in chan or None in result['turbo']:
        raise ValueError('reading frames needs a complete chan and turbo')
    raw = _unpack(slots.values, slots.frames)
    emitted = slots.column * (int(slots.bit.max()) + 1) + slots.bit
    G = _generator(result['turbo'], n)
    known, bad = _solve((_as_int(G[:, chan[e]]) | 1 << (n + int(c)), _as_int(row))
                        for e, c, row in zip(emitted.tolist(), slots.column.tolist(), raw))
    good = [f for f in range(slots.frames) if not bad >> f & 1]
    info = np.full((len(good), n), -1, np.int8)
    for t in range(n):
        if t in known:
            info[:, t] = [known[t] >> f & 1 for f in good]
    flips = []
    for c in range(int(slots.column.max()) + 1):
        values = {known[n + c] >> f & 1 for f in good} if n + c in known else set()
        flips.append(values.pop() if len(values) == 1 else None)
    return dict(info=info, frames=good, flips=flips)


def whitener_from_decoded(info, known, known_mask, *, frame_bits=None, crc=True):
    """The whitener a placed record was keyed with: decoded (whitened) bits XOR
    the fields known in each frame, the frame CRC tying the rest.

    `info` is (frames, n) as decoded, -1 where unread; `known` and
    `known_mask` broadcast to it. Returns one bit per position, None where
    nothing heard determines it or frames disagree."""
    info = np.asarray(info, np.int8)
    n = info.shape[1]
    frame_bits = n if frame_bits is None else frame_bits
    known = np.broadcast_to(np.asarray(known, np.int8), info.shape)
    known_mask = np.broadcast_to(np.asarray(known_mask, bool), info.shape) & (info >= 0)
    point, clash = {}, set()
    for f, t in zip(*np.nonzero(known_mask)):
        if point.setdefault(int(t), int(info[f, t] ^ known[f, t])) != info[f, t] ^ known[f, t]:
            clash.add(int(t))
    equations = [(1 << t, b) for t, b in point.items() if t not in clash]
    if crc:
        # Every valid frame d meets H d = k, so H w = H u ^ k for each frame read whole.
        whole = np.flatnonzero((info[:, :frame_bits] >= 0).all(1))
        zero = crc16_genibus(bytes(frame_bits // 8 - 2))
        for r, row in enumerate(_crc_rows(frame_bits)):
            values = {(bin(row & _as_int(info[f, :frame_bits])).count('1') + (zero >> (15 - r))) & 1
                      for f in whole}
            if len(values) == 1:
                equations.append((row, values.pop()))
    solved, bad = _solve(equations)
    if bad:
        return [None] * n
    return [solved.get(t) for t in range(n)]
