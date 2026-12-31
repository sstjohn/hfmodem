# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every control frame of a link, named without a link state.

A keying is bracketed by its own energy, its tones are taken at the symbol
phase that concentrates them best, and it is named against every frame the two
callsigns of the link can key: every position of every stream, at both
lengths, from either end, and every frame of the two-tone answer streams.
:class:`LinkReader` does this on the receive stream as it arrives and reports
each frame once, when its keying ends. What a frame means in the link's present
state is for the link to say.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import vara_frames as F
from . import vara_mfsk as M

FS, NFFT, STEP = M.FS, M.NFFT, 256
PER = M.HOP // STEP                    # spectrogram columns per symbol
LO, HI = 12, 140                       # 280-3280 Hz

#: Caller streams; the answerer's sit 228 above. Short forms ride one above.
STREAMS = (60, 350, 850, 1550)
RESPONDER = 228
POSITIONS = 40
PAIR_SEEDS = (62, 852)
PAIR_FRAMES = 40
REQUESTS = {'500': F.CR500, '2300': F.CR, '2750': F.CR2750}
WIDTHS = ('500', '2300', '2750')

#: A tone is taken when its bin stands this far over the next strongest
#: non-adjacent one.
CLEAR = 2.0
#: Matched tones a frame is named on, by payload length and alphabet size.
NEED = {(31, 14): 14, (15, 14): 10, (31, 35): 10, (15, 35): 8, (31, 42): 10, (15, 42): 8}
PAIR_NEED = 10                         # of fourteen: seven tail pairs, two tones each


@dataclass
class Keying:
    start: int                         # samples
    end: int
    db: float                          # over the band's floor, in its own bins
    shape: str                         # tone | pair | wide
    tones: tuple = ()
    clear: tuple = ()
    pairs: tuple = ()
    second: tuple = ()
    lo_hz: float = 0.
    hi_hz: float = 0.
    name: str | None = None
    ours: bool = False
    detail: dict = field(default_factory=dict)
    span: tuple = ()                   # spectrogram columns

    @property
    def seconds(self):
        return (self.end - self.start) / FS


def _runs(on, gap, least):
    edges = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(np.int8), [0]))))
    spans = []
    for a, b in zip(edges[::2], edges[1::2]):
        if spans and a - spans[-1][1] <= gap:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return [(a, b) for a, b in spans if b - a >= least]


def _smooth(flags, n):
    c = np.convolve(flags.astype(np.float32), np.ones(n, np.float32) / n, mode='same')
    return c > 0.5


#: A column whose median bin is this far under the recording's is the muted
#: receiver; one whose power is this far under is silence; and a muted column
#: this far under the band is not keyed.
CLEAN = 0.03
SILENT = 1e-3
KEYED_CLEAN = 3e-3
EDGE = 8                               # columns a keying's own silence stands off
#: A column is keyed when one bin stands this far over its median, or when the
#: best 500 Hz of it averages this far over. Noise power is exponential, so its
#: mean is 1.44 medians.
TONE_ON = 40.
BAND_ON = 3.
SLOT = 21                              # bins in 500 Hz
#: Bins a column's power is spread over: one tone lights about two, a pair
#: four, an over's carriers many.
WIDE = 7.


def _band(R):
    c = np.cumsum(R, axis=1)
    return np.maximum(c[:, SLOT - 1], (c[:, SLOT:] - c[:, :-SLOT]).max(axis=1)) / SLOT


def _spread(R):
    # In double precision: over a floor of digital silence the squares pass what single holds.
    e = np.maximum(R - 3., 0).astype(np.float64)
    return e.sum(axis=1) ** 2 / np.maximum((e * e).sum(axis=1), 1e-9)


def _read(R, a, b, wide):
    seg = np.nan_to_num(R[a:b], posinf=0.)        # a recording of digital silence has no floor to stand on
    cols = np.flatnonzero(seg.mean(axis=0) > 0.15 * seg.mean(axis=0).max())
    if not len(cols):
        cols = np.arange(seg.shape[1])
    hz = lambda c: (LO + c) * FS / NFFT
    db = 10 * np.log10(max(seg[:, cols[0]:cols[-1] + 1].mean(), 1e-9))
    k = Keying(a * STEP, b * STEP + NFFT - STEP, float(db), 'wide',
               lo_hz=hz(cols[0]), hi_hz=hz(cols[-1]), span=(a, b))
    if wide:
        return k
    # The symbol phase at which each column is most nearly one or two bins.
    lead = max(0, a - PER)
    span = R[lead:b + PER]
    best = None
    for phase in range(PER):
        rows = span[phase::PER]
        top = np.sort(rows, axis=1)[:, -2:]
        score = top.sum()
        if best is None or score > best[0]:
            best = (score, phase, rows)
    _, phase, rows = best
    order = np.argsort(rows, axis=1)
    first = order[:, -1]
    masked = rows.copy()
    for d in (-1, 0, 1):
        masked[np.arange(len(rows)), np.clip(first + d, 0, rows.shape[1] - 1)] = 0
    second = masked.argmax(axis=1)
    p1 = rows[np.arange(len(rows)), first]
    p2 = masked[np.arange(len(rows)), second]
    masked[np.arange(len(rows)), np.clip(second, 0, rows.shape[1] - 1)] = 0
    for d in (-1, 1):
        masked[np.arange(len(rows)), np.clip(second + d, 0, rows.shape[1] - 1)] = 0
    p3 = masked.max(axis=1)
    keyed = p1 > 20
    paired = keyed & (p2 > 0.25 * p1) & (p2 > 2 * p3)
    k.start = (lead + phase) * STEP
    k.tones = tuple(int(LO + t) if on else -1 for t, on in zip(first, keyed))
    k.clear = tuple(bool(on and a1 > CLEAR * a2) for on, a1, a2 in zip(keyed, p1, p2))
    k.pairs = tuple(tuple(sorted((int(LO + t), int(LO + u)))) if on else None
                    for t, u, on in zip(first, second, paired))
    k.second = tuple(int(LO + u) for u in second)
    k.shape = ('pair' if paired.sum() > 0.5 * keyed.sum() else
               'tone' if keyed.sum() <= LONGEST else 'wide')
    return k


#: Symbols in the longest single-tone control frame, the connect request.
LONGEST = 41 + 3


@dataclass(frozen=True)
class Form:
    call: str
    width: str
    seed_off: int
    position: int
    n: int
    role: str                          # caller | answerer: whose stream it is

    @property
    def preadv(self):
        return 1 + 2 * self.n * self.position

    @property
    def code(self):
        base = F._CODE_STREAMS.get(self.seed_off - (self.n == 15))
        return None if base is None else base + self.position

    @property
    def held(self):
        """The names the modem's tables give this stream position."""
        return tuple(sorted(TABLE.get((self.seed_off, self.preadv, self.n), ())))


def _table():
    out = {}
    for v in vars(F).values():
        held = v.values() if isinstance(v, dict) else v if isinstance(v, (tuple, list)) else (v,)
        for k in held:
            if isinstance(k, F.BurstKind):
                out.setdefault((k.seed_off, k.preadv, k.n_payload), set()).add(k.name)
    for width in WIDTHS:
        for level in range(1, 5):
            for make, what in ((F.connect_response, 'offer'), (F.chat_setup_response, 'chat-offer')):
                try:
                    k = make(width, level)
                except (KeyError, ValueError):
                    continue
                out.setdefault((k.seed_off, k.preadv, k.n_payload), set()).add(f'{what}-{width}-level-{level}')
    return out


TABLE = _table()


def hold(*kinds):
    """Name further stream positions: forms a link derives from the tables' own."""
    for k in kinds:
        TABLE.setdefault((k.seed_off, k.preadv, k.n_payload), set()).add(k.name)


@lru_cache(maxsize=64)
def codebook(calls, width):
    """Payload tones of every frame ``calls`` can be keyed with at ``width``."""
    alpha = F.ALPHABETS[width]
    forms, rows = {31: [], 15: []}, {31: [], 15: []}
    for call in calls:
        for stream in STREAMS:
            for role, off in (('caller', 0), ('answerer', RESPONDER)):
                for n, short in ((31, 0), (15, 1)):
                    for pos in range(POSITIONS):
                        f = Form(call, width, stream + off + short, pos, n, role)
                        kind = F.BurstKind('x', (), n, f.seed_off, f.preadv, tones=alpha)
                        forms[n].append(f)
                        rows[n].append(F.payload_bins(call, kind))
        kind = REQUESTS[width]
        forms[31].append(Form(call, width, kind.seed_off, 0, 31, 'caller'))
        rows[31].append(F.payload_bins(call, kind))
    return {n: (forms[n], np.asarray(rows[n], dtype=np.int16)) for n in (31, 15)}


@lru_cache(maxsize=64)
def pairbook(calls, width):
    names, rows = [], []
    for call in calls:
        for seed in PAIR_SEEDS:
            for role, off in (('caller', 0), ('answerer', RESPONDER)):
                for idx in range(PAIR_FRAMES):
                    names.append((call, width, seed + off, idx, role))
                    rows.append(F.answer_frame(call, seed + off, width, idx))
    return names, np.asarray(rows, dtype=np.int16)          # frames x 7 x 2


#: Bins between VarAC's 750 Hz slots.
SLOTS = {'500': (0, -32, 32)}
PAD = 12


def _count(flags):
    """True entries along the last axis."""
    return (flags.reshape(-1, flags.shape[-1]).view(np.int8).astype(np.float32)
            @ np.ones(flags.shape[-1], np.float32)).astype(np.int32).reshape(flags.shape[:-1])


def _name_tones(k, calls, widths, offset=0):
    """The codebook frame most of whose tones stand in the keying, which may be
    cut short at either end."""
    best = None
    for width in widths:
        size = len(F.ALPHABETS[width].carriers) // F.ALPHABETS[width].parities
        for slot in SLOTS.get(width, (0,)):
            tones = np.full(len(k.tones) + 2 * PAD, -1, dtype=np.int16)
            tones[PAD:-PAD] = [t - slot - offset if t >= 0 else -1 for t in k.tones]
            for n, (forms, rows) in codebook(calls, width).items():
                if len(tones) < n:
                    continue
                hits = _count(sliding_window_view(tones, n)[:, None, :] == rows)
                shift, i = divmod(int(hits.argmax()), len(forms))
                margin = int(hits[shift, i]) - NEED[n, size]
                if margin >= 0 and (best is None or margin > best[0]):
                    best = (margin, forms[i], int(hits[shift, i]), shift - PAD, slot)
    if best is None:
        return 0
    _, form, hits, shift, slot = best
    k.detail = dict(call=form.call, width=form.width, seed_off=form.seed_off,
                    position=form.position, preadv=form.preadv, n=form.n, role=form.role,
                    code=form.code, held=form.held, hits=hits, slot_hz=slot * FS / NFFT,
                    head=shift < 0, tail=shift + form.n > len(k.tones), shift=shift,
                    lead=tuple(int(t) for t in k.tones[max(0, shift - 10):max(0, shift)] if t >= 0))
    k.name = '/'.join(form.held) or f'code {form.code} unheld'
    return hits / form.n


def _name_pairs(k, calls, widths, offset=0):
    """The answer-stream frame the keying's two-tone symbols are: two points a
    symbol whose pair stands whole, one where its stronger tone is of the pair."""
    best = None
    for width in widths:
        names, rows = pairbook(calls, width)
        for slot in SLOTS.get(width, (0,)):
            n = len(k.tones) + 2 * PAD
            pair = np.full((n, 2), -1, dtype=np.int16)
            top = np.full(n, -1, dtype=np.int16)
            for i, (p, t) in enumerate(zip(k.pairs, k.tones)):
                if p:
                    pair[PAD + i] = (p[0] - slot - offset, p[1] - slot - offset)
                if t >= 0:
                    top[PAD + i] = t - slot - offset
            both = sliding_window_view(pair[:, 0] * 256 + pair[:, 1], 7)[:, None, :] == rows[:, :, 0] * 256 + rows[:, :, 1]
            one = sliding_window_view(top, 7)[:, None, :]
            score = 2 * _count(both) + _count(((one == rows[:, :, 0]) | (one == rows[:, :, 1])) & ~both)
            shift, i = divmod(int(score.argmax()), len(names))
            if score[shift, i] >= PAIR_NEED and (best is None or score[shift, i] > best[0]):
                best = (int(score[shift, i]), names[i], shift - PAD, slot)
    if best is None:
        return 0
    score, (call, width, seed, idx, role), shift, slot = best
    lead = sum(1 for p in k.pairs[max(0, shift - 4):max(0, shift)] if p in F.CONNECTED_ACK_PREAMBLE)
    k.detail = dict(call=call, width=width, seed_off=seed, frame=idx, role=role, hits=score,
                    slot_hz=slot * FS / NFFT, symbols=11 if lead >= 2 else 8,
                    head=shift < 0, tail=shift + 7 > len(k.tones), shift=shift)
    k.name = PAIR_NAMES.get((seed - (RESPONDER if role == 'answerer' else 0), idx),
                            f'pair frame {idx} unheld') + ('-11' if lead >= 2 else '-8')
    return score / 14


#: What the modem's tables call each answer-stream frame.
PAIR_NAMES = {(62, 0): 'continue', (62, 1): 'nak', (62, 2): 'receiver-disconnect',
              (62, 4): 'continue+2', (62, 5): 'continue-1', (62, 6): 'continue+1',
              (62, 7): 'continue+3', (62, 8): 'continue+4', (62, 11): 'answer-query-0',
              (62, 12): 'over-poll', (62, 13): 'turn-grant', (62, 20): 'idle-answer',
              (852, 0): 'control-ack', (852, 1): 'control-poll'}


def read_keyings(out, calls, widths=WIDTHS, offset=0):
    calls = tuple(dict.fromkeys(F.normalize_callsign(c) for c in calls))
    for k in out:
        if k.shape == 'wide':
            continue
        as_pair = Keying(**{**vars(k), 'detail': {}})
        if _name_pairs(as_pair, calls, tuple(widths), offset) > _name_tones(k, calls, tuple(widths), offset):
            k.name, k.detail, k.shape = as_pair.name, as_pair.detail, 'pair'
        elif k.name:
            k.shape = 'tone'
        if k.name:
            k.detail['whole'] = not (k.detail['head'] or k.detail['tail'])
    return [k for k in out if k.name or k.seconds >= SHORTEST]


#: The shortest keying kept unnamed: six symbols.
SHORTEST = 0.25


def segments(R, a, b):
    """The keyings in columns ``a`` to ``b`` of ``R``, one run of energy: cut
    where it turns from tones to an over's carriers or back, each demodulated."""
    lead = max(0, a - 2 * PER)
    wide = _smooth(_spread(R[lead:b + 2 * PER]) > WIDE, PER)[a - lead:b - lead]
    edges = np.flatnonzero(np.diff(wide.astype(np.int8))) + 1
    cuts = [0] + [e for e in edges if 4 * PER <= e <= b - a - 4 * PER] + [b - a]
    return [_read(R, a + s, a + e, bool(np.median(wide[s:e]))) for s, e in zip(cuts, cuts[1:])]


@dataclass(frozen=True)
class Heard:
    """One control frame off the receive stream."""
    name: str
    call: str                          # whose callsign keys it
    role: str                          # caller | answerer: whose stream it is on
    shape: str                         # tone | pair
    seed_off: int
    position: int                      # stream position, or answer-stream frame
    symbols: int
    start: int                         # receive samples
    end: int
    db: float
    hits: int
    of: int
    whole: bool
    slot_hz: float

    @property
    def exact(self):
        return self.whole and self.hits == self.of

    def __str__(self):
        slot = f', {self.slot_hz:+.0f} Hz' if self.slot_hz else ''
        return (f'{self.name} ({self.seed_off}/{self.position}) on {self.call}, {self.hits}/{self.of} '
                f'at {self.db:.0f} dB{slot}{"" if self.whole else ", cut"}')


#: The floor. An over fills its band for longer than any history worth
#: keeping, so a bin's floor is not its median: each two seconds give the
#: quarter point of every bin, scaled to the median noise has there, and the
#: floor is the low third of the last sixteen of those.
FLOOR_EVERY, FLOOR_KEPT = 2 * FS // STEP, 16
QUARTER = float(np.log(2) / np.log(4 / 3))
#: The widest receive stream the reader is fed: the 6 kHz one, to its Nyquist.
LOW, LOW_HI = 8, 128
#: Columns kept: the head of an over, twice, so a store shifted down still holds one.
KEEP = (LONGEST + 4 + 16 + PAD) * PER
#: The longest run read as one frame, and the lengths at which a run still
#: keyed is looked through for a frame that leads an over.
WHOLE = (LONGEST + 4) * PER
HEADS = (24 * PER, 40 * PER, WHOLE + 16 * PER)
#: Columns transformed together: a frame is named this long behind its last tone at most.
BATCH = 16


class LinkReader:
    """Names every control frame of ``calls`` at ``width`` on a receive stream
    decimated by :data:`LOW`, as it arrives.

    ``feed`` takes the decimated samples and returns the frames whose keyings
    ended in them. A keying longer than any control frame is an over and is let
    pass. Columns fed as ``dead`` — the receiver muted under our own keying —
    neither key nor weigh on the floor."""

    def __init__(self, calls, width, *, delay=0):
        self.calls = tuple(dict.fromkeys(F.normalize_callsign(c) for c in calls))
        self.widths = (str(width),)
        self.delay = delay             # stream samples the decimator holds back
        self.offset = 0                # carriers the other station sits off our grid
        self.fed = 0                   # stream samples taken
        self._zero = 0                 # stream sample column 0 would start at
        self._broken = False
        self._win = np.hanning(NFFT)[::LOW].astype(np.float32)
        self._index = np.arange(BATCH)[:, None] * (STEP // LOW) + np.arange(NFFT // LOW)
        self._pending = []
        self._have = 0
        self._tail = np.zeros(0, np.float32)
        self._cols = 0                 # columns taken so far
        self._P = np.zeros((FLOOR_EVERY, LOW_HI - LO), np.float32)
        self._live = np.zeros(FLOOR_EVERY, bool)
        self._quarters = []
        self._floor = None
        self._seen = 0                 # live columns, to the first floor of its own bins
        self._R = np.zeros((2 * KEEP, LOW_HI - LO), np.float32)
        self._first = 0                # column the retained rows start at
        self._break = 0                # first column behind the last break in the stream
        self._held = 0
        self._run = None               # first column of the keying in hand
        self._heads = 0                # looks taken at its head; past the last, a frame was found there
        self._on_at = -1
        self.named = 0

    def feed(self, low, dead=False):
        """Frames whose keyings ended in ``low``, taken a batch of columns at a time."""
        low = np.asarray(low, np.float32)
        self._pending.append(np.zeros_like(low) if dead else low)
        self._have += len(low)
        self.fed += LOW * len(low)
        return self._take() if self._have >= BATCH * (STEP // LOW) else ()

    def _take(self):
        if self._broken:
            self._zero, self._broken = self.fed - LOW * self._have - STEP * self._cols, False
        x = np.concatenate([self._tail, *self._pending])
        self._pending, self._have = [], 0
        size, step = NFFT // LOW, STEP // LOW
        n = 1 + (len(x) - size) // step if len(x) >= size else 0
        self._tail = x[n * step:]
        out = []
        for at in range(0, n, BATCH):
            m = min(BATCH, n - at)
            out += self._columns(np.abs(np.fft.rfft(
                x[at * step:][self._index[:m]] * self._win, axis=1)[:, LO:LOW_HI]) ** 2)
        return out

    def _columns(self, P):
        c, n = self._cols, len(P)
        self._cols += n
        live = P.sum(axis=1) > 1e-12
        slots = np.arange(c, c + n) % FLOOR_EVERY
        self._P[slots], self._live[slots] = P, live
        if self._seen < FLOOR_EVERY:
            # A reader that starts under a frame has no history clear of it: the
            # floor is one figure for the band, which a frame's few bins cannot lift.
            self._seen += int(live.sum())
            if self._seen >= PER // 2:
                self._floor = np.full(P.shape[1], max(float(np.median(self._P[self._live])), 1e-12), np.float32)
        if c // FLOOR_EVERY != (c + n) // FLOOR_EVERY and self._live.sum() >= FLOOR_EVERY // 4:
            quarter = np.partition(self._P[self._live], int(self._live.sum()) // 4, axis=0)[int(self._live.sum()) // 4]
            self._quarters = [*self._quarters[1 - FLOOR_KEPT:], QUARTER * quarter]
            self._live[:] = False
            if self._seen >= FLOOR_EVERY:
                kept = np.sort(self._quarters, axis=0)
                self._floor = np.maximum(kept[len(kept) // 3], 1e-12)
        if self._floor is None:
            return []
        if self._held + n > len(self._R):
            drop = self._held - KEEP
            self._R[:KEEP] = self._R[drop:self._held]
            self._first += drop
            self._held = KEEP
        R = P / self._floor
        R[~live] = 0
        if not self._held:
            self._first = self._break = c
        # The receiver coming back from a break clicks across the band.
        R[:max(0, self._break + EDGE - c)] = 0
        self._R[self._held:self._held + n] = R
        self._held += n
        on = R.max(axis=1) > TONE_ON
        on |= _band(R) > BAND_ON
        out = []
        for i in np.flatnonzero(on) if self._run is None else range(n):
            if on[i]:
                if self._run is None:
                    self._run = c + i
                self._on_at = c + i
            elif self._run is not None and c + i - self._on_at > PER // 2:
                out += self._close()
        if self._run is not None and not on.any() and c + n - 1 - self._on_at > PER // 2:
            out += self._close()
        while self._run is not None and self._heads < len(HEADS) and c + n - self._run >= HEADS[self._heads]:
            # Still keyed past a control frame's length: a frame an over follows
            # without a gap is read now, ahead of the over.
            a = self._run - self._first
            first, *more = segments(self._R[:self._held], a, a + HEADS[self._heads])
            got = self._name([first], self._began(a), False) if more else []
            self._heads = len(HEADS) + 1 if got else self._heads + 1
            out += got
        return out

    def cut(self):
        """The stream breaks here. A keying in hand ends with it and is named
        on what there is of it; nothing is carried across."""
        out = self._take()
        if self._run is not None:
            out += self._close(cut=True)
        self._tail = self._tail[:0]
        self._held = 0
        self._broken = True
        return out

    def _close(self, cut=False):
        a, b, self._run, headed = self._run, self._on_at + 1, None, self._heads > len(HEADS)
        self._heads = 0
        if b - a < 4 * PER:
            return []                  # a click
        R, a, b = self._R[:self._held], a - self._first, b - self._first
        if b - a <= WHOLE:
            # A run no longer than a control frame is read whole: a fade in one
            # is not the turn from tones to an over's carriers.
            return [] if headed else self._name([_read(R, a, b, False)], self._began(a), cut)
        # An over: a frame may lead it or follow it without a gap.
        first, *more = segments(R, max(a, b - HEADS[-1], 0), b)
        if not more:
            return []
        lead = [] if headed or a < b - HEADS[-1] else self._name([first], self._began(a), False)
        return lead + self._name(more[-1:], False, cut)

    def _began(self, a):
        return a + self._first - self._break < EDGE + PER

    def _name(self, got, head, tail):
        """The frames among keyings ``got``. Every station's frames are stretches
        of one sequence, so part of another link's frame can be part of one of
        ours: a frame is named on part of itself only where the stream itself
        broke off, at its ``head`` or its ``tail``."""
        got = read_keyings([k for k in got if k.shape != 'wide'], self.calls, self.widths, self.offset)
        return [self._heard(k) for k in got
                if k.name and (head or not k.detail['head']) and (tail or not k.detail['tail'])]

    def _heard(self, k):
        d = k.detail
        self.named += 1
        pair = k.shape == 'pair'
        symbols = d['symbols'] if pair else d['n'] + 1
        # The frame's own span in the keying: its matched tones end it.
        end = self._zero + self._first * STEP + k.start + (d['shift'] + (7 if pair else d['n'])) * M.HOP - self.delay
        return Heard(k.name, d['call'], d['role'], k.shape, d['seed_off'],
                     d['frame'] if pair else d['preadv'], symbols, end - symbols * M.HOP, end,
                     k.db, d['hits'], 14 if pair else d['n'], d['whole'], d['slot_hz'])
