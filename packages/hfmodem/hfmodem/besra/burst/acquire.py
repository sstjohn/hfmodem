# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Finding Burst frames in continuous audio."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .demod import analytic, carriers_of, mix
from .formats import LONG_MASK, SAMPLE_RATE, SYMBOL, Format, format_at, format_ids
from .waveform import signal_hash, symbols, sync_tones, training

FFT = 8192
# Each frame is looked for afresh, so every search covers all of the error between two
# stations at 30 MHz: at each, 1 ppm of its reference and half of a 10 Hz dial step.
REACH_HZ = 2 * (30e6 * 1e-6 + 10 / 2)
_BIN = SAMPLE_RATE / FFT


@lru_cache(maxsize=None)
def erlang_threshold(terms: int, chance: float) -> float:
    lo, hi = float(terms), terms + 60.
    for _ in range(60):
        x = (lo + hi) / 2
        term = total = np.exp(-x)
        for i in range(1, terms):
            term *= x / i
            total += term
        lo, hi = (x, hi) if total > chance else (lo, x)
    return hi


class Correlator:
    def __init__(self, template: np.ndarray, step_bins: int) -> None:
        self.length = len(template)
        steps = int(np.ceil(REACH_HZ / (_BIN * step_bins)))
        self.shifts = np.arange(-steps, steps + 1) * step_bins
        self.offsets = self.shifts * _BIN
        # Audio comes a few hundred samples at a time, which a shorter transform holds.
        # It cannot be coarser than the step between offsets.
        self._banks = {}
        size = max(FFT // step_bins, 2 << int(np.log2(len(template))))
        while size <= FFT:
            spectrum = np.conj(np.fft.fft(template, size))
            self._banks[size] = np.stack([np.roll(spectrum, s * size // FFT)
                                          for s in self.shifts]).astype(np.complex64)
            size *= 2

    def run(self, x: np.ndarray, start: int) -> np.ndarray:
        count = len(x) - self.length + 1
        if count <= 0:
            return np.empty((len(self.shifts), 0), dtype=np.complex64)
        size = next((n for n in self._banks if n >= len(x)), FFT)
        bank = self._banks[size]
        hop = size - self.length + 1
        out = np.empty((len(self.shifts), count), dtype=np.complex64)
        for at in range(0, count, hop):
            block = np.fft.fft(x[at:at + size], size).astype(np.complex64)
            block[size // 2:] = 0
            piece = np.fft.ifft(block * bank, axis=1)
            take = min(hop, count - at)
            out[:, at:at + take] = piece[:, :take]
        return out


def running_mean(power: np.ndarray, reach: int) -> np.ndarray:
    total = np.cumsum(np.pad(power, ((0, 0), (1, 0))), axis=1, dtype=np.float64)
    n = power.shape[1]
    hi = np.minimum(np.arange(n) + reach + 1, n)
    lo = np.maximum(np.arange(n) - reach, 0)
    return (total[:, hi] - total[:, lo]) / (hi - lo)


@dataclass
class Heading:
    start: float
    hz: float
    fmt: Format
    value: int
    quality: float
    faint: bool = False         # to be believed only if the word behind it reads


def _shapes(long: tuple[int, ...]):
    shapes = {('H', 1): np.array([1, 1]), ('H', 4): np.tile([1, 1, 0, 0], 4)[:14],
              ('H', 8): np.tile([1, 1, 0, 0], 8)[:30]}
    for fid in long:
        shapes['L', fid] = np.array([-1 if LONG_MASK[fid] >> r & 1 else 1 for r in range(24)])
    return shapes


class _Columns:
    """A matrix that gains columns at its end and loses them at its start, seldom copied."""

    def __init__(self, rows: int, dtype) -> None:
        self._held = np.empty((rows, 0), dtype=dtype)
        self._first = self._last = 0

    @property
    def now(self) -> np.ndarray:
        return self._held[:, self._first:self._last]

    def drop(self, count: int) -> None:
        self._first += count

    def put(self, columns: np.ndarray, at: int) -> None:
        """``columns`` from column ``at`` on, in place of any there."""
        start, end = self._first + at, self._first + at + columns.shape[1]
        if end > self._held.shape[1]:
            kept = self._held[:, self._first:start]
            self._held = np.empty((len(kept), 2 * (at + columns.shape[1])), dtype=kept.dtype)
            self._held[:, :at] = kept
            self._first, start, end = 0, at, at + columns.shape[1]
        self._held[:, start:end] = columns
        self._last = end


_NEAR_DELAYS = np.arange(-12, 13)


class HeadingFinder:
    NEAR = 24
    KEEP = 50 * SYMBOL

    def __init__(self, width: int, session: int, *,
                 formats: set[int] | None = None) -> None:
        self.width, self.session = width, session
        count = format_at(16, width).carriers
        ids = [f for f in format_ids(width) if not format_at(f, width).synced
               and (formats is None or f in formats)]
        self.by_value = {}
        for fid in ids:
            fmt = format_at(fid, width)
            if not fmt.long:
                self.by_value[(fid - 50 if fmt.short else fid & 31), fmt.heads] = fmt
        self.heads = sorted({h for _, h in self.by_value})
        self.long = tuple(f for f in ids if format_at(f, width).long)
        wave = analytic(symbols(training(session, count)[None, :]))
        self.correlator = Correlator(wave, 4)
        self.shapes = _shapes(self.long)
        if self.heads and max(self.heads) < 8:
            self.shapes.pop(('H', 8))
        self._clear()
        self._base = 0
        self._done = {name: 0 for name in self.shapes}
        self.candidates: list[tuple[float, float, int, str]] = []
        # Headings already looked at that carried no format: a candidate waiting for a
        # longer heading is asked again with every block of audio.
        self._empty: set[tuple[int, int, int, int]] = set()

    def _clear(self) -> None:
        rows = len(self.correlator.shifts)
        self._c, self._power, self._mean = (_Columns(rows, t) for t in (np.complex64, np.float32, np.float32))

    def reset(self, at: int) -> None:
        self._clear()
        self._base = at
        self._done = dict.fromkeys(self._done, at)
        self.candidates.clear()
        self._empty.clear()

    @property
    def next_start(self) -> int:
        return self._base + self._c.now.shape[1]

    def feed(self, audio: np.ndarray, base: int) -> None:
        if self.next_start < base:
            self.reset(base)
        new = self.correlator.run(audio[self.next_start - base:], self.next_start)
        if not new.shape[1]:
            return
        had = self._c.now.shape[1]
        self._c.put(new, had)
        self._power.put(new.real ** 2 + new.imag ** 2, had)
        settled = max(had - SYMBOL, 0)
        lead = min(settled, SYMBOL)
        self._mean.put(running_mean(self._power.now[:, settled - lead:], SYMBOL)[:, lead:], settled)
        self._scan()
        drop = self._c.now.shape[1] - self.KEEP - 2 * SYMBOL
        if drop > 0:
            for held in (self._c, self._power, self._mean):
                held.drop(drop)
            self._base += drop

    def _scan(self) -> None:
        c, power, mean = self._c.now, self._power.now, self._mean.now
        n = c.shape[1]
        floor = mean.mean() * 1e-3 + 1e-30
        phase = np.exp(-2j * np.pi * self.correlator.offsets * SYMBOL / SAMPLE_RATE)
        phase = phase.astype(np.complex64)[:, None]
        stride = 2 if self.width >= 2000 else 4
        sides, joined = {}, {}

        def pair(at: int, to: int, sign: int):
            """Two symbols added up, over the noise beside them. The shapes share most of
            their pairs."""
            if (at, to) not in sides:
                first, second = slice(at, to, stride), slice(at + SYMBOL, to + SYMBOL, stride)
                scale = np.maximum(mean[:, first], floor) + np.maximum(mean[:, second], floor)
                sides[at, to] = first, second, scale, c[:, second] * phase
            if (at, to, sign) not in joined:
                first, _, scale, turned = sides[at, to]
                joint = c[:, first] + turned if sign > 0 else c[:, first] - turned
                joined[at, to, sign] = (joint.real ** 2 + joint.imag ** 2) / scale
            return joined[at, to, sign], sides[at, to][:3]

        for name, signs in self.shapes.items():
            span = (len(signs) - 1) * SYMBOL
            lo = max(self._done[name] - self._base, 0)
            hi = n - span
            if hi - lo < SYMBOL // 4:
                continue
            pairs = np.flatnonzero(signs[::2])
            terms, beside = zip(*(pair(lo + 2 * j * SYMBOL, hi + 2 * j * SYMBOL,
                                       signs[2 * j] * signs[2 * j + 1]) for j in pairs))
            total = sum(terms)
            count = len(pairs)
            limit = erlang_threshold(count, 3e-6 if name == ('H', 1) else 3e-8)
            best = total.max(axis=0)
            for at in np.flatnonzero(best > limit):
                row = int(total[:, at].argmax())
                if count > 1 and np.median([t[row, at] for t in terms]) < .45 * best[at] / count:
                    continue
                loose = sum((power[row, first][at] + power[row, second][at]) / scale[row, at]
                            for first, second, scale in beside)
                if count > 1 and best[at] - count < 1.5 * (loose - count):
                    continue
                start = lo + int(at) * stride
                if count > 1 and not self._stands_out(power, start, row, signs):
                    continue
                self._offer(self._base + start, row, best[at] / limit, name)
            self._done[name] = self._base + hi

    def _stands_out(self, power, at: int, row: int, signs) -> bool:
        reach = SYMBOL // 2
        lit = at + SYMBOL * np.flatnonzero(signs)
        lit = lit[(lit >= reach) & (lit + reach <= power.shape[1])]
        folded = sum(power[:, n - reach:n + reach] for n in lit)
        r, lag = np.unravel_index(folded.argmax(), folded.shape)
        return abs(lag - reach) < self.NEAR and abs(r - row) <= 2

    def _offer(self, start: int, row: int, score: float, name) -> None:
        for i, (s, r, sc, nm) in enumerate(self.candidates):
            if nm == name and abs(s - start) < self.NEAR:
                if score > sc:
                    self.candidates[i] = (start, row, score, name)
                return
        self.candidates.append((start, row, score, name))

    def resolve(self, audio: np.ndarray, base: int) -> Heading | None:
        end = base + len(audio)
        found, strength, keep, rival = None, 0., [], 0.
        self.candidates = [c for c in self.candidates if c[0] >= base]
        for cand in sorted(self.candidates):
            start, row, score, name = cand
            if found is not None and start > found.start + SYMBOL + self.NEAR:
                if start > found.start + found.fmt.head_symbols * SYMBOL - self.NEAR:
                    keep.append(cand)
                continue
            if self.next_start < start + self.NEAR:
                rival = max(rival, score) if found else rival
                keep.append(cand)
                continue
            if name[0] == 'L':
                reach = 24 * SYMBOL
                if self.next_start < start + 2 * reach:
                    rival = max(rival, score) if found else rival
                    keep.append(cand)
                    continue
                if any(c[3][0] == 'L' and c[2] > score and abs(c[0] - start) < reach
                       for c in self.candidates):
                    continue
                result, wait = self._long(start, row, score, name[1], audio, base), False
            else:
                result, wait = self._signalling(start, row, name, audio, base, end)
            if result is not None:
                if found is None or result.quality > found.quality:
                    found, strength = result, score
            elif wait:
                rival = max(rival, score) if found else rival
                keep.append(cand)
        if rival > .6 * strength:
            return None
        self.candidates = keep
        self._empty = {seen for seen in self._empty if seen[0] >= base}
        return found

    def _cells(self, audio, base, start, hz, rows):
        lo = int(start) - base
        margin = 256
        a = max(0, lo - margin)
        x = analytic(audio[a:lo + rows * SYMBOL + margin])
        x = np.pad(x, (0, max(0, lo - a + rows * SYMBOL - len(x))))
        return carriers_of(mix(x, hz, a + base), format_at(16, self.width).carriers, rows,
                           start - base - a)

    def _signalling(self, start, row, name, audio, base, end):
        hz = self.correlator.offsets[row]
        wait = False
        best = None
        choices = [h for h in self.heads if h >= name[1]] if name[1] == 1 else [name[1]]
        count = format_at(16, self.width).carriers
        train = training(self.session, count)
        for heads in choices:
            rows = 4 * heads
            if start + rows * SYMBOL > end:
                wait = True
                continue
            if (start, row, heads, self.session) in self._empty:
                continue
            y = self._cells(audio, base, start, hz, rows)
            pairs = y.reshape(heads, 4, count)
            known = pairs[:, :2] * train.conj()
            turn = np.angle(np.sum(known[:, 0].conj() * known[:, 1]))
            extra = turn / (2 * np.pi * SYMBOL / SAMPLE_RATE)
            step = np.exp(-1j * turn * np.arange(rows))[:, None]
            pairs = (y * step).reshape(heads, 4, count)
            known = pairs[:, :2] * train.conj()
            slope = np.angle(np.sum(known[:, :, :-1].conj() * known[:, :, 1:]))
            tilt = np.exp(-1j * slope * np.arange(count))
            mean = known.mean(axis=1) * tilt
            width = min(9, count // 3)
            kernel = np.hanning(width + 2)[1:-1]
            weight = np.convolve(np.ones(count), kernel, mode='same')
            smooth = np.stack([np.convolve(m, kernel, mode='same') / weight for m in mean])
            smooth *= tilt.conj()
            low, high = np.zeros(512), np.zeros(512)
            energy = [0., 0.]
            for g in range(heads):
                for r in (2, 3):
                    z = pairs[g, r] * smooth[g].conj()
                    x = signal_hash(self.session, heads, 4 * g + r, count)
                    odd = (4 * g + r + np.arange(count)) % 2 == 1
                    for table, pick, i in ((low, ~odd, 0), (high, odd, 1)):
                        for part, sign, index in ((z.real, x & 1, x >> 2),
                                                  (z.imag, x >> 1 & 1, x >> 11)):
                            v = (part * (1 - 2 * sign))[pick]
                            np.add.at(table, (index & 0x1ff)[pick], v)
                            energy[i] += float(np.sum(v ** 2))
            low, high = hadamard(low), hadamard(high)
            value = int(high.argmax()) << 9 | int(low.argmax())
            quality = (low.max() / np.sqrt(energy[0] + 1e-30)
                       + high.max() / np.sqrt(energy[1] + 1e-30))
            fmt = self.by_value.get((value & 31, heads))
            if fmt is None or fmt.control and value >> 5:
                self._empty.add((start, row, heads, self.session))
                continue
            # Format 16 has only one training pair. A selective fade can
            # depress its score even when both halves read exactly. Trust
            # that short heading only once its session check passes.
            faint = quality < 9.0
            if faint and not (fmt.id == 16 and value == 16):
                self._empty.add((start, row, heads, self.session))
                continue
            if best is None or quality > best.quality:
                # The training cells of all the pairs add up at the delay of the path, which
                # is within a few samples of where the pairs stood out.
                paths = np.abs(np.fft.fft(known.sum(axis=(0, 1)), 512)[_NEAR_DELAYS])
                best = Heading(start - _NEAR_DELAYS[paths.argmax()], hz + extra, fmt, value,
                               quality, faint)
        return best, wait and best is None

    def _long(self, start, row, score, fid, audio, base) -> Heading | None:
        hz = self.correlator.offsets[row]
        y = self._cells(audio, base, start, hz, 24)
        signs = np.array([-1 if LONG_MASK[fid] >> r & 1 else 1 for r in range(24)])[:, None]
        known = y * signs * training(self.session, y.shape[1]).conj()
        fmt = format_at(fid, self.width)
        faint = not _smooth(known)
        if faint:
            level, turn, delay = _whole(known)
            if level > _WHOLE:
                return Heading(start + delay, hz + turn, fmt, 0, score, faint)
        # A fade within the heading spoils its sum long before it spoils a control word.
        if faint and not (fmt.control and _smooth(known, .035, .6)):
            return None
        turn = np.angle(np.sum(known[:-1].conj() * known[1:]))
        return Heading(start, hz + turn / (2 * np.pi * SYMBOL / SAMPLE_RATE), fmt, 0, score,
                       faint)


# The sum of all the cells of a long heading, each carrier and each symbol at the same
# level, at the best frequency and delay within reach, over what noise alone adds up to. A
# heading is only looked at where pairs of its symbols already stood out, and there noise
# reaches 10 often. In an hour of band recordings with other stations' headings it reached
# 33 where the carriers also added up together; a heading whose word can just be read
# gives 60. The heading of another session has the same signs from symbol to symbol, but
# its carriers do not add up: their sum is seldom 10 times what each carrier holds alone.
_WHOLE, _TOGETHER, _WHOLE_HZ, _WHOLE_DELAYS = 45., 10., 4.4, np.arange(-40, 41)


def _whole(known: np.ndarray) -> tuple[float, float, float]:
    """How far a long heading stands above the noise as a whole, where every cell is far
    below it, with its frequency offset in Hz and its delay in samples."""
    rows, count = known.shape
    # A carrier is one station's tone and a crash of static one symbol: neither counts for
    # more than the others.
    even = known / np.maximum(np.sqrt(np.mean(np.abs(known) ** 2, axis=0)), 1e-30)
    even /= np.maximum(np.sqrt(np.mean(np.abs(even) ** 2, axis=1)), 1e-30)[:, None]
    size = 128
    per_bin = SAMPLE_RATE / (SYMBOL * size)
    most = int(_WHOLE_HZ / per_bin)
    turns = np.fft.fft(even, size, axis=0)[np.r_[-most:most + 1]]
    power = np.abs(np.fft.fft(turns, 512, axis=1)[:, _WHOLE_DELAYS]) ** 2
    i, j = np.unravel_index(power.argmax(), power.shape)
    if power[i, j] < _TOGETHER * np.sum(np.abs(turns[i]) ** 2):
        return 0., 0., 0.
    fine = 0.
    if 0 < i < 2 * most:
        a, b, c = power[i - 1:i + 2, j]
        fine = .5 * (a - c) / (a - 2 * b + c)
    return (float(power[i, j] / known.size), float((i - most + fine) * per_bin),
            float(-_WHOLE_DELAYS[j]))


def _smooth(known: np.ndarray, whole_share: float = .125, near_share: float = .7) -> bool:
    turn = np.angle(np.sum(known[:-1].conj() * known[1:]))
    steady = known * np.exp(-1j * turn * np.arange(len(known)))[:, None]
    whole = np.abs(steady.mean(axis=0)) ** 2
    scatter = steady.var(axis=0).mean()
    noise = scatter / len(steady)
    signal = whole.mean() - noise
    if signal < whole_share * scatter:
        return False
    delay = np.abs(np.fft.ifft(steady.mean(axis=0), 256)) ** 2
    span = 40
    ring = np.r_[delay[-span:], delay[:span]]
    near = np.convolve(ring, np.ones(span), mode='valid').max() * 256 / known.shape[1]
    return near - noise * span / 256 > near_share * signal


def hadamard(values: np.ndarray) -> np.ndarray:
    out = values.copy()
    step = 1
    while step < len(out):
        out = out.reshape(-1, 2, step)
        out = np.stack((out[:, 0] + out[:, 1], out[:, 0] - out[:, 1]), axis=1)
        out = out.ravel()
        step *= 2
    return out


class SyncFinder:
    HOP, PAD = 24, 384

    def __init__(self, width: int, formats: tuple[int, ...]) -> None:
        self.formats = [format_at(f, width) for f in formats]
        fmt = self.formats[0]
        self.step = (fmt.tone_body + fmt.tone_guard) // self.HOP
        self.span = 16 * (fmt.tone_body + fmt.tone_guard)
        self.half = SAMPLE_RATE / self.PAD
        reach = int(np.ceil(REACH_HZ / self.half))
        self.offsets = np.arange(-reach, reach + 1)
        tones = [sync_tones(f) for f in self.formats]
        self.lo = 2 * min(t.min() for t in tones) - reach
        self.hi = 2 * max(t.max() for t in tones) + reach + 1
        self.tones = tones
        self.at = 0
        self.limit = erlang_threshold(16, 1e-9)

    def reset(self, at: int) -> None:
        self.at = at

    def feed(self, audio: np.ndarray, base: int) -> list[tuple[float, float, Format, float]]:
        self.at = max(self.at, base)
        need = self.span + self.HOP * 2 * self.step
        starts = (base + len(audio) - self.at - need) // self.HOP + 1
        if starts < 2 * self.step:
            return []
        x = audio[self.at - base:]
        hops = starts + 15 * self.step
        seg = np.lib.stride_tricks.sliding_window_view(x, 192)[::self.HOP][:hops]
        energy = np.abs(np.fft.rfft(seg * np.hanning(194)[1:-1], self.PAD, axis=1)) ** 2
        energy = energy[:, self.lo:self.hi]
        level = np.maximum(running_mean(energy.mean(axis=1)[None, :], self.step)[0], 1e-30)
        energy = np.minimum(energy / level[:, None], 6.)
        hits = []
        rows = np.arange(starts)[:, None] + self.step * np.arange(16)
        for fmt, tones in zip(self.formats, self.tones):
            scores = np.stack([energy[rows, 2 * tones + d - self.lo].sum(axis=1)
                               for d in self.offsets])
            best = scores.max(axis=0)
            for i in np.flatnonzero(best > self.limit):
                near = best[max(0, i - self.step):i + self.step + 1]
                if best[i] < near.max():
                    continue
                d = int(scores[:, i].argmax())
                hits.append((self.at + int(i) * self.HOP, self.offsets[d] * self.half, fmt,
                             float(best[i])))
        self.at += int(starts) * self.HOP
        hits.sort(key=lambda h: -h[3])
        best: list = []
        for h in hits:
            if all(abs(h[0] - b[0]) > self.span for b in best):
                best.append(h)
        return sorted((self._refine(h, audio, base) for h in best), key=lambda h: h[0])

    def _refine(self, hit, audio, base):
        start, hz, fmt, score = hit
        tones = sync_tones(fmt)
        x = analytic(audio[max(0, int(start) - base - 200):int(start) - base + self.span + 200])
        origin = max(0, int(start) - base - 200) + base
        step = fmt.tone_body + fmt.tone_guard
        best = None
        for shift in range(-48, 49, 8):
            at = int(start) + shift - origin
            if at < 0 or at + self.span > len(x):
                continue
            seg = x[at + step * np.arange(16)[:, None] + np.arange(step)]
            n = np.arange(step)
            seg = seg * np.exp(-2j * np.pi * tones[:, None] / fmt.tone_body * n)
            for fine in np.arange(-32, 33, 4):
                e = np.abs(np.sum(seg * np.exp(-2j * np.pi * (hz + fine) * n / SAMPLE_RATE),
                                  axis=1)) ** 2
                total = float(e.sum())
                if best is None or total > best[0]:
                    best = total, start + shift, hz + fine
        return (best[1], best[2], fmt, score) if best else hit
