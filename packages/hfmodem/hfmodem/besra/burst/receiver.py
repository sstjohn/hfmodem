# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Streaming reception: audio in, checked words out."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .acquire import Heading, HeadingFinder, SyncFinder
from .code import SCRAMBLE, stream_code
from .demod import (analytic, carriers_of, cell_llr, group_grid, interpolate, mix,
                    row_noise, spread_words, tone_energy, tone_llr)
from .formats import SAMPLE_RATE, SYMBOL, Format, synced_ids
from .waveform import crest_error, group_cells, pilots
from . import wire

log = logging.getLogger(__name__)

_CREST_RATIOS = (1.2, 1.35, 1.6, 1.9, 2.3, 2.8)
# A heading may claim 64 words, which can be 25 minutes. A frame is held to its
# announced end up to _SENT_S, whatever it fades to, and past that only while words
# were read and it can still be heard.
_SENT_S, _LONGEST_S = 30., 50.
# Long words, of up to 29 s, name their count themselves. Until one is read, the
# frame goes on while the next word can be heard.
_LONG_WORDS = 4
# Interference can hold the opening tones of a frame. It then goes on, but stands out no more
# where the frame has its tones than half a tone later: by how many standard errors tones
# must in a whole word that cannot be read. A fade takes the level down with the tones, below
# this share of the opening's.
_TONES_IN_WORD, _FADED = 3., .3
# Later words leave the opening silent. A carrier has level but no symbol timing,
# and shorter looks lose words weakened by a fade.
_TIMING_S, _TIMING_ERRORS = 10, 5.
_SILENT_ROWS = 210
_EASED_LLR = 8.


@dataclass
class Word:
    index: int
    body: bytes | None
    llr: np.ndarray


@dataclass
class Frame:
    fmt: Format
    value: int
    start: float
    hz: float
    count: int | None
    words: list[Word] = field(default_factory=list)
    snr: float = float('nan')
    path_snr: float = float('nan')
    end: float = 0.
    done: bool = False
    faint: bool = False         # its heading was not certain, and it counts only if it reads
    fading: bool = False

    @property
    def good(self) -> int:
        return sum(w.body is not None for w in self.words)


def decode_word(fmt: Format, llr: np.ndarray, session: int) -> bytes | None:
    code = stream_code(fmt.k, fmt.n)
    bits = code.decode(llr)
    if bits is None:
        # Peak limiting in the transmitter leaves a few bits wrong and as sure as the right
        # ones, however strong the signal. The checks turn them once all are less sure.
        bits = code.decode(np.clip(llr, -_EASED_LLR, _EASED_LLR))
    if bits is None:
        return None
    body = np.packbits(bits ^ SCRAMBLE[:fmt.k]).tobytes()
    return body if wire.checks(fmt, body, session) else None


def combine(kept: list[np.ndarray], fmt: Format, word: Word, session: int) -> bytes | None:
    """A word that could not be read, taken together with the copies of it in ``kept``."""
    if word.index >= len(kept):
        return None
    total = np.clip(word.llr + kept[word.index], -60, 60)
    body = decode_word(fmt, total, session)
    if body is None:
        word.llr = total
        return None
    # The kept copy may be of another word, which must not be marked as this one.
    sent = 1 - 2. * stream_code(fmt.k, fmt.n).encode(wire.word_bits(body))
    return body if np.dot(word.llr, sent) > 4 * np.linalg.norm(word.llr) else None


class _Reader:
    def __init__(self, found: Heading, session: int, synced: bool) -> None:
        self.session, self.fmt = session, found.fmt
        fmt = self.fmt
        count = 1 if fmt.control else None if fmt.long_word else (found.value >> 5 & 63) + 1
        while count and count > 1 and fmt.seconds(count) > _LONGEST_S:
            count -= 1
        self.frame = Frame(fmt, found.value, found.start, found.hz, count)
        self.at = found.start + (0 if synced else fmt.head_symbols * SYMBOL)
        self.symbol = 0 if synced else fmt.head_symbols
        self.hz = found.hz
        self.sure = 0
        self._timing_end = 0
        self.noise, self.ratio = 0., self._ratio(-20.)
        self._silence: float | None = None
        self._looked = 0
        self._heard: tuple = ()
        self.frame.faint = found.faint
        self.stray = False

    def _group(self) -> int:
        if self.frame.count is None:
            return 1
        return min(self.fmt.group, self.frame.count - len(self.frame.words))

    @property
    def need(self) -> int:
        if self.asks:
            return self.probe()[0]
        return int(self.at) + self.fmt.rows(self._group()) * SYMBOL + 8

    @property
    def asks(self) -> bool:
        return self.frame.count is None and len(self.frame.words) > self.sure

    @property
    def hopeless(self) -> bool:
        return not self.frame.good and (self.stray or self.frame.snr < -13)

    def _tone_rise(self, audio: np.ndarray, first: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        fmt = self.fmt
        step = fmt.tone_body + fmt.tone_guard
        lo = max(first - 512, 0)
        x = analytic(audio[lo:first + (count + 1) * step])
        starts = first - lo + step * np.arange(count)
        on, late = (tone_energy(x, fmt, starts + off, self.hz) for off in (0, step // 2))
        share, other = (e.max(axis=1) / np.maximum(e.sum(axis=1), 1e-30) for e in (on, late))
        return on.sum(axis=1), share - other

    def _goes_on_without_tones(self, audio: np.ndarray, base: int, errors: float) -> bool:
        fmt = self.fmt
        step = fmt.tone_body + fmt.tone_guard
        first = int(self.at) - base
        count = min(16 - (-fmt.n // fmt.bits), (len(audio) - first) // step - 1)
        level, rise = self._tone_rise(audio, first, count)
        if np.mean(level[16:]) < _FADED * np.mean(level[:16]):
            return False
        rise = rise[16:]
        return float(np.mean(rise)) <= errors * float(np.std(rise)) / np.sqrt(len(rise))

    def probe(self) -> tuple[int, int, int]:
        rows = int(np.clip(np.ceil(30 / (self.fmt.carriers * self.ratio ** 2)), 2,
                           40 if self.asks else 10))
        start = int(self.at)
        if self.asks and self.fmt.synced:
            start += 16 * (self.fmt.tone_body + self.fmt.tone_guard)
        return self._timing_end or start + rows * SYMBOL + 96, start, rows

    def _ratio(self, snr: float) -> float:
        if self.fmt.tone:
            snr += 10 * np.log10(2000 / (self.fmt.carriers * SAMPLE_RATE / 512))
        return float(10 ** (np.clip(snr if np.isfinite(snr) else -20, -13, 30) / 10))

    @property
    def ended(self) -> bool:
        """Whether what was read says that nothing more belongs to this transmission."""
        words = self.frame.words
        if not self.frame.good or len(words) != self.frame.count:
            return False
        return not (self.fmt.control and wire.Control.unpack(words[0].body[:18]).joined)

    def follows(self, audio: np.ndarray, base: int) -> bool | None:
        """None while waiting for enough data tones to check their timing."""
        end, start, rows = self.probe()
        if self._timing_end:
            count = (end - start) // (self.fmt.tone_body + self.fmt.tone_guard)
            _, tones = self._tone_rise(audio[:end - base], start - base, count)
            return np.mean(tones) > _TIMING_ERRORS * np.std(tones) / np.sqrt(count)
        x = analytic(audio[start - base - 64:end - base])
        cells = carriers_of(mix(x, self.hz, start - 64), self.fmt.carriers, rows, 64)
        rise = np.clip(.4 * self.ratio ** -.6, .1, .4) * self.ratio
        if self.asks:
            rise = max(rise, 4 / np.sqrt(cells.size))
        heard = float(np.mean(np.abs(cells) ** 2)) > self.noise * (1 + rise)
        if heard and self.asks and self.fmt.synced and not self.frame.good:
            self._timing_end = start + _TIMING_S * SAMPLE_RATE
            return None
        return heard

    def gone(self, audio: np.ndarray, base: int) -> bool:
        """Whether a frame longer than stations send has stopped, or never was one."""
        end = base + len(audio)
        if (self.fmt.long_word or not self.frame.words
                or end - self.frame.start < _SENT_S * SAMPLE_RATE):
            return False
        if self._silence is None:
            return True
        if (end - self._looked < SAMPLE_RATE
                or len(audio) < _SILENT_ROWS * SYMBOL + 96):
            return False
        self._looked = end
        x = audio[-_SILENT_ROWS * SYMBOL - 96:]
        cells = carriers_of(mix(analytic(x), self.hz, end - len(x)), self.fmt.carriers,
                            _SILENT_ROWS, 32)
        return float(np.mean(np.abs(cells) ** 2)) < self._silence

    def step(self, audio: np.ndarray, base: int) -> list[Word]:
        self._timing_end = 0
        size = self._group()
        rows = self.fmt.rows(size)
        toneless = (self.fmt.synced and not self.frame.words
                    and self._goes_on_without_tones(audio, base, _TONES_IN_WORD))
        lo = max(int(self.at) - base - 512, 0)
        x = analytic(audio[lo:int(self.at) - base + rows * SYMBOL + 512])
        hz, at = self.hz, self.at
        origin = lo + base
        if self.fmt.tone:
            llrs, snr = self._tones(x, origin, rows)
        else:
            llrs, snr = self._cells(x, origin, size, rows)
        done = len(self.frame.words)
        out = []
        for i, llr in enumerate(llrs):
            out.append(Word(done + i, decode_word(self.fmt, llr, self.session), llr))
        self.stray = toneless and not any(w.body for w in out)
        if not any(w.body for w in out):
            self.hz, self.at = hz, at       # what was measured may have been noise
        self.frame.words += out
        self.frame.snr = snr if np.isnan(self.frame.snr) else self.frame.snr
        path = float('nan')
        if not np.isnan(snr):
            self.frame.snr = .5 * (self.frame.snr + snr)
            path = snr + (0. if self.fmt.tone else self._clipping([w.body for w in out]))
            before = self.frame.path_snr
            self.frame.path_snr = path if np.isnan(before) else .5 * (before + path)
        self.at += rows * SYMBOL
        self.symbol += rows
        self.frame.end = self.at
        cells = carriers_of(mix(x, self.hz, origin), self.fmt.carriers, rows,
                            min(self.at - origin, len(x)) - rows * SYMBOL)
        power = np.mean(np.abs(cells) ** 2, axis=1)
        if not self.fmt.tone and rows >= 24:
            # Two symbols are 95 ms apart. A weak steady signal has little
            # variation across that interval once the carriers are averaged.
            self.frame.fading = np.mean(np.abs(power[2:] - power[:-2])) > .5 * power.mean()
        if not np.isnan(snr):
            self.ratio = self._ratio(snr)
        # At the least ratio there was nothing but noise.
        self.noise = float(np.mean(power)) / (1 + (self.ratio if snr > -13 else 0))
        ratio = self._ratio(path)
        if any(w.body for w in out) and ratio > .3:
            self._silence = float(np.mean(power)) / (1 + ratio) * (1 + min(.4 * ratio, 1))
        if self.fmt.long_word and out[0].body is not None:
            word = wire.unpack_data(self.fmt, out[0].body)
            if word is not None and word.count >= len(self.frame.words):
                self.frame.count = word.count
        self.frame.done = len(self.frame.words) >= (self.frame.count or _LONG_WORDS)
        return out

    def _cells(self, x, origin, size, rows):
        fmt = self.fmt
        count = fmt.data_carriers
        g = group_grid(fmt, size)
        value = pilots(self.session, count, self.symbol, rows)
        known = g.pilot
        start = self.at - origin
        y = carriers_of(mix(np.pad(x, (0, 600)), self.hz, origin), count, rows, start)
        seen = np.where(known, y * value.conj(), 0)
        turn, tilt, drift = _track(seen, known)
        self.hz += turn
        if abs(turn) > .02 or abs(drift) * rows > 2 or abs(tilt) > 2:
            shifted = mix(np.pad(x, (0, 600)), self.hz, origin)
            parts = []
            for lo in range(0, rows, 8):
                n = min(8, rows - lo)
                at = start + lo * SYMBOL + tilt + drift * (lo + n / 2)
                parts.append(carriers_of(shifted, count, n, at))
            y = np.concatenate(parts)
            seen = np.where(known, y * value.conj(), 0)
            self.at += tilt + drift * rows
        noise = _noise(seen, known)
        channel, error = interpolate(y, known, value, noise)
        if fmt.bits > 2:
            error = row_noise(y, channel, error, ~known, fmt.bits)
        cells = (g.row, g.carrier)
        soft = cell_llr(y[cells], channel[cells], error[cells], fmt.bits)
        self._heard = y, channel, ~known
        power = np.mean(np.abs(channel) ** 2)
        snr = 10 * np.log10(max(power / np.mean(error), 1e-3))
        return spread_words(fmt, np.clip(soft, -40, 40), size), snr

    def _clipping(self, bodies: list[bytes | None]) -> float:
        if None in bodies:
            return 0.
        fmt, (y, channel, data) = self.fmt, self._heard
        code = stream_code(fmt.k, fmt.n)
        sent = group_cells(fmt, [code.encode(
            np.unpackbits(np.frombuffer(b, np.uint8), count=fmt.k) ^ SCRAMBLE[:fmt.k])
            for b in bodies], self.session, self.symbol)
        some = slice(None, None, max(1, len(sent) // 48))
        sent, y, channel, data = sent[some], y[some], channel[some], data[some]
        error = (y - channel * sent)[data]
        total = np.vdot(error, error).real
        share = 0.
        for ratio in _CREST_RATIOS:
            made = (channel * crest_error(sent, ratio))[data]
            match = np.vdot(made, error).real
            if match > 0:
                share = max(share, match ** 2 / (np.vdot(made, made).real * total))
        return float(-10 * np.log10(max(1 - share, 1e-2)))

    def _tones(self, x, origin, rows):
        fmt = self.fmt
        step = fmt.tone_body + fmt.tone_guard
        lead = 16 * step if fmt.synced else 0
        count = -(-fmt.n // fmt.bits)
        starts = np.round(self.at - origin).astype(int) + lead + step * np.arange(count)
        x = np.pad(x, (0, max(0, starts[-1] + step + 8 - len(x))))
        energy = tone_energy(x, fmt, starts, self.hz)
        soft = tone_llr(energy, fmt.bits)
        top = energy.max(axis=1)
        rest = (energy.sum(axis=1) - top) / (fmt.tones - 1)
        bias = np.sum(1 / np.arange(1, fmt.tones + 1))
        ratio = max(np.mean(top) / max(np.mean(rest), 1e-30) - bias, 1e-3)
        snr = 10 * np.log10(ratio * (SAMPLE_RATE / fmt.tone_body) / 2000.)
        return spread_words(fmt, np.clip(soft, -40, 40), 1), snr


def _track(seen: np.ndarray, known: np.ndarray):
    rows, count = seen.shape
    body = slice(0, rows - 1) if rows > 1 else slice(0, rows)
    s, k = seen[body], known[body]
    n = len(s)
    turn = 0.
    if n > 6:
        lag3 = np.sum(s[:-3].conj() * s[3:] * (k[:-3] & k[3:]))
        turn = np.angle(lag3) / (2 * np.pi * 3 * SYMBOL / SAMPLE_RATE)
        for lag in (12, 48):
            if n > 2 * lag:
                spin = np.exp(-2j * np.pi * turn * SYMBOL / SAMPLE_RATE * np.arange(n))
                fixed = s * spin[:, None]
                r = np.sum(fixed[:-lag].conj() * fixed[lag:] * (k[:-lag] & k[lag:]))
                weight = np.sum(np.abs(fixed[:-lag]) * np.abs(fixed[lag:]) * (k[:-lag] & k[lag:]))
                if abs(r) > .4 * weight:
                    turn += np.angle(r) / (2 * np.pi * lag * SYMBOL / SAMPLE_RATE)
    s = s * np.exp(-2j * np.pi * turn * SYMBOL / SAMPLE_RATE * np.arange(n))[:, None]
    blocks, centres, weights = [], [], []
    size = 24
    for lo in range(0, max(n - 2, 1), size):
        part, mask = s[lo:lo + size], k[lo:lo + size]
        acc = 0j
        for c in range(2, count - 4, 4):
            a = part[:, c][mask[:, c]].sum()
            b = part[:, c + 4][mask[:, c + 4]].sum()
            acc += np.conj(a) * b
        blocks.append(acc)
        centres.append(lo + min(size, len(part)) / 2)
        weights.append(abs(acc))
    whole = sum(blocks)
    if not abs(whole):
        return turn, 0., 0.
    base = np.angle(whole)
    delays = -(base + np.angle(np.array(blocks) * np.exp(-1j * base))) * 512 / (2 * np.pi * 4)
    delays = np.asarray(delays)
    drift = 0.
    tilt = float(np.average(delays, weights=weights))
    if len(blocks) > 3:
        drift, at0 = np.polyfit(centres, delays, 1, w=np.sqrt(weights))
        if abs(drift) * rows > 60:
            drift = 0.
        else:
            tilt = float(at0)
    if abs(tilt) > 40:
        tilt = 0.
    return float(turn), float(tilt), float(drift)


def _noise(seen: np.ndarray, known: np.ndarray) -> float:
    rows = len(seen)
    if rows > 6:
        both = known[:-3] & known[3:]
        diff = np.abs(seen[3:] - seen[:-3])[both] ** 2 / 2
    else:
        both = known[:, 1:] & known[:, :-1]
        diff = np.abs(seen[:, 1:] - seen[:, :-1])[both] ** 2 / 2
        if not diff.size:
            both = known[:, 4:] & known[:, :-4]
            diff = np.abs(seen[:, 4:] - seen[:, :-4])[both] ** 2 / 2
    total = float(np.mean(np.abs(seen[known]) ** 2))
    return float(np.clip(np.mean(diff) if diff.size else total / 2, total * 1e-5, total)) + 1e-12


class BurstReceiver:
    def __init__(self, width: int, session: int, *, formats: set[int] | None = None,
                 synced: tuple[int, ...] | None = None) -> None:
        self.width, self.session, self._formats = width, session, formats
        self._heads = HeadingFinder(width, session, formats=formats)
        synced = synced_ids(width) if synced is None else synced
        self._sync = SyncFinder(width, synced) if synced else None
        self._sync_hits: list = []
        self._x = np.empty(0, dtype=np.float32)
        self._base = 0
        self._reader: _Reader | None = None
        self._last: _Reader | None = None
        self._beside: BurstReceiver | None = None
        self._held: list = []

    @property
    def busy(self) -> bool:
        return self._reader is not None or self._last is not None

    def restart(self, at: int) -> None:
        self._x = np.empty(0, dtype=np.float32)
        self._base = at
        self._reader = self._last = self._beside = None
        self._heads.reset(at)
        self._sync_hits.clear()
        if self._sync:
            self._sync.reset(at)

    def push(self, audio: np.ndarray, at: int) -> list[tuple[str, Frame, list[Word]]]:
        """Yields ('begin' | 'words' | 'end' | 'over', frame, new words)."""
        end = self._base + len(self._x)
        if at != end:
            if at < end or at > end + SAMPLE_RATE:
                self.restart(at)
            else:
                self._x = np.pad(self._x, (0, at - end))
        self._x = np.concatenate((self._x, np.asarray(audio, dtype=np.float32)))
        events: list = []
        while self._advance(events):
            pass
        if self._beside:
            self._hear_beside(events)
        self._trim()
        return events

    def _hear_beside(self, events: list) -> None:
        """The opening tones of a long word may be interference, and the word lasts 29 s. Until
        one is read, other frames are looked for in the same audio, and one that reads takes
        its place."""
        beside = self._beside
        end = beside._base + len(beside._x)
        self._held += beside.push(self._x[end - self._base:], end)
        frame = next((f for _, f, _ in self._held if f.good), None)
        if frame is None:
            return
        false = self._reader.frame
        false.words.clear()
        false.done = True
        first = next(i for i, e in enumerate(self._held) if e[1] is frame)
        events += [('end', false, []), *self._held[first:]]
        self._x, self._base, self._heads = beside._x, beside._base, beside._heads
        self._reader, self._last, self._beside = beside._reader, beside._last, None
        self._sync_hits = beside._sync_hits
        self._sync.reset(beside._sync.at if beside._sync else self._base)

    def _advance(self, events) -> bool:
        end = self._base + len(self._x)
        reader = self._reader
        if reader is not None:
            if len(reader.frame.words) == reader.frame.count:
                self._finish(events)
                return True
            if end < reader.need:
                if not reader.gone(self._x, self._base):
                    return False
                hopeless = reader.frame.faint
            elif reader.asks:
                follows = reader.follows(self._x, self._base)
                if follows is None:
                    return True
                if follows:
                    reader.sure = len(reader.frame.words)
                    return True
                hopeless = reader.hopeless
            else:
                words = reader.step(self._x, self._base)
                if not reader.frame.good and (reader.frame.faint
                                              or reader.fmt.control and reader.stray):
                    reader.frame.words.clear()
                    self._finish(events, True)
                    return True
                if reader.frame.good:
                    self._beside = None
                events.append(('words', reader.frame, words))
                hopeless = reader.hopeless
                if reader.frame.done or reader.stray or hopeless and not reader.asks:
                    self._finish(events, hopeless)
                return True
            self._finish(events, hopeless)
            self._last = None
            if not hopeless:
                events.append(('over', reader.frame, []))
            return True
        if self._last is not None and end >= self._last.probe()[0]:
            last = self._last
            follows = not last.ended and last.follows(self._x, self._base)
            if follows is None:
                return True
            self._last = None
            if not follows:
                events.append(('over', last.frame, []))
        self._heads.feed(self._x, self._base)
        if self._sync:
            self._sync_hits += self._sync.feed(self._x, self._base)
        found = self._heads.resolve(self._x, self._base)
        synced = False
        if self._sync_hits and found is None and any(
                c[0] < self._sync_hits[0][0] for c in self._heads.candidates):
            return False                    # it may be data after a heading still being read
        if self._sync_hits and (found is None or self._sync_hits[0][0] < found.start):
            start, hz, fmt, score = self._sync_hits[0]
            found, synced = Heading(start, hz, fmt, fmt.id, score), True
        if found is None:
            return False
        self._reader = _Reader(found, self.session, synced)
        self._last = None
        self._sync_hits.clear()
        if self._reader.fmt.synced and self._reader.fmt.long_word:
            self._held = []
            self._beside = BurstReceiver(self.width, self.session, formats=self._formats, synced=
                                         tuple(f.id for f in self._sync.formats if f.control))
            self._beside.restart(int(start) + SYMBOL)
        events.append(('begin', self._reader.frame, []))
        return True

    def _finish(self, events, hopeless: bool = False) -> None:
        reader, self._reader, self._beside = self._reader, None, None
        reader.frame.done = True
        events.append(('end', reader.frame, []))
        resume = int(reader.frame.end) - 40
        if hopeless:
            resume = int(reader.frame.start) + SYMBOL
        else:
            self._last = reader
        resume = max(resume, self._base)
        self._heads.reset(resume)
        self._sync_hits.clear()
        if self._sync:
            self._sync.reset(resume)

    def _trim(self) -> None:
        if self._reader is not None or self._last is not None:
            keep = min(int((self._reader or self._last).at),
                       self._base + len(self._x) - _SILENT_ROWS * SYMBOL) - 1024
        else:
            keep = self._heads.next_start - self._heads.KEEP - 1024
        drop = min(keep - self._base, len(self._x))
        if drop > SAMPLE_RATE:
            self._x = self._x[drop:]
            self._base += drop
