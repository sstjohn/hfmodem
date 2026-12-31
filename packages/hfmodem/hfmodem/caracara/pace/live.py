# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Follow PACE overs in arbitrary blocks of real or analytic 8 kHz samples."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import fftconvolve

from ..nora.sync import BASE, BLOCK, DELAY, STEP, FrontEnd
from ..ofdm import subtract_lines
from . import sync, text
from .channel import Frame, Tracker
from .waveform import FRAME, PULSE, RATE

# The share of the power on the known symbols. Wrong timing averages about .35; weak
# signals on the right timing stay above .45 but for deep fades.
_DOUBTFUL = .42
_WRONG = .38


@dataclass(frozen=True)
class Over:
    start: float
    end: float
    locked: float
    ended: bool
    call: str | None
    grid: str | None
    frames: list[Frame]


class Listener:
    def __init__(self, on_frame=None, *, longest_s=None):
        self.on_frame = on_frame
        self._longest_s = longest_s
        self._front = FrontEnd()
        self._pending = np.empty(0)
        self._base = self._raw = np.empty(0, complex)
        self._first = self._search_from = self._next = 0
        self._lock = None
        self._station = text.Station()
        self._frames = []

    @property
    def call(self):
        return self._station.call

    @property
    def grid(self):
        return self._station.grid

    @property
    def sounding(self):
        return self._lock is not None

    @property
    def duration(self):
        return (self._first + len(self._base)) / BASE - self._start if self.sounding else 0.

    @property
    def has_start(self):
        return self.sounding and self._lock.start

    @property
    def confined(self):
        return self.sounding and self._lock.confined

    @property
    def pilots_match(self):
        return self.sounding and sum(f.present for f in self._frames[-8:]) >= 5

    @property
    def offset_hz(self):
        return self._frames[-1].offset

    @property
    def snr_db(self):
        return self._frames[-1].snr_db if self.sounding and self._frames else None

    def section(self, seconds):
        frames = self._frames[-max(1, round(seconds * RATE / FRAME)):]
        end = (frames[-1].sample + FRAME) / RATE if frames else self._start
        return Over(self._start, end, self._locked, False, self.call, self.grid, frames)

    def feed(self, samples) -> list[Over]:
        samples = np.concatenate((self._pending, samples))
        whole = len(samples) // FRAME * FRAME
        self._pending = samples[whole:].copy()
        out = []
        for block in samples[:whole].reshape(-1, FRAME):
            raw = self._front.mix(block)
            self._base = np.r_[self._base, subtract_lines(raw)]
            self._raw = np.r_[self._raw, raw]
            if len(self._base) > 42 * BLOCK:
                self._base = self._base[BLOCK:]
                self._raw = self._raw[BLOCK:]
                self._first += BLOCK
            if self.sounding:
                out.extend(self._read())
            if self.sounding:
                out.extend(self._doubt())
            if not self.sounding:
                self._search()
                if self.sounding:
                    out.extend(self._read())
        return out

    def _search(self):
        end = self._first + len(self._base)
        if len(self._base) < 3 * BLOCK:
            return
        lock = None
        self._next = max(self._next, self._first, self._search_from // BLOCK * BLOCK)
        while self._next + 3 * BLOCK <= end:
            start = self._next
            self._next += BLOCK
            lock = sync.opening(self._slice(start, start + 3 * BLOCK), start)
            if lock and lock.first - 2 * BLOCK >= self._search_from:
                break
            lock = None
        if not lock:
            lock = self._late(self._search_from)
        if lock and lock.first >= self._search_from:
            self._take(lock)

    def _late(self, since):
        end = self._first + len(self._base)
        n = min(36, (end - max(self._first, since)) // BLOCK - 1)
        if end % (6 * BLOCK) != BLOCK or n < 6:
            return None
        start = end - (n // 6 * 6 + 1) * BLOCK
        return sync.late(self._base[start - self._first:], start)

    def _doubt(self):
        """Look again when the known symbols are not where this lock puts them."""
        if self._tracker.match >= _DOUBTFUL:
            self._doubted = 0
            return []
        self._doubted += 1
        end = self._first + len(self._base)
        lock = sync.opening(self._slice(end - 3 * BLOCK, end), end - 3 * BLOCK) or self._late(self._first)
        if not lock:
            return self._close(False) if self._doubted >= 36 and self._tracker.match < _WRONG else []
        apart = lock.first - self._lock.first - self._tracker.shift
        blocks = round(apart / BLOCK)
        if abs(apart - blocks * BLOCK) <= 20 and (lock.phase - self._lock.phase - blocks) % 6 == 0:
            self._tracker.match = .6
            return []
        out = self._close(False)
        skip = max(0, -((lock.first - self._search_from) // BLOCK))
        self._take(replace(lock, first=lock.first + skip * BLOCK, phase=(lock.phase + skip) % 6,
                           start=lock.start and not skip))
        return out + self._read()

    def _take(self, lock):
        self._lock = lock
        self._station = text.Station()
        self._tracker = Tracker(lock.offset)
        self._locked = (self._first + len(self._base)) / BASE
        self._doubted = 0
        first = lock.first - (2 * BLOCK if lock.start else 0)
        self._start = max(0, first * STEP - DELAY) / RATE
        self._quiet = 0
        self._held = None
        self._frames = []
        self._previous = None
        if lock.start:
            self._burst(first - 8 * BLOCK, -1)

    def _slice(self, start, stop, *, raw=False):
        source = self._raw if raw else self._base
        a, b = start - self._first, stop - self._first
        return np.pad(source[max(0, a):b], (max(0, -a), max(0, b - len(source))))

    def _chirps(self, at, size):
        x = self._slice(at, at + size)
        x *= np.exp(-2j * np.pi * self._tracker.offset * np.arange(size) / BASE)
        return fftconvolve(x, PULSE, mode='same')[::4]

    def _burst(self, at, direction, final=False):
        for _ in range(2):
            if at < self._first - 16:
                break
            available = self._first + len(self._base) - at
            if available < 8 * BLOCK - 16:
                if direction > 0 and not final:
                    return available < 2 * BLOCK or text.starts_burst(self._chirps(at, 2 * BLOCK))
                break
            n = text.read_burst(self._chirps(at, 8 * BLOCK))
            if n is None:
                break
            self._station.accept(n)
            if direction > 0:
                self._search_from = at + 8 * BLOCK - 16
            if n < text.FIRST or n >= text.GRID:
                break
            at += direction * 8 * BLOCK
        return False

    def _read(self, final=False):
        end = self._first + len(self._base)
        while self.sounding:
            i = len(self._frames) + int(self._held is not None)
            at = self._lock.first + i * BLOCK + self._tracker.shift
            available = end - at
            if available < (BLOCK - 20 if final else 4 * BLOCK + 72):
                break
            future = min(3, (available + 20) // BLOCK - 1)
            ended = False
            for j in range(min(2, future - 1), -1, -1):
                pos = at + j * BLOCK
                if sync.ending(self._slice(pos - 12, pos + 2 * BLOCK + 12), self._tracker.offset):
                    ended = True
                    future = j - 1
            if future < 0:
                if self._burst(at + 2 * BLOCK, 1, final):
                    break
                return self._close(True)
            history = min(i, 12, max(0, (at - self._first - 72) // BLOCK))
            span = at - history * BLOCK - 72, at + (1 + future) * BLOCK + 72
            x = self._slice(*span)
            frame = self._tracker.read(x, self._lock.phase + i - history, history, at * STEP - DELAY,
                                       raw=self._slice(*span, raw=True))
            expected = ended or (i < 2 and self.has_start)
            is_id = self._station.identify(frame, expected)
            self._flush()
            if not is_id and ((i == 0 and self.has_start) or (ended and future == 1)):
                self._held = frame
            else:
                self._emit(frame, is_id)
            self._quiet = 0 if frame.present else self._quiet + 1
            if self._quiet >= 12 or (self._longest_s and (i + 1) * FRAME >= self._longest_s * RATE):
                return self._close(False)
        return []

    def _flush(self):
        if self._held is not None:
            self._emit(self._held, self._station.matches(self._held))
            self._held = None

    def _emit(self, frame, is_id):
        if is_id and self._previous is not None:
            frame = replace(frame, kind='id', values=self._previous.values, log_snr=self._previous.log_snr)
        elif is_id or not frame.present:
            frame = replace(frame, kind='id' if is_id else 'missing', values=np.zeros_like(frame.values),
                            log_snr=np.full_like(frame.log_snr, -2.))
        else:
            self._previous = frame
        self._frames.append(frame)
        if self.on_frame:
            self.on_frame(frame)

    def _close(self, ended):
        self._flush()
        over = self.section(len(self._frames) * .12)
        stop = self._lock.first + self._tracker.shift + (len(self._frames) + 2 * ended) * BLOCK
        self._search_from = max(self._search_from, stop - 16)
        self._lock = None
        return [replace(over, ended=ended)] if self._frames else []

    def finish(self):
        out = []
        if len(self._pending):
            out.extend(self.feed(np.zeros(FRAME - len(self._pending))))
        if self.sounding:
            out.extend(self._read(final=True))
        if self.sounding:
            out.extend(self._close(False))
        return out
