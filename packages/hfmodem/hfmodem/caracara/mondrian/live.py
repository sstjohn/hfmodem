# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Listen to an arbitrary stream of real or analytic 8 kHz samples."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import text
from .channel import Frame, Tracker
from .sync import BLOCK, DELAY, HOP, STEP, WIDTH, FrontEnd, Search
from .waveform import FRAME, RATE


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
        self._search = Search()
        self._pending = np.empty(0)
        self._base = np.zeros(WIDTH, complex)
        self._first = -WIDTH
        self._lock = None
        self._frames = []
        self.call = self.grid = None

    @property
    def sounding(self):
        return self._lock is not None

    @property
    def duration(self):
        return (self._first + len(self._base) - self._lock.first) * STEP / RATE if self.sounding else 0.

    @property
    def has_start(self):
        return self.sounding and self._start

    @property
    def pilots_match(self):
        return self.sounding and sum(f.present for f in self._frames[-8:]) >= 5

    @property
    def snr_db(self):
        return self._frames[-1].snr_db if self.sounding and self._frames else None

    def section(self, seconds):
        frames = self._frames[-max(1, round(seconds * RATE / FRAME)):]
        start = max(0, self._lock.first * STEP - DELAY) / RATE
        end = (frames[-1].sample + FRAME) / RATE if frames else start
        return Over(start, end, self._locked, False, self.call, self.grid, frames)

    def feed(self, samples) -> list[Over]:
        samples = np.concatenate((self._pending, samples))
        size = HOP * STEP
        whole = len(samples) // size * size
        self._pending = samples[whole:].copy()
        out = []
        for block in samples[:whole].reshape(-1, size):
            self._base = np.r_[self._base, self._front.block(block)]
            if len(self._base) > 20 * BLOCK:
                self._base = self._base[BLOCK:]
                self._first += BLOCK
            if self.sounding:
                out.extend(self._read())
            if not self.sounding:
                first = self._first + len(self._base) - HOP - WIDTH
                lock = self._search.look(self._base[-HOP - WIDTH:], first)
                if lock:
                    self._begin(lock)
                    out.extend(self._read())
        return out

    def _begin(self, lock):
        self._lock = lock
        self._tracker = Tracker(lock.offset)
        self._locked = (self._first + len(self._base)) * STEP / RATE
        self._quiet = 0
        self._checked = -1
        self._frames = []
        self.call = self.grid = None
        self._soft = np.zeros((text.FRAMES, 3))
        at = lock.first - self._first
        before = self._base[max(0, at - BLOCK):at]
        after = self._base[at:at + BLOCK]
        # There is no distinct opening word. Only claim a start on a rising even pilot.
        rising = len(before) < WIDTH or np.mean(abs(before) ** 2) < .8 * np.mean(abs(after) ** 2)
        self._start = lock.parity == 0 and rising

    def _read(self):
        while True:
            i = len(self._frames)
            parity = self._lock.parity + i
            at = self._lock.first + i * BLOCK + self._tracker.shift - self._first
            available = len(self._base) - at
            if i and self._checked != i and available >= 3 * WIDTH - 8:
                self._checked = i
                if self._tracker.ended(self._base[at:], parity):
                    return self._close(True)
            if available < BLOCK + WIDTH:
                return []
            history = min(i, 6, at // BLOCK)
            x = self._base[at - history * BLOCK:at + BLOCK + WIDTH]
            row = self._tracker.read(x, parity - history, (at + self._first) * STEP - DELAY)
            self._frames.append(row)
            self._soft[i % text.FRAMES] += row.soft
            if not self.call and i + 1 >= text.FRAMES and (i + 1) % 8 == 0:
                message = text.decode(self._soft)
                if message:
                    self.call, self.grid = message
            if self.on_frame:
                self.on_frame(row)
            self._quiet = 0 if row.present else self._quiet + 1
            if self._quiet >= 11 or (self._longest_s and (i + 1) * FRAME >= self._longest_s * RATE):
                return self._close(False)

    def _close(self, ended):
        start = max(0, self._lock.first * STEP - DELAY) / RATE
        self._lock = None
        self._search = Search()
        if not self._frames:
            return []
        end = (self._frames[-1].sample + FRAME) / RATE
        return [Over(start, end, self._locked, ended, self.call, self.grid, self._frames)]

    def finish(self) -> list[Over]:
        out = []
        if len(self._pending):
            out.extend(self.feed(np.zeros(HOP * STEP - len(self._pending))))
        if self.sounding:
            out.extend(self._close(False))
        return out
