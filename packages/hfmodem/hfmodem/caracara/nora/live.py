# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Follow overs in arbitrary blocks of real or analytic 8 kHz samples."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import text
from .channel import Frame, Tracker
from .sync import BLOCK, DELAY, STEP, FrontEnd, Search
from .tables import Tables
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
    def __init__(self, tables: Tables, on_frame=None, *, longest_s=None):
        """on_frame receives decoder inputs as soon as each frame is equalized."""
        self.tables = tables
        self.on_frame = on_frame
        self._longest_s = longest_s
        self._front = FrontEnd()
        self._search = Search(tables)
        self._pending = np.empty(0)
        self._base = np.empty(0, complex)
        self._first = 0
        self._lock = None
        self.call = self.grid = None

    @property
    def sounding(self):
        return self._lock is not None

    @property
    def duration(self):
        return (self._first + len(self._base) - self._lock.first) * STEP / RATE if self.sounding else 0.

    @property
    def pilots_match(self):
        # SNR on the 800 Hz of carriers should exceed SNR in 3 kHz by
        # about 5.7 dB. An unrelated signal has power but a poor pilot fit.
        margin = [10 * np.log10(np.mean(10 ** f.log_snr)) - f.snr_db
                  for f in self._frames[-12:] if f.kind == 'voice']
        return len(margin) >= 6 and np.median(margin) > 3.5

    def section(self, seconds):
        frames = self._frames[-round(seconds * RATE / FRAME):]
        start = (self._lock.first * STEP - DELAY) / RATE
        end = (frames[-1].sample + FRAME) / RATE
        return Over(start, end, self._locked, False, self.call, self.grid, frames)

    @property
    def has_start(self):
        return self.sounding and self._lock.start

    @property
    def offset_hz(self):
        return self._frames[-1].offset

    @property
    def snr_db(self):
        return self._frames[-1].snr_db if self.sounding and self._frames else None

    def feed(self, samples) -> list[Over]:
        samples = np.concatenate((self._pending, samples))
        whole = len(samples) // FRAME * FRAME
        self._pending = samples[whole:].copy()
        out = []
        for block in samples[:whole].reshape(-1, FRAME):
            self._base = np.r_[self._base, self._front.block(block)]
            if len(self._base) > 20 * BLOCK:
                self._base = self._base[BLOCK:]
                self._first += BLOCK
            if not self.sounding and len(self._base) >= 2 * BLOCK:
                at = self._first + len(self._base) - 2 * BLOCK
                lock = self._search.look(self._base, at)
                if lock:
                    self._begin(lock)
            if self.sounding:
                out.extend(self._read())
                if not self.sounding:
                    # The look-ahead frame can already be the next start.
                    self._search.look(self._base, self._first + len(self._base) - 2 * BLOCK)
        return out

    def _begin(self, lock):
        self._lock = lock
        self._tracker = Tracker(self.tables, lock.offset)
        self._locked = (self._first + len(self._base)) * STEP / RATE
        self._number = self._quiet = 0
        self._frames = []
        self._last_id = -10
        self._last_voice = None
        self.call = self.grid = None
        self._soft = np.zeros(108)

    def _read(self, final=False):
        lock = self._lock
        while True:
            i = self._number
            history = min(i, 15)
            at = lock.first + i * BLOCK + self._tracker.shift
            begin = at - history * BLOCK - self._first
            end = at + (1 if final else 2) * BLOCK - self._first
            if end > len(self._base):
                return []
            x = self._base[max(0, begin):end]
            if begin < 0:
                x = np.pad(x, (-begin, 0))
            row = self._tracker.read(x, lock.parity + i - history, history, at * STEP - DELAY)
            self._number += 1
            if i == 0 and lock.start:
                continue
            self._accept(row)
            self._quiet = 0 if row.present else self._quiet + 1
            signs = sum(f.kind == 'end' for f in self._frames[-4:])
            if len(self._frames) >= 4 and signs >= 2 and self._frames[-4].kind == 'end':
                return self._close(True)
            if self._quiet >= 15 or (self._longest_s and i * FRAME >= self._longest_s * RATE):
                return self._close(False)

    def _accept(self, row):
        if row.soft is not None:
            self._soft += row.soft
            message = text.decode(self._soft)
            if message:
                self.call, self.grid = message
            repeat = self._number - self._last_id <= 4 and self._last_voice is not None
            self._last_id = self._number
            if repeat:
                values = np.tile(self._last_voice.values[-1], (4, 1))
                snr = np.tile(self._last_voice.log_snr[-1], (4, 1))
            else:
                values = np.zeros_like(row.values)
                snr = np.full_like(row.log_snr, -2.)
            row = replace(row, values=values, log_snr=snr)
        elif row.present:
            self._last_voice = row
        else:
            row = replace(row, kind='missing', values=np.zeros_like(row.values),
                          log_snr=np.full_like(row.log_snr, -2.))
        self._frames.append(row)
        if self.on_frame:
            self.on_frame(row)

    def _close(self, ended):
        start = max(0, self._lock.first * STEP - DELAY) / RATE
        self._lock = None
        self._search.reset()
        if not self._frames:
            return []
        end = (self._frames[-1].sample + FRAME) / RATE
        return [Over(start, end, self._locked, ended, self.call, self.grid, self._frames)]

    def finish(self) -> list[Over]:
        """Drain a recording, including the frame with no following pilots."""
        out = []
        if len(self._pending):
            out.extend(self.feed(np.zeros(FRAME - len(self._pending))))
        if self.sounding:
            out.extend(self._read(final=True))
        if self.sounding:
            out.extend(self._close(sum(f.kind == 'end' for f in self._frames[-4:]) >= 2))
        return out
