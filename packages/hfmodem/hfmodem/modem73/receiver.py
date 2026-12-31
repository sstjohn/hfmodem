# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Continuous acquisition with a bounded history and independent frame deadlines."""
from dataclasses import dataclass

import numpy as np

from . import access, demod, search
from .format import MODES
from .grid import anchors, pilots
from .search import DELAY, STEP


@dataclass(frozen=True)
class Frame:
    payload: bytes
    format: str
    call: str | None
    snr: float
    time: float


@dataclass
class _Lock:
    kind: int | str
    start: int
    hz: float
    due: int
    index: int = 0
    header: tuple | None = None
    delivered: bool = False
    confirmed: bool = False
    score: float = 0.


_ROBUST = {32: (12, 5, 11, 0, 6, 10, 1, 7, 2), 8: (8, 3, 9, 4)}
_LENGTH = {32: 480, 8: 480, "O": 1600, "M": 1920, "access": 2040}


def _confirmed(x, hz, width, rows):
    grid = demod._spectra(x[380:360+rows*120], hz, 80, 120, rows, width)
    pilot = grid[::4] * pilots(width)[:len(grid[::4])]
    # Give a single loud symbol no more weight than the rest of the run.
    pilot /= np.maximum(np.linalg.norm(pilot, axis=1, keepdims=True), 1e-12)
    agreement = abs(np.vdot(pilot[:-1], pilot[1:])) / (len(pilot)-1)
    return agreement >= (.33 if rows == 65 else .22)


def _end(x, hz, width):
    grid = demod._spectra(x[20:], hz, 80, 120, 2, width)
    anchor = anchors(width)[2] * np.exp(-.5j*np.pi*np.arange(-width//2, width//2))
    power = abs(np.vdot(grid[0], grid[1]))
    return power > .38 * np.vdot(grid, grid).real and abs(grid @ anchor.conj()).max()**2 > power*width*.15


class Receiver:
    """Feed arbitrary mono chunks. Times are seconds from the first input sample."""

    def __init__(self):
        self._front = search.Baseband()
        self._buffer = np.empty(0, np.complex64)
        self._base = 0
        self._scan = dict.fromkeys(_LENGTH, 0)
        self._locks = []
        self._last_tone = -1920
        self._hold = 0
        self._energy = 0
        self._poll = 600
        self.last_station = None
        self._lead_end = -1

    @property
    def time(self):
        return self._front.count/48000

    @property
    def busy_until(self):
        active = []
        for lock in self._locks:
            if lock.delivered:
                longer = MODES["R7" if lock.index == 4 else "R2"]
                active.append(lock.start + longer.samples//8 + 6000)
            elif lock.header or lock.confirmed and lock.start > self._lead_end:
                active.append(lock.due + 6000)
        return max(self._hold, self._energy, *active)/6000

    @property
    def busy(self):
        return self.time < self.busy_until

    def _acquire(self, stop):
        for kind, n in _LENGTH.items():
            while self._scan[kind] + n + STEP <= stop:
                start = self._scan[kind]
                i = start-self._base
                self._scan[kind] += STEP
                if kind == "access":
                    detected = access.detect(self._buffer[i:i+n+STEP])
                    if detected:
                        self.last_station, end = detected
                        self._lead_end = start+end+960
                        self._hold = max(self._hold, start+end+9000)
                    continue
                if kind == "M":
                    x = self._buffer[i:i+n+STEP]
                    for q, offset, hz in search.tones(x):
                        offset, hz = search.refine_tones(x, q, offset, hz)
                        t = int(start+offset)
                        self._locks.append(_Lock(q, t, hz, t+138*192-24))
                    continue
                found = search.matched(self._buffer[i:i+n+STEP-2], kind)
                if found is None:
                    continue
                offset, hz, score = found
                t = int(start+offset)
                nearby = next((lock for lock in self._locks
                               if lock.kind == kind and abs(t-lock.start) < n//2), None)
                if nearby:
                    if nearby.score >= score or nearby.header or nearby.confirmed:
                        continue
                    self._locks.remove(nearby)
                if kind == "O":
                    if t >= 12:
                        self._locks.append(_Lock(kind, t, hz, t+2420, score=score))
                else:
                    self._locks.append(_Lock(kind, t, hz, t+360+120*22, score=score))

    def _advance(self, lock, out):
        start = lock.start
        i = start-self._base
        hz = lock.hz
        kind = lock.kind
        call = None
        if kind == "O":
            x = self._buffer[i-12:]
            if lock.header is None:
                header = demod.metadata(x[:2420], hz)
                if not header or header[1] is None:
                    return False
                lock.header = header
                lock.due = start+2420+header[0].rows*820
                return True
            mode, call, hz, prior = lock.header
            data, snr = demod.ofdm(x[2440:lock.due-start], hz, mode, prior)
        elif kind in _ROBUST:
            if not lock.confirmed:
                if not _confirmed(self._buffer[i:], hz, kind, 22):
                    return False
                lock.confirmed = True
                if kind == 8:
                    lock.due = start+360+120*65
                    return True
            if kind == 8 and lock.due == start+360+120*65:
                if not _confirmed(self._buffer[i:], hz, kind, 65):
                    return False
                lock.due = start+360+120*MODES["R8"].rows
                return True
            if lock.delivered:
                if _end(self._buffer[i+lock.due-start-240:i+lock.due-start], hz, kind):
                    return False
                # R6/R1 can be the first copy of R7/R2.
                longer = MODES["R7" if lock.index == 4 else "R2"]
                self._hold = max(self._hold, start + longer.samples//8 + 6000)
                return False
            order = _ROBUST[kind]
            mode = MODES[f"R{order[lock.index]}"]
            x = self._buffer[i+380:i+360+mode.rows*120]
            data, snr = demod.robust(x, hz, mode)
            if data is None:
                lock.index += 1
                if lock.index == len(order) or snr <= -59:
                    return False
                lock.due = start+360+120*MODES[f"R{order[lock.index]}"].rows
                return True
        else:
            if abs(start-self._last_tone) < 1920:
                return False
            x = self._buffer[i+1920:i+138*192]
            if len(x) < 128*192:
                x = np.pad(x, (0, 128*192-len(x)))
            result = demod.mfsk(x, hz, kind)
            if result is None:
                return False
            mode, data, snr = result
            self._last_tone = start
        if data is not None:
            out.append(Frame(data, mode.key, call, snr, (lock.due-DELAY)/6000))
            self._hold = max(self._hold, lock.due+6000)
            if mode.key in ("R1", "R6"):
                lock.delivered = True
                lock.due += 240
                return True
        return False

    def feed(self, samples):
        out = []
        samples = np.asarray(samples, np.float32)
        for offset in range(0, len(samples), 48000):
            chunk = samples[offset:offset+48000]
            self._buffer = np.concatenate((self._buffer, self._front.push(chunk)))
            stop = self._base+len(self._buffer)
            if stop >= self._poll:
                first = self._poll-600-self._base
                windows = np.lib.stride_tricks.sliding_window_view(self._buffer[first:], 600)[::150]
                loud = np.flatnonzero(np.mean(abs(windows)**2, axis=1) > .0005)
                if loud.size:
                    self._energy = self._poll + int(loud[-1])*150 + 150
                self._poll += len(windows)*150
            self._acquire(stop)
            for lock in self._locks.copy():
                while lock.due <= stop:
                    if not self._advance(lock, out):
                        self._locks.remove(lock)
                        break
            keep = min(min(self._scan.values()), *(lock.start for lock in self._locks), stop)
            cut = max(0, keep-32-self._base)
            self._buffer = self._buffer[cut:]
            self._base += cut
        return sorted(out, key=lambda frame: frame.time)
