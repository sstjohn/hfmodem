# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

import math
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

from . import p2rx, pactor2, rxfront, spec, tablegen


class Phasors:
    def __init__(self, fs=48000):
        if fs % p2rx.ACQ_FS:
            raise ValueError('monitor sample rate must be a multiple of 9600 Hz')
        self.ratio = fs // p2rx.ACQ_FS
        self.samples = self.n = 0
        self.h = tablegen.acq_lowpass()
        self.zi = np.zeros(len(self.h) - 1, complex)
        self.tail = np.zeros(0, complex)
        self.window = tablegen.acq_window()

    def push(self, x):
        x = np.asarray(x, float)
        first = -self.samples % self.ratio
        self.samples += len(x)
        x = x[first::self.ratio]
        if not len(x):
            return np.empty((0, 32), complex)
        n = self.n + np.arange(len(x))
        bb = x * np.exp(-2j * np.pi * p2rx.ACQ_LO_HZ * (n % 32) / p2rx.ACQ_FS)
        y, self.zi = lfilter(self.h, [1.0], bb, zi=self.zi)
        dec = y[(11 - self.n) % 12::12]
        self.n += len(x)
        dec = np.concatenate((self.tail, dec))
        self.tail = dec[-31:].copy()
        if len(dec) < 32:
            return np.empty((0, 32), complex)
        blocks = np.lib.stride_tricks.sliding_window_view(dec, 32)[:, ::-1]
        return np.fft.ifft(blocks * self.window, axis=1)


# A matching anchor may sit this far from the fitted phase, so a refit can move every slot by as much.
PHASE_SLACK = 2 / 800


@dataclass(frozen=True)
class Metadata:
    field: bytes = b''
    source_epoch: int = 0
    channel: str = ''
    epoch: int = 0
    slot: int = 0
    bin_pair: int = 0
    sense: int = 1
    swapped: bool = False
    long: bool = False
    combined: bool = False
    ready: float = 0.0
    reason: str = ''
    lost_samples: int = 0


@dataclass(frozen=True)
class SlotCost:
    t: float
    seconds: float
    trials: int
    combined: bool
    accepted: bool


@dataclass
class Stats:
    gaps: int = 0
    lost_samples: int = 0
    overloads: int = 0
    trials: int = 0
    predicted: int = 0
    combined_accepts: int = 0
    acquisition_seconds: float = 0.0
    slots: deque = field(default_factory=lambda: deque(maxlen=4096))


@dataclass(frozen=True)
class Anchor:
    t: float
    bin_pair: int
    k: int
    sense: int
    score: float
    swapped: bool

    @property
    def path(self):
        return (pactor2.PATHS_LONG if self.k & 8 else pactor2.PATHS)[(self.k >> 1) & 3]

    @property
    def cycle(self):
        return 3.75 if self.k & 8 else 1.25


@dataclass
class Track:
    seed: Anchor
    bin_pair: int
    anchors: deque
    next_slot: int = -1
    last_armed: int = 0

    def index(self, anchor):
        return round((anchor.t - self.seed.t) / self.seed.cycle)

    def phase(self):
        return float(np.mean([a.t - self.index(a) * self.seed.cycle for a in self.anchors]))

    def matches(self, anchor):
        i = self.index(anchor)
        return (anchor.path == self.seed.path and anchor.sense == self.seed.sense
                and abs(anchor.bin_pair - self.bin_pair) <= 1
                and abs(anchor.t - (self.phase() + i * self.seed.cycle)) <= PHASE_SLACK + 1e-9
                and anchor.swapped == (self.seed.swapped ^ bool(i & 1)))


class DeadlineExceeded(Exception):
    pass


@contextmanager
def deadline(seconds):
    """One slot's wall budget, checked between bounded rotation trials.

    The same check covers single-copy and combined decoding. Checking on exit
    also refuses a successful final trial that finished after the budget.
    """
    end = time.monotonic() + max(seconds, 1e-6)

    def check():
        if time.monotonic() >= end:
            raise DeadlineExceeded

    yield check
    check()


class P2Stream:
    BLOCK_S = 6
    RING_S = 19

    def __init__(self, fs=48000, channel='', budget=True):
        """`budget` False reads every slot to the end, for a recording with no clock to keep."""
        self.fs, self.channel, self.budget = fs, channel, budget
        self.memory = p2rx.BurstMemory()
        self.stats = Stats()
        self.epoch = 0
        self.source_epoch = 0
        self.expected = None
        self.track = None
        self.seeds = deque(maxlen=8)
        self.markers = deque()
        self._clear_audio(0)

    def _clear_audio(self, t0):
        self.front = Phasors(self.fs)
        self.origin = t0 / self.fs
        self.ready = self.origin
        self._pending = np.empty(0)
        self._z = np.empty((0, 32), complex)
        self._zbase = 0
        self._scanned = -1.0
        self._retired = self.origin - 1
        self._floor = self.origin
        self._opener = None
        self._published = self.origin
        self._overloaded = False
        self._acq_rate = 0.0
        self._acq_duration = 0.0
        self.markers.clear()

    @property
    def buffered_samples(self):
        return len(self._pending) + round(len(self._z) * self.fs / 800)

    @property
    def anchor_count(self):
        return len(self.track.anchors) if self.track else len(self.seeds)

    @property
    def decoded_s(self):
        safe = self.ready - 3.75 - .05
        if self.track:
            safe = min(safe, self.track.phase() + self.track.next_slot * self.track.seed.cycle - PHASE_SLACK)
        elif self.seeds:
            safe = min(safe, *(a.t - a.cycle - PHASE_SLACK for a in self.seeds))
        self._published = max(self._published, self._floor - PHASE_SLACK, safe)
        return self._published

    def _end_track(self):
        self.epoch += 1
        self.track = None
        self.seeds.clear()
        self.memory.clear()

    def gap(self, t0, count=0, *, reason='gap', epoch=None, resume=None):
        self.stats.gaps += 1
        self.stats.lost_samples += count
        self._end_track()
        if epoch is not None:
            self.source_epoch = epoch
        self.expected = t0 + count if resume is None else resume
        self._clear_audio(self.expected)
        return [rxfront.Event(t0 / self.fs, 'gap', f'P2 {reason}: {count} samples lost',
                             protocol='PACTOR-2', monitor=Metadata(
                                 source_epoch=self.source_epoch, channel=self.channel,
                                 epoch=self.epoch, ready=self.ready, reason=reason,
                                 lost_samples=count))]

    def push(self, x, t0, *, epoch=0):
        x = np.asarray(x, float)
        events = []
        if self.expected is None:
            self.source_epoch = epoch
            self.expected = t0
            self._clear_audio(t0)
        elif epoch != self.source_epoch or t0 != self.expected:
            events += self.gap(t0 if epoch != self.source_epoch else min(t0, self.expected),
                               0 if epoch != self.source_epoch else abs(t0-self.expected),
                               reason='restart' if epoch != self.source_epoch else 'range', epoch=epoch)
            self.expected = t0
            self._clear_audio(t0)
        self.expected = t0 + len(x)
        block = self.BLOCK_S * self.fs
        while len(x):
            n = min(len(x), block - len(self._pending))
            self._pending = np.concatenate((self._pending, x[:n]))
            x = x[n:]
            if len(self._pending) == block:
                events += self.flush()
        return events

    def flush(self):
        if not len(self._pending):
            return []
        started = time.monotonic()
        self._z = np.concatenate((self._z, self.front.push(self._pending)))
        duration = len(self._pending) / self.fs
        self.ready += duration
        self._pending = np.empty(0)
        ztime = self.origin + self._zbase / 800
        lo = max(0, int((self._scanned - ztime - .2) * 800))
        marks = [Anchor(t + ztime + lo / 800, b, k, sense, score, swap)
                 for t, b, k, sense, score, swap in p2rx.markers_from_phasors(self._z[lo:], .90)
                 if score >= p2rx.MARKER_ARM]
        limit = self.ready - .05
        marks = [a for a in marks if self._scanned < a.t <= limit]
        acquisition = time.monotonic() - started
        self.stats.acquisition_seconds += acquisition
        self._acq_rate = acquisition / duration
        self._acq_duration = duration
        events = []
        for anchor in marks:
            self.markers.append(anchor)
            events.append(rxfront.Event(anchor.t, 'detect',
                f'PACTOR-2 frame marker, {anchor.path.name}, correlation {anchor.score:.2f}',
                protocol='PACTOR-2', monitor=Metadata(
                    source_epoch=self.source_epoch, channel=self.channel, epoch=self.epoch,
                    bin_pair=anchor.bin_pair, sense=anchor.sense, swapped=anchor.swapped,
                    long=bool(anchor.k & 8), ready=self.ready)))
            if not self._overloaded:
                events += self._drain(anchor.t)
                if not self._overloaded:
                    self._anchor(anchor)
        if not self._overloaded:
            events += self._drain(self.ready)
            while (self.seeds and
                   self.seeds[0].t + 2 * self.seeds[0].cycle + 2/800 + 1e-9 <= limit):
                self.seeds.popleft()
        if self._overloaded:
            markers = list(self.markers)
            self._clear_audio(round(self.ready * self.fs))
            self.markers.extend(markers)
            while self.markers and self.markers[0].t < self.ready - self.RING_S:
                self.markers.popleft()
            return sorted(events, key=lambda e: e.t)
        self._scanned = limit
        keep = max(0, len(self._z) - (self.RING_S - self.BLOCK_S) * 800)
        self._z = self._z[keep:].copy()
        self._zbase += keep
        while self.markers and self.markers[0].t < self.ready - self.RING_S:
            self.markers.popleft()
        return sorted(events, key=lambda e: e.t)

    def _anchor(self, a):
        if self.track:
            if self.track.matches(a):
                i = self.track.index(a)
                self.track.anchors.append(a)
                self.track.last_armed = max(self.track.last_armed, i)
                return
            self._end_track()
            self._floor, self._opener = a.t, a
            self.seeds.append(a)
            return
        if self.seeds:
            seed = self.seeds[-1]
            tr = Track(seed, seed.bin_pair, deque([seed], maxlen=8))
            i = tr.index(a)
            if i in (1, 2) and tr.matches(a):
                tr.bin_pair = a.bin_pair if a.score > seed.score else seed.bin_pair
                tr.anchors.append(a)
                tr.last_armed = i
                self.track = tr
                self.seeds.clear()
                return
        self.seeds.clear()
        self.seeds.append(a)

    def _trial(self, check=None):
        if check is not None:
            check()
        self.stats.trials += 1

    def _drain(self, until):
        events = []
        while self.track:
            tr = self.track
            seed, slot = tr.seed, tr.next_slot
            t = tr.phase() + slot * seed.cycle
            if t + seed.path.n_symbols / 100 + .05 > until + 1e-9:
                break
            if slot > tr.last_armed + 2:
                self._end_track()
                break
            tr.next_slot += 1
            local_t = t - self.origin - self._zbase / 800
            # Below the floor is the closed epoch's audio, but for the opening anchor's own slot after a refit.
            below = t < self._floor and not (slot == 0 and tr.seed is self._opener)
            if local_t < 0 or below or t <= self._retired:
                continue
            if t < self._published:
                lost = round(seed.path.n_symbols / 100 * self.fs)
                self.stats.gaps += 1
                self.stats.lost_samples += lost
                events.append(rxfront.Event(self._published, 'gap', 'P2 slot behind the published watermark',
                    protocol='PACTOR-2', monitor=Metadata(epoch=self.epoch,
                        source_epoch=self.source_epoch, channel=self.channel,
                        ready=self.ready, reason='late', lost_samples=lost)))
                continue
            self._retired = t
            started = time.monotonic()
            trials = self.stats.trials
            combined = False
            swap = seed.swapped ^ bool(slot & 1)
            try:
                with deadline(seed.cycle * .5 - self._acq_rate * min(seed.cycle, self._acq_duration)
                              if self.budget else math.inf) as check:
                    on_trial = lambda: self._trial(check)
                    z = self._z if seed.sense > 0 else self._z.conj()
                    wins = p2rx.burst_window(z, tr.bin_pair, local_t, seed.path.n_symbols,
                                            1 << seed.path.bits_per_cell, swapped=swap, slack=0)
                    if wins is None:
                        continue
                    if not any(tr.index(a) == slot for a in tr.anchors):
                        self.stats.predicted += 1
                    decoded = p2rx.decode_burst(wins, seed.path, on_trial=on_trial)
                    if decoded is None:
                        if check is not None:
                            check()
                        decoded = self.memory.add(wins, seed.path, on_trial=on_trial)
                        combined = decoded is not None
                    else:
                        self.memory.clear()
            except DeadlineExceeded:
                lost = max(0, round(self.ready * self.fs) - round(t * self.fs))
                self._overloaded = True
                self.stats.overloads += 1
                self.stats.gaps += 1
                self.stats.lost_samples += lost
                self._end_track()
                events.append(rxfront.Event(t, 'gap', 'P2 decode deadline exceeded',
                    protocol='PACTOR-2', monitor=Metadata(epoch=self.epoch,
                        source_epoch=self.source_epoch, channel=self.channel,
                        ready=self.ready, reason='overload', lost_samples=lost)))
                self.stats.slots.append(SlotCost(t, time.monotonic()-started,
                                               self.stats.trials-trials, False, False))
                break
            self.stats.slots.append(SlotCost(t, time.monotonic()-started,
                                           self.stats.trials-trials, combined, decoded is not None))
            if decoded is None:
                continue
            self.stats.combined_accepts += combined
            status = decoded[seed.path.crc_bytes - 3]
            data = spec.field_payload(decoded[:seed.path.crc_bytes - 3], status)
            meta = Metadata(decoded, self.source_epoch, self.channel, self.epoch,
                            round(t * 800), tr.bin_pair, seed.sense, swap,
                            bool(seed.k & 8), combined, self.ready)
            events.append(rxfront.Event(t, 'packet',
                f'P2 {seed.path.name} {len(data)}B status=0x{status:02x} '
                f'({rxfront._status_str(status)}) {data[:20]!r}  [CRC-VALID]',
                protocol='PACTOR-2', packet=(seed.path.level + 1, status, data, True),
                combined=combined, monitor=meta))
        return events

    def frames(self, t0, t1):
        return [rxfront._P2Frame(a.t-t0, a.t-t0+a.path.n_symbols/100, a.path, a.score)
                for a in self.markers if a.t < t1 and a.t+a.path.n_symbols/100 > t0]

    def eof(self):
        events = self.flush()
        self._end_track()
        self._clear_audio(self.expected or 0)
        return events
