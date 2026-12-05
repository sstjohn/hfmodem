# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Device-free passive P1 acquisition and conservative stream continuity."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time

import numpy as np

from . import compress, p1rx, spec


@dataclass(frozen=True)
class Event:
    kind: str
    sample: int
    source: str
    epoch: int
    observation: p1rx.Observation | None = None
    data: bytes = b""
    reason: str = ""
    copies: int = 0
    blocks: tuple[tuple[str, bytes], ...] = ()
    lost_samples: int = 0


@dataclass
class Stats:
    observations: int = 0
    fields: int = 0
    repeats: int = 0
    gaps: int = 0
    lost_samples: int = 0
    overloads: int = 0
    windows: int = 0
    acquisition_seconds: float = 0.0


class Collector:
    """One owned sample stream; no device, host command or ARQ dependency.

    The four-second window advances by one second. Its overlap supplies filter
    margins and packet seams. Only adjacent copies share decompression state;
    discontinuities terminate that state without assigning a transmitter.
    """

    def __init__(self, *, source: str = "", fs: int = p1rx.FS,
                 window_seconds: float = 4, hop_seconds: float = 1,
                 idle_seconds: float = 6, supervisor_bytes: int = 256,
                 supervisor_seconds: float = 30, max_candidates: int = 12000):
        if fs <= 0 or not .96 < window_seconds <= 4 or not 0 < hop_seconds <= window_seconds - .96:
            raise ValueError("invalid passive window geometry")
        if idle_seconds <= 0:
            raise ValueError("idle timeout must be positive")
        self.source, self.fs = source, fs
        self.window, self.hop = round(window_seconds * fs), round(hop_seconds * fs)
        self.idle = idle_seconds * fs
        self.supervisor_bytes, self.supervisor_seconds = supervisor_bytes, supervisor_seconds
        self.max_candidates = max_candidates
        self.stats = Stats()
        self.epoch = 0
        self.decoded_sample = 0
        self._base = 0
        self._end: int | None = None
        self._buf = np.empty(0)
        self._seen: deque[p1rx.Observation] = deque(maxlen=64)
        self._fresh()

    def _fresh(self):
        self._last = None
        self._copies = 0
        self._decoder = compress.Decoder()
        self._supervisor = compress.Supervisor(max_block_bytes=self.supervisor_bytes,
                                               max_block_seconds=self.supervisor_seconds,
                                               max_blocks=32)

    def _boundary(self, reason, sample, lost_samples=0):
        self._fresh()
        self.stats.gaps += 1
        self.stats.lost_samples += lost_samples
        return Event("gap", sample, self.source, self.epoch, reason=reason,
                     lost_samples=lost_samples)

    def gap(self, reason: str, *, sample: int | None = None,
            lost_samples: int = 0, epoch: int | None = None) -> list[Event]:
        """Retire pending input and continuity at an explicit source boundary."""
        sample = (self._end or 0) if sample is None else sample
        out = self.flush()
        self._buf = np.empty(0)
        self._base = sample
        self.decoded_sample = sample
        self._end = None
        self._seen.clear()
        if epoch is not None:
            self.epoch = epoch
        return out + [self._boundary(reason, sample, lost_samples)]

    def advance(self, sample: int) -> list[Event]:
        """Check sample-clock deadlines, including periods with no decoded text."""
        out = []
        try:
            self._supervisor.advance(sample / self.fs)
        except compress.SupervisorLimitError as exc:
            out.append(self._boundary(str(exc), sample))
        if self._last is not None and sample - self._last.end_sample > self.idle:
            out.append(self._boundary("idle", sample))
        return out

    def accept_observation(self, obs: p1rx.Observation) -> list[Event]:
        """Consume a validated observation (also useful for explicit offline unions)."""
        out = []
        if obs.source != self.source or obs.epoch != self.epoch:
            out.extend(self.gap("source/epoch", sample=obs.first_sample, epoch=obs.epoch))
            self.source, self.epoch = obs.source, obs.epoch
        deadline_events = self.advance(obs.first_sample)
        out.extend(deadline_events)
        expired = any(e.reason == "supervisor expiry" for e in deadline_events)
        self.stats.observations += 1
        signature = lambda o: (o.baud, o.status, o.field)
        repeat = self._last is not None and signature(obs) == signature(self._last)
        if self._last is not None and not repeat:
            previous = self._last.status & 3
            counter = obs.status & 3
            if counter != (previous + 1) % 4:
                reason = "same-counter conflict" if counter == previous else "counter jump"
                out.append(self._boundary(reason, obs.first_sample))
        self._copies = self._copies + 1 if repeat else 1
        self._last = obs
        out.append(Event("observation", obs.first_sample, self.source, self.epoch,
                         observation=obs, copies=self._copies))
        if repeat:
            self.stats.repeats += 1
            return out
        self.stats.fields += 1
        mode = (obs.status >> 2) & 3
        if obs.status & 0x80 or mode == 3:
            out.append(self._boundary("QRT" if obs.status & 0x80 else "reserved coding",
                                      obs.first_sample))
            return out
        if expired:
            return out
        chars = self._decoder.feed(obs.payload, mode, spec.Protocol.PACTOR1)
        try:
            data = self._supervisor.feed(chars, now=obs.first_sample / self.fs)
        except compress.SupervisorLimitError as exc:
            blocks = tuple(self._supervisor.blocks)
            if exc.text or blocks:
                out.append(Event("text", obs.first_sample, self.source, self.epoch,
                                 observation=obs, data=exc.text, blocks=blocks))
            out.append(self._boundary(str(exc), obs.first_sample))
            # Reset assembly, but keep RF copies of this discarded field raw-only.
            self._last, self._copies = obs, 1
            return out
        blocks = tuple(self._supervisor.blocks)
        self._supervisor.blocks.clear()
        if data or blocks:
            out.append(Event("text", obs.first_sample, self.source, self.epoch,
                             observation=obs, data=data, blocks=blocks))
        return out

    def _scan(self, final=False):
        started = time.monotonic()
        self.stats.windows += 1
        try:
            observations = p1rx.observe_p1(self._buf, self.fs, source=self.source,
                                          epoch=self.epoch, first_sample=self._base,
                                          max_candidates=self.max_candidates)
        except p1rx.ScanOverload:
            self.stats.overloads += 1
            # Retained overlap must not re-enter assembly after uncovered input.
            lost = len(self._buf)
            self._seen.clear()
            return [self._boundary("scan overload", self._base, lost)]
        finally:
            self.stats.acquisition_seconds += time.monotonic() - started
        out = []
        for obs in observations:
            if any((o.baud, o.status, o.field) == (obs.baud, obs.status, obs.field)
                   and abs(o.first_sample - obs.first_sample) < self.fs / obs.baud
                   for o in self._seen):
                continue
            self._seen.append(obs)
            out.extend(self.accept_observation(obs))
        horizon = self._base + len(self._buf) - (0 if final else round(.96 * self.fs))
        self.decoded_sample = max(self._base, horizon)
        out.extend(self.advance(self.decoded_sample))
        return out

    def push(self, samples, first_sample: int, epoch: int = 0) -> list[Event]:
        x = np.asarray(samples, dtype=float)
        if x.ndim != 1:
            raise ValueError("passive input must be mono")
        out = []
        if self._end is not None and (epoch != self.epoch or first_sample != self._end):
            lost = abs(first_sample - self._end) if epoch == self.epoch else 0
            out.extend(self.gap("epoch" if epoch != self.epoch else "range",
                                sample=first_sample, lost_samples=lost, epoch=epoch))
        if self._end is None:
            self._base, self.epoch = first_sample, epoch
        self._end = first_sample + len(x)
        while len(x):
            n = min(len(x), self.window - len(self._buf))
            self._buf = np.concatenate((self._buf, x[:n]))
            x = x[n:]
            if len(self._buf) == self.window:
                events = self._scan()
                out.extend(events)
                if events and events[0].reason == "scan overload":
                    self._base += len(self._buf)
                    self._buf = np.empty(0)
                else:
                    self._buf = self._buf[self.hop:].copy()
                    self._base += self.hop
        return out

    def flush(self) -> list[Event]:
        out = self._scan(final=True) if len(self._buf) else []
        self._buf = np.empty(0)
        if self._end is not None:
            self._base = self._end
        return out
