# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR-1 unproto: passive acquisition with conservative stream continuity, and the job a PTC keys."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import time

import numpy as np

from . import compress, p1rx, pactor1, pchat_lead, rup, spec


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


PERIOD_S = .9886
"""Packet start to packet start in an SCS unproto job, the mean over the N1ZZZ,
WB2YZX, KJ5XF and NC3Z jobs and KJ5XF's broadcast at both receivers
(fixtures/unproto-1203). The 29 ms between bursts carries no tone."""

COPIES = 2
"""Copies of each field: the PTC-IIIusb default `1*2` [6.100], and what every
recorded SCS job sent."""

MAX_COPIES = 5


def _plan(data: bytes, baud: int):
    """(field, counter, header) for each field an SCS PTC keys for `data`.

    Every recorded job opens on an idle Huffman field with counter 1 and
    header 0x55; both advance with each new field. A field is Huffman-coded
    when that carries more characters than ASCII or all that remain, as the
    recorded tails are even where ASCII takes fewer bits. A job ends on a
    field holding fill, so data that fills its last field exactly is followed
    by one more idle field (WB2YZX, KJ5XF).
    """
    n = pactor1.DATA_FIELD[baud]
    def coded(chars, data_type):
        return compress._encode_candidate(chars, n, data_type, False, spec.Protocol.PACTOR1)
    idle = coded(b'', spec.DataType.HUFFMAN)
    fields, chars = [idle], compress.transparent(data)
    while chars:
        plain, huffman = coded(chars, spec.DataType.ASCII_8BIT), coded(chars, spec.DataType.HUFFMAN)
        fields.append(huffman if huffman.consumed == len(chars) or huffman.consumed > plain.consumed
                      else plain)
        chars = chars[fields[-1].consumed:]
    if fields[-1].bits == 8 * n:
        fields.append(idle)
    return [(f, (i + 1) & 3, pactor1.SYNC_HEADER if i % 2 == 0 else pactor1.DATA_HEADER)
            for i, f in enumerate(fields)]


def packets(data: bytes, baud: int = 100) -> list[bytes]:
    """The wire packets of one job, each once."""
    return [pactor1.data_packet(f.data, baud, count, f.data_type, header=header)
            for f, count, header in _plan(data, baud)]


def seconds(data: bytes, baud: int = 100, copies: int = COPIES) -> float:
    """How long `signal` runs."""
    bursts = len(_plan(data, baud)) * copies
    return ((bursts - 1) * round(PERIOD_S * pactor1.FS) + round(spec.P1_PACKET_S * pactor1.FS)) / pactor1.FS


@dataclass(frozen=True)
class Lead:
    """The robust transmission a PACTOR chat envelope is keyed behind, `rup.GAP_S` ahead of it."""
    name: str
    raw: bytes
    seconds: float
    waveform: Callable[[bytes, int], np.ndarray]
    #: Copies of each P1 field behind it: a message's P1 copy goes once, as every recorded one did.
    copies: int

    def audio(self, fs: int) -> np.ndarray:
        return self.waveform(self.raw, fs)


def lead(data: bytes) -> Lead | None:
    """A beacon envelope's RUP beacon, or a message's or broadcast's robust lead."""
    if (raw := rup.beacon_frame(data)) is not None:
        return Lead('RUP', raw, rup.SECONDS, rup.waveform, COPIES)
    if (raw := pchat_lead.message_frame(data)) is not None:
        return Lead('robust lead', raw, pchat_lead.form_of(raw).seconds, pchat_lead.waveform, 1)
    return None


def keyed_seconds(data: bytes, baud: int = 100, copies: int = COPIES, *, robust: bool = True) -> float:
    """How long the job keys: `signal`, behind its lead and gap when it has one and `robust` allows it."""
    ahead = lead(data) if robust else None
    return (ahead.seconds + rup.GAP_S if ahead else 0) + seconds(data, baud, copies)


def signal(data: bytes, baud: int = 100, copies: int = COPIES, *, amp: float = .11) -> np.ndarray:
    """One job as audio: each field `copies` times in a row, the shift inverting every burst."""
    period = round(PERIOD_S * pactor1.FS)
    bursts = [pactor1.packet_signal(f.data, baud, packet_count=count, header=header,
                                    data_type=f.data_type, invert=bool(k % 2), amp=amp,
                                    lead_s=0, tail_s=0)
              for k, (f, count, header) in enumerate(p for p in _plan(data, baud) for _ in range(copies))]
    out = np.zeros(period * (len(bursts) - 1) + len(bursts[-1]), np.float32)
    for k, burst in enumerate(bursts):
        out[k * period:k * period + len(burst)] = burst
    return out


@dataclass
class Job:
    """Host bytes from `U` until the host ends the job; keyed whole once it does,
    behind its lead when it is a PACTOR chat beacon, message or broadcast. The lead
    is 2.4 kHz wide: `robust` is False where the channel is narrower."""
    baud: int
    copies: int
    max_seconds: float | None = None
    robust: bool = True
    data: bytearray = field(default_factory=bytearray)
    closed: bool = False

    def admit(self, blob: bytes) -> None:
        if self.closed:
            raise ValueError('CHANNEL NOT ACCEPTING DATA')
        data = bytes(self.data) + blob
        if len(data) > 65536 or (self.max_seconds is not None
                                 and keyed_seconds(data, self.baud, self.copies, robust=self.robust) > self.max_seconds):
            raise ValueError('TRANSMIT BUFFER FULL')
        self.data += blob
