# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Sample-clocked Sabir endpoint for a PCM transport."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil, ulp
from operator import index
from typing import Literal

import numpy as np

from hfmodem.core import levels
from hfmodem.sabir.phy.modem import FS

from . import wire
from .fsm import ArqConfig, ArqFsm, SessionState
from .modem import _LinkModem
from .stream_rx import StreamReceiver

_FRAME = 32


@dataclass(frozen=True, slots=True)
class KeyedBurst:
    """One TX reservation, with a half-open sample span including guards."""

    queued_sample: int
    start_sample: int
    end_sample: int
    kinds: tuple[int, ...]
    tier: Literal["floor", "fast"]
    mode: str


@dataclass(frozen=True, slots=True)
class ControlFrameEvent:
    """A locally scheduled or validated received control block."""

    sample: int
    direction: Literal["tx", "rx"]
    tier: Literal["floor", "fast"]
    frame: wire.Control | wire.Caps | wire.Beacon | wire.DatagramHeader


@dataclass(frozen=True, slots=True)
class StreamObservation:
    """Read-only view of a stream endpoint at its committed sample clock."""

    sample: int
    next_deadline: int | None
    state: SessionState
    peer: str
    host_pending: int
    arq_pending: int
    disconnect_reason: int | None
    rx_pending: bool
    bursts: tuple[KeyedBurst, ...]
    controls: tuple[ControlFrameEvent, ...]
    events: tuple[str, ...]


def _sample_count(n_samples: int) -> int:
    n_samples = index(n_samples)
    if n_samples < 0:
        raise ValueError("sample count must be nonnegative")
    return n_samples


def _minimum_samples(seconds: float) -> int:
    samples = seconds * FS
    nearest = round(samples)
    return nearest if abs(samples - nearest) <= 4 * ulp(samples) else ceil(samples)


def _frame_boundary(sample: int) -> int:
    return ((sample + _FRAME - 1) // _FRAME) * _FRAME


class _SampleFsm(ArqFsm):
    _id_lease = False
    _tx_busy_from = 0

    def _arm(self, kind: str, dt: float) -> None:
        self._id_lease = False
        at, start, end = self.io._last_enqueue
        if kind == "ack":
            self._tx_busy_from = start
        if kind == "turnreq" and not self._turn_reqs:
            now = self.io._samples
            bursts = self.io._bursts
            if at == now and bursts and bursts[-1].kinds[0] == wire.CONNECT_ACK:
                now = end
            self._deadline = (now + _minimum_samples(dt)) / FS
            self._kind = kind
        else:
            super()._arm(kind, dt)

    def _inactivity_deadline(self) -> float | None:
        if self.io._samples < self._tx_busy_from:
            return self._idle_deadline
        return super()._inactivity_deadline()

    def _after(self, duration: float, *, since_tx: bool = False) -> float:
        now = self.io._samples
        at, start, _ = self.io._last_enqueue
        if since_tx and at == now:
            now = start
        return (now + _minimum_samples(duration)) / FS

    def on_control(self, ctrl, hdr_fast: bool = False) -> None:
        if (ctrl.type == wire.ID and self.state == SessionState.CONNECTED
                and ctrl.session == self.session and ctrl.call == self.peer
                and self._deadline is not None and self._kind in ("ack", "turn", "turnreq")
                and not self._id_lease):
            self._id_lease = True
            follow = self.cfg.turnaround_s + self.cfg.control_s + self.cfg.ack_margin_s
            self._deadline = max(self._deadline, self._after(follow))
        super().on_control(ctrl, hdr_fast)


class StreamLinkModem(_LinkModem):
    """A sample-clocked 48 kHz mono PCM endpoint.

    Use exchange for a pair over any number of samples, with an optional
    channel callback. A split PCM transport calls read_tx, receive_pcm and
    advance with equal counts and supplies PCM through idle and turnaround.

    To finish a finite recording, pass eof=True to its last advance or to
    advance(0). EOF processes the remaining RX and closes the endpoint.
    Turnaround is a minimum wait rounded up to a whole decision frame.
    """

    _fsm_class = _SampleFsm

    def __init__(self, cfg: ArqConfig, dd: int = 1, session_id_factory=None):
        self._samples = 0
        self._turnaround = _frame_boundary(_minimum_samples(cfg.turnaround_s))
        cfg = replace(cfg, turnaround_s=self._turnaround / FS)
        super().__init__(cfg, lambda: self._samples / FS, dd, session_id_factory)
        self._outbox = deque()
        self._rx = StreamReceiver(self)
        self._tx_count = 0
        self._tx_end = self._rx_ready = 0
        self._tx_emitted_until = 0
        self._last_enqueue = (-1, 0, 0)
        self._interval = 0
        self._input_frame = np.empty(_FRAME, dtype=np.float32)
        self._staged = False
        self._eof = False
        self._bursts: list[KeyedBurst] = []
        self._controls: list[ControlFrameEvent] = []
        self._disconnect_reason = None

    def _transmit(self, wav, frames, fast, profile=None, loaded=False):
        duration = super()._transmit(wav, frames, fast, profile, loaded)
        queued, start, end = self._last_enqueue
        kinds = tuple(frame.type for frame in frames)
        tier = "fast" if fast else "floor"
        if profile is None:
            mode = f"control/{tier}" + ("+caps" if wire.CAPS in kinds else "")
        elif kinds == (wire.DATAGRAM,):
            mode = f"datagram/{profile}/{tier}"
        else:
            header = "fast-ack" if kinds == (wire.ACK, wire.DATA) else tier
            mode = f"data/{profile}/{header}" + ("/loaded" if loaded else "")
        self._bursts.append(KeyedBurst(queued, start, end, kinds, tier, mode))
        self._controls.extend(ControlFrameEvent(start, "tx", tier, frame) for frame in frames)
        return duration

    def _push(self, wav: np.ndarray) -> float:
        available = self._samples + self._interval
        start = _frame_boundary(max(available, self._rx_ready,
                                    self._tx_end + self._turnaround if self._tx_end else 0))
        self._tx_end = start + wav.size
        self._last_enqueue = (self._samples, start, self._tx_end)
        self._outbox.append((start, levels.at_drive(wav.real)))
        self._tx_count += wav.size
        duration = wav.size / FS
        self.airtime_s += duration
        return duration

    @property
    def _pcm_block_limit(self) -> int:
        return 0 if self._eof else _FRAME - self._samples % _FRAME

    @property
    def tx_pending(self) -> int:
        """Unsent PCM samples, including guards."""
        return self._tx_count

    def observe(self, *, burst_offset: int = 0, control_offset: int = 0,
                event_offset: int = 0) -> StreamObservation:
        """Snapshot state and logs; offsets select entries by zero-based index.

        The deadline is the next protocol timer's due sample. It can be
        serviced later when transmission or a validated receive holds the
        channel. Pending counts measure host bytes waiting to be framed
        and application bytes retained in the current ARQ frame.
        RX pending covers a staged interval or a validated frame in progress.
        """
        fsm = self.fsm
        deadline = None if self._eof else fsm.next_deadline()
        host = len(fsm._queue)
        return StreamObservation(
            self._samples, None if deadline is None else round(deadline * FS),
            fsm.state, fsm.peer, host, fsm.tx_pending - host, self._disconnect_reason,
            bool(self._interval or self._rx.pending),
            tuple(self._bursts[_sample_count(burst_offset):]),
            tuple(self._controls[_sample_count(control_offset):]),
            tuple(self._events[_sample_count(event_offset):]),
        )

    def disconnected(self) -> None:
        self._disconnect_reason = self.fsm.disc_reason
        super().disconnected()

    def read_tx(self, n_samples: int) -> np.ndarray:
        """Snapshot a float32 TX interval, including idle zeros."""
        n_samples = _sample_count(n_samples)
        if self._interval or n_samples > self._pcm_block_limit:
            raise ValueError("read_tx requires a free interval within the next decision boundary")
        pcm = np.zeros(n_samples, dtype=np.float32)
        self._interval = n_samples
        if n_samples and self._outbox:
            start, wav = self._outbox[0]
            lo = max(0, self._samples - start)
            hi = min(wav.size, self._samples + n_samples - start)
            if hi > lo:
                at = start + lo - self._samples
                pcm[at:at + hi - lo] = wav[lo:hi]
                self._tx_count -= hi - lo
                self._tx_emitted_until = start + hi
                if hi == wav.size:
                    self._outbox.popleft()
        return pcm

    def receive_pcm(self, pcm: np.ndarray) -> None:
        """Stage one real mono PCM block matching the current TX interval."""
        pcm = np.asarray(pcm)
        if pcm.ndim != 1 or np.iscomplexobj(pcm):
            raise ValueError("receive_pcm requires one-dimensional real PCM")
        if pcm.size == 0 and not self._interval:
            return
        if pcm.size != self._interval or self._staged:
            raise ValueError("receive_pcm must match one read_tx block per interval")
        offset = self._samples % _FRAME
        self._input_frame[offset:offset + pcm.size] = pcm
        self._staged = True

    def advance(self, n_samples: int, *, eof: bool = False) -> None:
        """Commit a balanced PCM interval, servicing RX before a tied timer."""
        n_samples = _sample_count(n_samples)
        if n_samples != self._interval or (n_samples and not self._staged):
            raise ValueError("advance requires matching read_tx and receive_pcm blocks")
        if n_samples:
            self._staged = False
            self._interval = 0
            self._samples += n_samples
            if self._samples % _FRAME == 0:
                self._rx.append(self._input_frame)
                self._rx.step(self._samples)
                transmitting = bool(self._outbox and self._outbox[0][0] <= self._samples)
                if not transmitting and self._samples >= self._rx.lease_until:
                    self.fsm.on_timer()
        if eof and not self._eof:
            self._rx.append(self._input_frame[:self._samples % _FRAME])
            self._rx.finish(self._samples)
            self._eof = True

    def _received(self, blocks, body, fast):
        self._rx_ready = self._samples + self._turnaround
        tier = "fast" if fast else "floor"
        self._controls.extend(ControlFrameEvent(self._samples, "rx", tier, frame) for frame in blocks)
        self._dispatch(blocks, body, fast)

    def exchange(self, peer: "StreamLinkModem", n_samples: int, *,
                 channel: Callable[[int, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
                 | None = None) -> None:
        """Exchange PCM, subdividing the requested interval at decision boundaries.

        channel(start_sample, local_tx, peer_tx) returns (local_rx, peer_rx).
        Its two inputs are snapped before either endpoint consumes samples.
        Without a callback, each endpoint hears the other's PCM directly.
        """
        remaining = _sample_count(n_samples)
        if (peer is self or self._samples != peer._samples or self._interval
                or peer._interval or self._eof or peer._eof):
            raise ValueError("exchange requires two live endpoints at the same free boundary")
        while remaining:
            count = min(remaining, self._pcm_block_limit)
            ours, theirs = self.read_tx(count), peer.read_tx(count)
            local_rx, peer_rx = (theirs, ours) if channel is None else channel(self._samples, ours, theirs)
            self.receive_pcm(local_rx)
            peer.receive_pcm(peer_rx)
            self.advance(count)
            peer.advance(count)
            remaining -= count
