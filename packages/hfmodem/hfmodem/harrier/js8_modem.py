# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""JS8 against a stream of audio: each slot decoded as it ends, and one frame sent a slot.

The modem has a thread of its own. It is fed samples by their index in the capture, and
asks for that same index when it places a transmission, so slots follow the station clock
and not the arrival of blocks.
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from typing import Callable

import numpy as np

from hfmodem.harrier import js8
from hfmodem.harrier.js8_message import FIRST, Assembler
from hfmodem.harrier.js8_station import Js8Station, Over
from hfmodem.harrier.slot import Decoder

#: The level of our signal against full scale.
PEAK = 0.8
RATE = 12000
#: Seconds after a slot's last symbol is due before it is decoded, for signals that are late.
_LATE_S = 0.7
#: A frame is handed to the station this long before it is due, at most and at least.
_AHEAD_S, _LEAST_S = 0.6, 0.25
_LEAD_S = 1.0


def _decode(visit, name, begun, audio, rate, start, emit):
    frames = []
    if audio is not None:
        label = f"js8 slot={begun:.3f} pass={name}"
        emit((f"{label} begin={time.time():.6f}",))
        frames = js8.decode(js8.SPEEDS[name], audio, rate, start=start)
        emit((f"{label} end={time.time():.6f}",))
    emit((visit, name, begun, frames))


class Js8Modem:
    """`transmit(audio, rate, at, extent_hz)` keys one frame at capture index `at` and
    returns when it is over: its end, or None if it was not sent."""

    def __init__(self, transmit: Callable, *, position: Callable[[], float], card_rate: int = 48000,
                 clock: Callable[[], float] = time.time, contact=None, station: Js8Station | None = None,
                 resting: Callable[[], bool] = lambda: False) -> None:
        self.transmit, self.position, self.card_rate, self.clock = transmit, position, card_rate, clock
        self.contact, self.resting = contact, resting
        self.station = station or Js8Station()
        self.station.admit = self._admit
        self.timing = lambda line: None
        self._visit = 0
        self.decoder = self._decoder()
        self.authority = self.fence = None
        self.speeds = tuple(js8.SPEEDS.values())
        self._parts = {s.name: Assembler(s.signal.slot_s, s.signal.spacing_hz) for s in self.speeds}
        self._done: dict[str, int] = {}
        self._keep = round((max(s.signal.slot_s for s in self.speeds) + 2 * _LEAD_S) * card_rate)
        self._audio, self._end = np.zeros(0, np.float32), 0
        self._spans: list[tuple[int, int]] = []
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._over: Over | None = None
        self._frames: list[tuple[int, int]] = []
        self._slot = 0
        self._refused = 0
        self.sending = False
        #: The frame going out, or the last that did, opens a message and so carries our callsign.
        self.opening = False

    # From other threads

    def start(self, observe=None, *, authority=None, fence=None) -> None:
        if self._thread is not None:
            raise RuntimeError("JS8 is already running")
        self.authority, self.fence = authority, fence
        if observe is not None:
            self.station.observe = observe
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="js8", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 30.0) -> bool:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)
        return thread is None or not thread.is_alive()

    def feed(self, at: int, samples: np.ndarray) -> None:
        if self._thread is not None:
            self._queue.put((None, at, samples))

    def call(self, work: Callable, *args):
        """Run `work` on the modem's thread and return what it returns."""
        if self._thread is None or threading.current_thread() is self._thread:
            return work(*args)
        future: Future = Future()
        self._queue.put((future, work, args))
        return future.result(timeout=60)

    def post(self, work: Callable, *args, failed: Callable[[Exception], None] = lambda error: None) -> None:
        """Run `work` on the modem's thread, which may be keying, without waiting for it."""
        future: Future = Future()
        future.add_done_callback(lambda f: f.exception() and failed(f.exception()))
        self._queue.put((future, work, args))

    @property
    def active(self) -> bool:
        return self.sending or self.station.link is not None

    @property
    def receiving(self) -> bool:
        """Whether a message from the linked station is part way in."""
        link = self.station.link
        return link is not None and any(m.call == link.call for parts in self._parts.values()
                                        for m in parts.busy)

    # The modem's thread

    def _admit(self) -> bool:
        return self.contact is None or self.contact.admit(authority=self.authority, fence=self.fence)

    def _decoder(self):
        return Decoder(lambda message: self.station.observe("say", message), _decode, depth=16)

    def _run(self) -> None:
        try:
            self.decoder.start()
            while not self._stop.is_set():
                try:
                    first = self._queue.get(timeout=0.05)
                except queue.Empty:
                    pass
                else:
                    self._take(first)
                    while not self._queue.empty():
                        self._take(self._queue.get_nowait())
                self.step()
        finally:
            self.decoder.close()
            self.decoder = self._decoder()
            self.station.end("the modem stopped", say=False)
            if self.contact is not None:
                self.contact.close()

    def _take(self, item) -> None:
        future, *rest = item
        if future is None:
            self._add(*rest)
        elif future.set_running_or_notify_cancel():
            work, args = rest
            try:
                future.set_result(work(*args))
            except Exception as error:
                future.set_exception(error)

    def _add(self, at: int, samples: np.ndarray) -> None:
        if at != self._end:
            hole = at - self._end
            if len(self._audio) and 0 < hole < self._keep:
                self._audio = np.concatenate((self._audio, np.zeros(hole, np.float32)))
            else:
                self._audio = self._audio[:0]
        self._audio = np.concatenate((self._audio, samples))[-self._keep:].astype(np.float32, copy=False)
        self._end = at + len(samples)

    def _index(self, t: float) -> int:
        return round(self.position() + (t - self.clock()) * self.card_rate)

    def step(self) -> None:
        """Decode the slots that have ended, then send if a slot is about to begin."""
        now = self.clock()
        resting = self.resting()
        if resting:
            self._frames = []
        self.station.tidy(now, self._over if self._frames else None)
        if resting:
            self._done.clear()
            self._visit += 1
            self._receive(now)
            return
        for speed in self.speeds:
            self._listen(speed, now)
        self._receive(now)
        self._send()
        if self.contact is not None:
            self.contact.release_if(lambda: self.station.idle and not self._frames)

    def _listen(self, speed: js8.Speed, now: float) -> None:
        signal = speed.signal
        last = int((now - signal.start_s - signal.duration_s - _LATE_S) // signal.slot_s)
        done = self._done.setdefault(speed.name, last)
        if last <= done:
            return
        self._done[speed.name] = last
        begun = last * signal.slot_s
        start = self._index(begun)
        stop = min(self._end, start + round(signal.slot_s * self.card_rate))
        first = max(self._end - len(self._audio), start - round(_LEAD_S * self.card_rate))
        audio = None
        ours = sum(max(0, min(b, stop) - max(a, start)) for a, b in self._spans)
        if stop - max(first, start) > 0.6 * signal.duration_s * self.card_rate and ours < 0.5 * (stop - start):
            offset = first - (self._end - len(self._audio))
            audio = self._audio[offset:offset + stop - first]
        self.decoder.put(0, self._visit, speed.name, begun, audio, self.card_rate, start - first)

    def _receive(self, now):
        for item in self.decoder.poll():
            if len(item) == 1:
                self.timing(item[0])
                continue
            visit, name, begun, frames = item
            if visit != self._visit:
                continue
            parts, speed = self._parts[name], js8.SPEEDS[name]
            for d in frames:
                for m in parts.hear(begun + d.dt_s, d.hz, d.snr_db, d.payload, d.flags, d.frame):
                    self.station.hear(m, speed, now)
            for m in parts.expire(begun):
                self.station.hear(m, speed, now)

    def _send(self) -> None:
        over = self._over
        now = self.clock()
        if not self._frames:
            busy = [m for parts in self._parts.values() for m in parts.busy]
            over = self.station.next(now, busy)
            if over is None:
                self._over = None
                return
        signal = over.speed.signal
        slot = int((now + _LEAST_S - signal.start_s) // signal.slot_s) + 1
        due = slot * signal.slot_s + signal.start_s
        if self._frames and slot > self._slot + 1:
            missed = now + _LEAST_S - ((self._slot + 1) * signal.slot_s + signal.start_s)
            self.station.observe("say", f"computer too late by {missed * 1000:.0f} ms, restarting message")
            self._frames = []
        if due - now > _AHEAD_S:
            return
        if not self._frames or slot != self._slot + 1:
            # A message is broken by a missing slot, so one already begun starts over.
            self._over, self._frames = over, self.station.frames(over)
        payload, flags = self._frames[0]
        hz = over.hz
        self.opening = bool(flags & FIRST)
        audio = PEAK * js8.waveform(over.speed, payload, flags, hz, RATE)
        self.due = due
        at = self._index(due)
        self.sending = True
        try:
            end = self.transmit(audio, RATE, at, (hz - 3 * signal.spacing_hz, hz + 10 * signal.spacing_hz))
        finally:
            self.sending = False
        if end is None:
            self._not_sent(over)
            return
        self._refused, self._slot = 0, slot
        self._spans = [*self._spans[-8:], (at, at + round(signal.duration_s * self.card_rate))]
        self._frames.pop(0)
        if not self._frames:
            self._over = None
            self.station.sent(over, (slot + 1) * signal.slot_s)

    def _not_sent(self, over: Over) -> None:
        self.station.unsent(over)
        self._refused += 1
        self._frames = []
        if self._refused == 1:
            self.station.observe("say", "JS8 not sent this slot; trying the next")
