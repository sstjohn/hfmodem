# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One serialized Sabir endpoint on a station stream lane."""
from __future__ import annotations

from dataclasses import replace
import queue
import threading
import time

import numpy as np

from hfmodem.core.audio import AudioError, BurstInvalidated, StreamLane
from hfmodem.core.recording import contact_ended
from hfmodem.core.rig import RigError
from hfmodem.sabir.arq import wire
from hfmodem.sabir.arq.profiles import PROFILES
from hfmodem.sabir.arq.fsm import DISC_REMOTE
from .bursts import carrying
from .arbiter import ERRAND, LIVE, Refused, TxRequest, longest_burst_s
from .contact import ContactOwner
from hfmodem.core.operations import LeaseTimeout
from hfhost.waits import join, sleep_until
from hfmodem.sabir.monitor import Segmenter
from hfmodem.sabir.offair import to_analytic, to_real
from hfmodem.sabir.phy.modem import FS


class _Keying:
    """Publish only accepted asynchronous key transitions, on the modem thread."""

    def __init__(self, end):
        self.end = end
        self.attempt = None
        self.down = False

    def start(self, attempt):
        self.attempt = attempt
        return self.finish

    def poll(self):
        attempt = self.attempt
        if attempt and not self.down and attempt.on.done and attempt.on.state == 'accepted':
            self.down = True
            self.end.ptt(True)

    def finish(self):
        if attempt := self.attempt:
            sleep_until(lambda: attempt.accounted, time.monotonic() + 10)
            self.poll()
            self.attempt = None
            if self.down and attempt.accounted and attempt.off and attempt.off.state == 'accepted':
                self.end.ptt(False)
                if not attempt.failure:
                    return
            raise Refused(attempt.failure or 'Sabir keying unconfirmed')


class StationAir:
    """One sabir endpoint on the station's radio.

    A station has one radio, so it has one sabir endpoint. `register` replaces
    rather than appends: the host server serves one connection at a time and gives
    each a fresh core, so a reconnecting application must not find the previous
    session's state machine still mounted.
    """

    def __init__(self, link, lane: StreamLane, *, log=None) -> None:
        self.link = link                    # station.link.SabirLink — lane and arbiter
        self.lane = lane
        if lane.rate != FS:
            raise ValueError(f"sabir runs at {FS} Hz, not {lane.rate}")
        self.seg = Segmenter()
        self._log = log or (lambda *_: None)
        self._end = None
        self._stopping = False
        self._epoch = self._rx_epoch = None
        self.authority = self.fence = None
        self.contact = ContactOwner(self.arbiter, 'sabir')
        self._mount = threading.RLock()
        self._closing = None
        self._cmds: queue.Queue = queue.Queue()
        self._audio: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._running = False
        #: Counted rather than logged, so a test can assert on them.
        self.bursts = 0
        self.permitted = lambda kind: True
        self.kind = None
        self.identifying = False
        self.sent = 0
        self.refused = 0

    # -- the port sabir was written against --------------------------------

    def clock(self) -> float:
        return time.monotonic()

    @property
    def arbiter(self):
        return getattr(getattr(self.link, 'station', None), 'arbiter', None)

    @property
    def epoch(self):
        return self.arbiter.receive_boundary[0] if self.arbiter else 0

    @property
    def request_epoch(self):
        return self.epoch if self._epoch is None else self._epoch

    def register(self, end):
        with self._mount:
            if self._end is not None and self._end is not end:
                self.retire(self._end)
            self.contact = ContactOwner(self.arbiter, 'sabir')
            self._end = end

    def retire(self, end):
        self._closing = end
        with self._mount:
            if self._end is end:
                self._end = None
                self.contact.close()
                self.authority = self.fence = None
                self.permitted = lambda kind: True
                contact_ended(end.fsm, 'Sabir air endpoint retired')

    def post(self, fn):
        end, epoch = self._end, self.epoch
        def run():
            if end is self._end:
                self._epoch = epoch
                try:
                    fn()
                finally:
                    self._epoch = None
        self._cmds.put(run)

    def queue_burst(self, end, wav, frame, fast, profile):
        from .link import _names_station
        kind = frame.type
        epoch = self.request_epoch
        linked = kind not in (wire.BEACON_PRESENCE, wire.DATAGRAM)
        token = None
        with self._mount:
            if linked and end is self._end and self.contact.admit(
                    receive_epoch=epoch, authority=self.authority, fence=self.fence):
                token = self.contact.token
        responding = linked and kind != wire.CONNECT
        names = (wire.CONNECT, wire.CONNECT_ACK, wire.DISC, wire.DISC_ACK, wire.ID, wire.BEACON_PRESENCE)
        identifies = kind in names and self.arbiter is not None and _names_station(self.arbiter, frame.call)
        width = max(1500 if fast else 500, PROFILES[profile].bandwidth if profile else 0)
        about = None
        if kind == wire.DATA:
            chunks = end.link.fsm._frame.chunks
            about = carrying(b''.join(chunks[i] for i in wire.mask_indices(frame.mask, len(chunks))))
        end.link.outbox.append((wav, epoch, linked, token, responding, identifies, width, kind, about))

    # -- the station side --------------------------------------------------

    def feed(self, samples: np.ndarray) -> None:
        """Hand received audio in from whatever thread polls the lane.

        Segmenting happens on the air thread rather than here: it carries the
        adaptive floor that decides what counts as a burst, and a floor learned
        from two threads' interleaving is not a floor.
        """
        self._audio.put((self.epoch, np.asarray(samples, float)))

    def pump(self) -> None:
        """Move one lane poll into the air. The station's receive loop calls this."""
        for at, chunk in self.lane.poll():
            epoch, floor = self.contact.receive_boundary
            if at + len(chunk) > floor:
                self._audio.put((epoch, np.asarray(chunk[max(0, floor - at):], float)))

    def start(self) -> None:
        self._stopping = False
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="station-air",
                                        daemon=True)
        self._thread.start()

    def stop(self, timeout=5.0) -> None:
        self._stopping = True
        self._running = False
        self._cmds.put(lambda: None)
        if self._thread:
            if not join(self._thread, time.monotonic() + timeout):
                raise LeaseTimeout("station air worker did not stop")
            self._thread = None
        elif self._end is not None:
            self.retire(self._end)

    # -- the air thread ----------------------------------------------------

    def _receive(self) -> bool:
        end, found = self._end, False
        while True:
            try:
                epoch, chunk = self._audio.get_nowait()
            except queue.Empty:
                break
            if epoch != self.epoch:
                continue
            if self._rx_epoch != epoch:
                self.seg, self._rx_epoch = Segmenter(), epoch
            for _, burst in self.seg.push(chunk):
                if epoch != self.epoch or end is not self._end:
                    break
                self.bursts += 1
                if end is None:
                    continue
                try:
                    self._epoch = epoch
                    end.link.on_air(to_analytic(burst))
                except Exception as exc:
                    self._log(f"sabir: burst not decoded ({exc})")
                finally:
                    self._epoch = None
                found = True
                if end.link.outbox:
                    self._transmit()
        return found

    def _send(self, end, wav, epoch, linked, token, responding, identifies, width, kind, about=None):
        self.kind, self.identifying = kind, identifies
        station = self.link.station
        if not self.arbiter or linked and token is None:
            raise Refused("Sabir could not reserve the station")
        asynchronous = getattr(station.rig, 'asynchronous', False)
        keying = _Keying(end) if asynchronous else None

        def valid():
            return (not self._stopping and self._end is end and self._closing is not end and epoch == self.epoch
                    and self.permitted(kind) and (self.fence is None or self.fence()))
        settle = station.cfg.rig.ptt.settle_s
        if len(wav) / FS > longest_burst_s(station.rig.max_key_s, settle):
            raise Refused("Sabir burst exceeds the key limit")
        with self.link.dial_exchange():
            waveform = replace(self.link.waveform, bw=str(width))
            emission = waveform.emission(station.rig.dial(), power_w=station.cfg.declared_power_w)
            request = TxRequest(LIVE if responding else ERRAND, 0, 'sabir', to_real(wav), FS, emission,
                responding=responding, identifies=identifies, settle_s=settle, contact_token=token,
                connectionless=not linked, about=about,
                authority=self.authority, control_fence=valid, admit=lambda: end.transmission("admitted"),
                on_attempt=keying.start if keying else None, owner_poll=keying.poll if keying else None,
                on_ptt=None if asynchronous else lambda on: end.ptt(on) if on or station.rig.line_state == 'low' else None)
            try:
                self.arbiter.submit(request)
            finally:
                if keying:
                    keying.finish()

    def _transmit(self):
        with self._mount:
            end = self._end
            if end is None:
                return False
            moved = bool(end.link.outbox)
            while end.link.outbox and self._closing is not end:
                try:
                    self._send(end, *end.link.outbox.pop(0))
                except (Refused, RigError, AudioError, BurstInvalidated, LeaseTimeout) as exc:
                    self.refused += 1
                    self._log(f"Sabir transmission refused: {exc}")
                    end.transmission("refused", str(exc))
                else:
                    self.sent += 1
                    end.transmission("sent")
            if not end.fsm.session:
                self.contact.close(peer_closed=end.fsm.disc_reason == DISC_REMOTE)
            return moved

    def _timers(self) -> None:
        end = self._end
        if end is None:
            return
        d = end.link.fsm.next_deadline()
        if d is not None and d <= self.clock():
            self._epoch = self.epoch
            try:
                end.link.fsm.on_timer()
            finally:
                self._epoch = None

    def _loop(self) -> None:
        try:
            self._serve()
        finally:
            if self._end is not None:
                self.retire(self._end)

    def _serve(self) -> None:
        while self._running:
            busy = False
            try:
                while True:
                    self._cmds.get_nowait()()
                    busy = True
            except queue.Empty:
                pass
            if (end := self._end) is not None:
                end.after_step()
            busy = self._transmit() or busy
            busy = self._receive() or busy
            self._timers()
            if busy:
                continue
            # Idle. Waiting on the command queue rather than sleeping means a host
            # command is acted on at once; the timeout is the granularity at which
            # a deadline or a lane poll is noticed, and 20 ms is far inside sabir's
            # shortest turnaround.
            try:
                self._cmds.get(timeout=0.02)()
            except queue.Empty:
                pass
