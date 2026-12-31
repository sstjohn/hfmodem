# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Single VARA owner cadence shared by station and standalone audio launchers."""
from ..vara import completion as _completion

from contextlib import contextmanager
from collections import deque
import queue
import time
import threading

import numpy as np

from hfhost.waits import wait_until

from .vara_modem import VaraHostModem
from .modem_core import ModemObserver
from ..rx.receive_context import ReceiveContext
from ..vara import vara_frames as VF, vara_mfsk as MK
from ..vara.vara_arq import VaraState, _CLEAR_DB, _top3_track, _span
from ..rx.bw500_features import payload_fit


class KissObserver(ModemObserver):
    """The standing modem's observer; reads the runtime's port at delivery, since the
    owner may run before the server binds it."""
    def __init__(self, runtime):
        self.runtime = runtime

    def modem_broadcast(self, result):
        kiss = self.runtime._kiss
        if kiss is not None:
            kiss.deliver_frame(result.command, result.encode())

    def modem_beacon(self, result):
        kiss = self.runtime._kiss
        if kiss is not None:
            kiss.deliver(result.text.ljust(20))

    def modem_connected(self, src, dst, bw): pass
    def modem_disconnected(self): pass
    def modem_ptt(self, on): pass
    def modem_buffer(self, nbytes): pass
    def modem_data_received(self, blob): pass
    def modem_forced_frame_refused(self): pass


class RetuneRequest:
    """One local owner transaction; cancellation cannot race an executing tune."""
    def __init__(self, callback, modem, station, receive_cursor, unkeyed, valid):
        self.callback, self.modem, self.station = callback, modem, station
        self.receive_cursor, self.unkeyed, self.valid = receive_cursor, unkeyed, valid
        self.done, self.error, self.cancelled = False, None, False
        self._lock = threading.Lock()

    def cancel(self, *, timeout=-1):
        if not (self._lock.acquire() if timeout < 0 else
                wait_until(lambda r: self._lock.acquire(True, r), time.monotonic() + timeout)):
            raise TimeoutError('Receiver retune cancellation timed out')
        try:
            if self.done:
                return False
            self.cancelled = self.done = True
            return True
        finally:
            self._lock.release()


class Invitation(RetuneRequest):
    """Watch one invited dial, then listen there for two idle intervals."""
    moved = False
    listen_s = 8

    def __init__(self, callback, modem, unkeyed, valid, offset, record, deadline):
        station = modem.station
        super().__init__(callback, modem, station, 0, unkeyed, valid)
        self.record = record
        self.end = station.payload_ledger.accepted + len(record)
        self.deadline = deadline
        self.kind = VF.for_bw(VF.SESSION_TURN_IDLE_RESPONDER, station.bw)
        self.tones = np.asarray(VF.handshake_tones(station.caller, self.kind))
        self.reset(offset)

    def reset(self, offset):
        self.shift = round(offset * MK.NFFT / MK.FS)
        low, high = min(self.kind.tones.carriers), max(self.kind.tones.carriers)
        self.band = low + self.shift - 2, high + self.shift + 2
        self.samples = np.empty(0)
        self.cursor = None
        self.next_scan = 0
        self.fresh_until = None

    def pending(self):
        hs = self.station
        ledger = hs.payload_ledger
        return (ledger.accepted == self.end and 0 < ledger.pending <= len(self.record)
                and hs._final_short_over() and hs._pending_answer_at is not None
                and ledger.unconfirmed == self.record[-ledger.pending:])

    def ready(self, now):
        """Only the last keyed burst can be confirmed on the invited dial."""
        if not self.pending():
            self.station.qsy_watch = None
            return False
        self.station.qsy_watch = self
        left = min(self.station.closes_in(), self.deadline - now)
        return self.heard() or left <= self.listen_s + 1

    def heard(self):
        until, self.fresh_until = self.fresh_until, None
        return until is not None and self.station._clock() <= until

    def feed(self, samples, start, backlog):
        if self.band[0] < 1 or self.band[1] >= MK.NFFT // 2:
            return
        if self.cursor != start:
            self.samples = np.empty(0)
            self.fresh_until = None
        self.cursor = start + len(samples)
        self.samples = np.concatenate((self.samples, samples))[-2 * MK.FS:]
        if len(self.samples) < _span(self.kind) or self.cursor < self.next_scan:
            return
        # Four alignments per symbol, only the invited channel's bins.
        self.next_scan = self.cursor + MK.FS // 5
        grid = MK.HOP // 4
        bins, clear, _ = _top3_track(self.samples, grid, self.band)
        heard, at = payload_fit(bins[:, 0] - self.shift, clear[:, 0], self.tones,
                                (-1, 0, 1), 1, len(self.samples), len(self.tones),
                                MK.HOP, MK._WOFF, MK.STRIDE, grid, _CLEAR_DB)
        live = heard >= 0
        tail = (len(self.samples) - at - _span(self.kind)) / MK.FS
        self.fresh_until = None
        if (at >= 0 and tail >= .2 and live[0] and live[-1] and live.sum() >= 21
                and np.array_equal(heard[live], self.tones[live])):
            self.fresh_until = self.station._clock() + .5 - tail - backlog


class AudioHostRuntime:
    """Single audio owner; the TCP accept thread only creates/queues adapters."""
    def __init__(self, transport, *, high_speed=True, answer_cipher_modes='none',
                 regulatory='', clock=time.monotonic):
        self.transport = transport
        self.receive_context = getattr(transport, 'receive_context', None) or ReceiveContext(
            sample_start=getattr(transport, 'input_clock', 0),
            tune_epoch=getattr(transport, 'tune_epoch', 0))
        transport.receive_context = self.receive_context
        bind = getattr(transport, "bind_receive_context", None)
        if bind is not None:
            bind(self.receive_context)
        self.high_speed = high_speed
        self.answer_cipher_modes, self.regulatory = answer_cipher_modes, regulatory
        self.clock = clock
        self._new = queue.Queue(maxsize=1)
        self.modem = None
        self._standing = None
        self._kiss = None
        self.kiss_tx_queue = None
        self._station = None
        self._attempt_end = 0.0
        self._setup_window_started = False
        self._retry_at = 0.0
        self._request_listen_end = 0.0
        self._idle_at = 0.0
        self._progress = None
        self._state = None
        self._unkey_sequence = None
        self._idle_unkey = None
        self._diagnostic_modem = None
        self._payload_credit = (0, 0)
        self._evidence_lock = threading.Lock()
        self._payload_evidence = ()
        self._payload_boundaries = deque(maxlen=4096)
        self._evidence_consumers = 0
        self._evidence_sequence = None
        self._retunes = queue.Queue(maxsize=1)
        self._retune = None

    def bind_kiss(self, kiss, tx_queue):
        self._kiss = kiss
        self.kiss_tx_queue = tx_queue

    def _standing_modem(self):
        modem = VaraHostModem(self.transport, high_speed=self.high_speed, clock=self.clock,
                              answer_cipher_modes=self.answer_cipher_modes,
                              regulatory=self.regulatory,
                              kiss_tx_queue=self.kiss_tx_queue, receive_context=self.receive_context)
        modem.start(KissObserver(self))
        self._standing = modem
        return modem

    def _retire_modem(self):
        if self.modem is None:
            return
        self.modem.stop()
        self.modem.poll()
        unkeyed = getattr(self.transport, 'unkey_confirmed', None)
        if self.modem._ptt_active or (unkeyed is not None and not unkeyed()):
            raise RuntimeError('Standing modem physical unkey was not confirmed')
        retire = getattr(self.transport, 'retire_contact', None)
        if retire is not None:
            retire(self.modem, idle=True)
        self._standing = None

    def request_retune(self, callback, *, modem, station, receive_cursor, unkeyed, valid):
        """Queue a receiver move, preserving the live modem and original-byte debt.

        The callback runs on the audio owner only after the received final over
        was acknowledged, the peer completed its handback, and the physical key
        is verified down. Leaving with the handback still owed strands that
        receive state on the new frequency before the peer can finish on CF.
        """
        if receive_cursor <= 0:
            raise ValueError('Receiver retune needs a received payload cursor')
        request = RetuneRequest(callback, modem, station, receive_cursor, unkeyed, valid)
        self._retunes.put_nowait(request)
        return request

    def watch_invitation(self, callback, *, unkeyed, valid, offset, record, timeout):
        modem = self.modem
        if modem is None or not offset:
            return None
        with modem._lock:
            hs = modem.station
            if not (hs.chat and hs.role == 'initiator' and hs.state == VaraState.CONNECTED
                    and not modem.unacknowledged):
                return None
            request = Invitation(callback, modem, unkeyed, valid, offset, record, self.clock() + timeout)
            self._retunes.put_nowait(request)
            return request

    def _listen_on_target(self, request):
        hs = request.station
        if not request.pending() or self.clock() >= request.deadline:
            hs._disconnected('no answer on the invited frequency')
        else:
            if (not request.heard() or request.modem._ptt_active
                    or not request.unkeyed() or self.transport.receiving
                    or self.transport.channel_active(hs.bw)):
                return False
            hs.io.listen_only = False
            hs._acknowledged_by_idle('on the invited frequency')
        hs.qsy_watch = None
        request.done = True
        self._retune = None
        return True

    def _service_retune(self):
        if self._retune is None:
            try:
                self._retune = self._retunes.get_nowait()
            except queue.Empty:
                return False
        request = self._retune
        invitation = isinstance(request, Invitation)
        with request._lock, request.modem._lock:
            try:
                modem = self.modem
                if (request.done or modem is not request.modem or modem.station is not request.station
                        or modem.observer is None or modem._stopping or not modem._intent_active
                        or modem._admission_closing
                        or modem.station.state != VaraState.CONNECTED or not request.valid()):
                    if invitation:
                        request.station.qsy_watch = None
                        if request.moved and request.station.state == VaraState.CONNECTED:
                            request.station._disconnected('invitation cancelled')
                    if not request.done:
                        request.error = RuntimeError('Link changed before receiver retune')
                    request.done = True
                    self._retune = None
                    return False
                if invitation:
                    if request.moved:
                        return self._listen_on_target(request)
                    if not request.ready(self.clock()):
                        return False
                if modem.received_ack_cursor < max(request.receive_cursor, modem.received_cursor):
                    return False
                # A local DATA ACK only advances received_ack_cursor. The
                # sender still owes its handback on the original frequency.
                # KQ4UGU 2026-10-25: tuning 109 ms after unkey discarded that
                # opportunity and left the receiver awaiting release for 81 s.
                if getattr(modem.station, '_answer_owed', None) is not None:
                    return False
                if modem._ptt_active or not request.unkeyed():
                    return False
                reset = getattr(self.transport, 'retuned', None)
                if reset is None:
                    raise RuntimeError('Transport cannot retire old-frequency receive samples')
                try:
                    request.callback()
                finally:
                    # Even a failed CAT operation may have moved the receiver.
                    reset()
                    if hasattr(self.transport, 'tune_epoch'):
                        if getattr(modem.station, '_tune_epoch', None) != self.transport.tune_epoch:
                            modem.station.retuned(tune_epoch=self.transport.tune_epoch)
                    else:
                        modem.station.retuned()
                if invitation:
                    modem.station.io.listen_only = True
                    request.reset(0)
                    request.deadline = self.clock() + request.listen_s
                    request.moved = True
                else:
                    request.done = True
                    self._retune = None
                return True
            except BaseException as error:
                request.error, request.done = error, True
                self._retune = None
                # A tune failure leaves frequency uncertain: stop the owner.
                raise

    def modem_factory(self, *, authority=None, fence=None):
        modem = VaraHostModem(self.transport, high_speed=self.high_speed, clock=self.clock,
                              answer_cipher_modes=self.answer_cipher_modes,
                              regulatory=self.regulatory,
                              kiss_tx_queue=self.kiss_tx_queue, receive_context=self.receive_context,
                              payload_boundary=self._record_payload_boundary,
                              authority=authority, control_fence=fence)
        try:
            self._new.put_nowait(modem)
        except queue.Full:
            raise ConnectionAbortedError('prior VARA attachment awaits its owner') from None
        return modem

    @contextmanager
    def subscribe_payload_evidence(self):
        with self._evidence_lock:
            self._evidence_consumers += 1
        try:
            yield self.payload_evidence
        finally:
            with self._evidence_lock:
                self._evidence_consumers -= 1
                if not self._evidence_consumers:
                    self._payload_evidence = ()
                    self._payload_boundaries.clear()
                    self._evidence_sequence = None

    def payload_evidence(self):
        with self._evidence_lock:
            return self._payload_evidence

    def _record_payload_boundary(self, boundary):
        with self._evidence_lock:
            if self._evidence_consumers:
                self._payload_boundaries.append(boundary)

    def payload_boundaries(self):
        """Recover immutable notification tokens; a missing token is unknown.

        Direct observers receive each token before its host notification.
        This bounded history supports recovery, never an inference that the
        newest ledger belongs to the newest Client generation.
        """
        with self._evidence_lock:
            return tuple(self._payload_boundaries)

    def _report_payload_credit(self):
        """Observe the original-byte ledger on its owner thread, never BUFFER guesses."""
        if self.modem is None:
            return
        with self._evidence_lock:
            if self._evidence_consumers:
                sequence = (self.modem, self.modem.payload_evidence_sequence)
                if sequence != self._evidence_sequence:
                    self._payload_evidence = self.modem.payload_evidence()
                    self._evidence_sequence = sequence
        if self.modem is not self._diagnostic_modem:
            self._diagnostic_modem = self.modem
            self._payload_credit = (0, 0)
        credit = (getattr(self.modem, 'confirmed_total', 0),
                  getattr(self.modem, 'discarded_total', 0))
        previous, self._payload_credit = self._payload_credit, credit
        notify = getattr(self.transport, 'diagnostic', None)
        if notify is not None:
            for kind, total, before in zip(('acknowledged', 'discarded'), credit, previous):
                if total > before:
                    try:
                        fields = dict(bytes=total-before)
                        if getattr(self.modem, 'authority', None) is not None:
                            fields['authority'] = self.modem.authority
                        notify(kind, **fields)
                    except Exception:
                        pass  # An observer must not interfere with the modem owner.

    def step(self, timeout=0.05):
        before = getattr(self.transport, 'before_step', None)
        if before is not None:
            before()
        if self.modem:
            self.modem.poll()  # detach/abort old clients before serving the next
            self._report_payload_credit()
        while not self._new.empty():
            self._retire_modem()
            self.modem = self._new.get()
        if self.modem is None or (getattr(self.modem, '_stopping', False) and self.modem.observer is None):
            self._retire_modem()
            self.modem = self._standing_modem()
        if self.modem:
            self.modem.kiss_tx_queue = self.kiss_tx_queue
            self.modem.poll()
        if self._service_retune():
            return
        hs = self.modem.station if self.modem and self.modem.observer else None
        self.transport.hs = hs
        self.transport.cq_sink = hs.io.cq_sink if hs is not None else None
        epoch = getattr(self.transport, 'receive_epoch',
                        getattr(self.transport, '_rx_generation', None))
        if hs is not None:
            request = getattr(hs, 'final_request_due_in', lambda: None)()
            if request is not None:
                timeout = min(timeout, request)
        burst = self.transport.next_rx_burst(timeout=timeout, hs=hs)
        if hs is None:
            return
        self.modem.poll()
        if self._service_retune():
            return
        if (hs is not self.modem.station or self.modem.observer is None
                or epoch != getattr(self.transport, 'receive_epoch',
                                    getattr(self.transport, '_rx_generation', None))):
            return  # The attachment was retired while the receiver waited.
        if getattr(hs.io, 'listen_only', False):
            return
        if burst is not None:
            start = getattr(self.transport, 'burst_start', None)
            if start is None:
                hs.on_rx_audio(burst)
            else:
                hs.on_rx_audio(burst, sample_start=start,
                               backlog=getattr(self.transport, 'burst_backlog', 0))
        if self._service_retune():
            return
        active = getattr(self.transport, 'channel_active', None)
        self.modem.report_channel_activity(
            self.transport.receiving if active is None else active(hs.io.busy_width),
            kiss_active=self.transport.kiss_receiving)
        self._service_timers(hs)
        self.modem.poll()
        if self.kiss_tx_queue is not None:
            self.modem.service_kiss_queue()
        self._report_payload_credit()

    def _service_timers(self, hs):
        """Native protocol cadence; the caller owns timer admission."""
        now = self.clock()
        if hs is not self._station:
            self._station = hs
            self._idle_at = now + 10
            self._progress = None
            self._state = None
        if hs.state == VaraState.CONNECTING and self._state != VaraState.CONNECTING:
            pending_at = self.modem.incoming_pending_at
            # A station abandons an incomplete inbound handshake 30 s
            # after PENDING. Anchor before our response TX, not after unkey.
            self._attempt_end = pending_at + 30 if pending_at is not None else now + 60
            self._setup_window_started = False
            self._retry_at = now + 8
            self._request_listen_end = 0.0
            self._unkey_sequence = None
        self._state = hs.state

        def connect_cadence(now):
            if self.modem.incoming_pending:
                self._attempt_end = self.modem.incoming_pending_at + 30
            elif hs.connect_setup_pending and not self._setup_window_started:
                # A valid response advances acquisition to setup. On 2026-10-25
                # a BBS gateway answered the last request; our setup crossed the
                # request deadline and we aborted immediately after unkey.
                # Give this stage one bounded window, anchored to actual TX.
                # Neither repeated responses/setups nor a restart replenish it.
                anchor = self.modem.last_unkey_at
                self._attempt_end = max(self._attempt_end,
                                        (now if anchor is None else anchor) + 30)
                self._setup_window_started = True
            quiet = self.modem.connect_retry_quiet_seconds
            # A setup sent inside RX processing must get its own receive window,
            # even when CHAT keeps the ordinary connect-request cadence.
            anchor_unkey = quiet is not None or getattr(hs, 'connect_setup_pending', False)
            if anchor_unkey and self._unkey_sequence != self.modem.unkey_sequence:
                gap = quiet if quiet is not None and hs.connect_request_pending else 8
                anchor = self.modem.last_unkey_at
                self._retry_at = (now if anchor is None else anchor) + gap
            if self._unkey_sequence != self.modem.unkey_sequence:
                self._unkey_sequence = self.modem.unkey_sequence
                if hs.connect_request_pending and self.modem.last_unkey_at is not None:
                    self._request_listen_end = self._retry_at
            expired = now >= self._attempt_end
            # The deadline stops new requests; it cannot take back a sent one's reply window.
            listening = hs.connect_request_pending and now < self._request_listen_end
            if expired and not listening:
                self.modem.abort()
                if not self.modem.connected and not self.modem.incoming_pending:
                    self.modem.observer.modem_disconnected()
            elif hs.connect_request_pending and self.modem.channel_busy:
                # A burst can dip below the detector for a moment, so a call is
                # repeated only once the channel has stayed clear.
                return
            elif not expired and now >= self._retry_at and not self.transport.receiving:
                def retry_completed(_):
                    gap = quiet if quiet is not None and hs.connect_request_pending else 8
                    anchor = self.modem.last_unkey_at
                    keyed = self._unkey_sequence != self.modem.unkey_sequence
                    self._retry_at = ((anchor if anchor_unkey and keyed and anchor is not None else self.clock()) + gap)
                    if keyed and hs.connect_request_pending and anchor is not None:
                        self._request_listen_end = self._retry_at
                    self._unkey_sequence = self.modem.unkey_sequence
                return _completion.then(hs.retry_connect(), retry_completed)

        if hs.state == VaraState.CONNECTING:
            if hs.connect_request_pending and now >= max(self._attempt_end, self._request_listen_end):
                return _completion.then(hs.on_rx_stream((), flush=True, final=True),
                                        lambda _: connect_cadence(self.clock()))
            return connect_cadence(now)
        if hs.state != VaraState.CONNECTED:
            return
        progress = (hs.progress, hs.idle_keyed)
        if progress != self._progress:
            self._progress, self._idle_at = progress, now + 10
        # Every transmission opens a reply window, including a turnaround
        # ask that moves neither counter: shackbook 2026-10-28 re-asked
        # 0.7 s behind its own ask and lost the grant keyed into the gap.
        if self._idle_unkey != self.modem.unkey_sequence:
            self._idle_unkey = self.modem.unkey_sequence
            anchor = self.modem.last_unkey_at
            if anchor is not None:
                self._idle_at = max(self._idle_at, anchor + 10)

        def idle_completed(_):
            self._idle_at = self.clock() + 10

        def final_request_completed(serviced):
            if serviced:
                self._progress = (hs.progress, hs.idle_keyed)
                self._idle_at = self.clock() + 10
            elif not self.transport.receiving:
                query = hs.intermediate_query_due_in()
                retry = hs.data_retry_due_in()
                poll = hs.idle_poll_due_in()
                if query is not None and query <= 0:
                    return _completion.then(hs.query_intermediate_answer(), lambda _: None)
                elif retry is not None and retry <= 0:
                    return _completion.then(hs.retry_data_over(), lambda _: None)
                elif poll is not None and poll <= 0:
                    return _completion.then(hs.idle_keepalive(), idle_completed)
                elif now >= self._idle_at:
                    return _completion.then(hs.idle_keepalive(), idle_completed)

        return _completion.then(getattr(hs, 'service_final_request', lambda: False)(),
                                final_request_completed)
