# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR's indexed I/O port over the station's existing capture and arbiter.

There is no device, keyer, decoder, ARQ timer or worker in this adapter. The
station feeds StreamChunks; the contact owner reads them using the existing
onair driver's sample indices. Closing the port retires only this contact.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, suppress
import math
import queue
import threading
import time

import numpy as np

from hfmodem.core.audio import StreamChunk, arm_notice
from hfmodem.core import cwid
from hfmodem.core.identification import identifies
from hfmodem.core.rig import RigError
from hfmodem.core.regulatory import centred
from hfmodem.station.arbiter import LIVE, MissedIndex, TxRequest

FS = 48000
CHUNK = 4800
_HOP_S = .0005
"""The owner's wait on the delivered count: a fraction of one 128-frame callback."""
SERVICE_S = .005
"""How often a capture read services the host: arrivals come per callback, and
servicing the endpoint on each holds the interpreter against the card."""


class _CaptureFrames(queue.Queue):
    """Bound queued PCM without charging every short card callback a full slot.

    Merge only consecutive, already queued samples. A waiting reader still gets
    each feed immediately; there is no batching delay in a receive aperture.
    """
    def put_nowait(self, frame):
        with self.not_full:
            if self.queue:
                previous = self.queue[-1]
                if (previous.samples.size and frame.samples.size
                        and previous.at + len(previous.samples) == frame.at
                        and len(previous.samples) + len(frame.samples) <= CHUNK):
                    self.queue[-1] = StreamChunk(previous.at,
                        np.concatenate((previous.samples, frame.samples)),
                        previous.faults + frame.faults, ())
                    return
            if self._qsize() >= self.maxsize:
                raise queue.Full
            self._put(frame)
            self.unfinished_tasks += 1
            self.not_empty.notify()


class StationInput:
    """One contact's passive sample-clock I/O; feed may run on the station thread.

    The first read/transmit/flush binds the contact owner. All subsequent
    consumer operations, including close, require that same thread object.
    Capture resyncs and dropped buffers are missed air, not contact retirement.
    Only a flush across this port's own completed transmission is authorized.
    """

    fs = FS

    def __init__(self, link, *, depth=512, stall_timeout=2.0, responding=lambda: False,
                 owner_poll=None, scannable=lambda: False, pull=None, contact=lambda: None):
        if (not isinstance(depth, int) or isinstance(depth, bool) or depth <= 0
                or not math.isfinite(stall_timeout) or stall_timeout <= 0
                or not callable(responding)
                or not callable(scannable) or not callable(contact)
                or owner_poll is not None and not callable(owner_poll)
                or pull is not None and not callable(pull)):
            raise ValueError('positive capture depth and finite stall timeout required')
        if link.waveform.rate != FS:
            raise ValueError('PACTOR station input requires native 48000 Hz')
        self.link = link
        self.audio = link.station.audio
        if getattr(link.station, '_receiver', None) is not None:
            from .p1rx import CallActivity
            self.call_activity = CallActivity()
        arbiter = link.station.arbiter
        history = arbiter.transmit_history() if arbiter is not None else None
        self.pos = int(self.audio.samples)
        if history is not None and history.capture_floor > self.pos:
            raise ValueError('PACTOR capture epoch must wait past retired station output')
        self._epoch_floor = self.pos
        self.channel_epoch = arbiter.receive_boundary[0] if arbiter is not None else 0
        self._birth_tx = history
        self._birth_fault_serial = getattr(getattr(link, 'lane', None), 'fault_serial', 0)
        self._next = self.pos
        self._skip_before = self.pos
        self._completed_tx = None
        self._frames = _CaptureFrames(maxsize=depth)
        self._stop = threading.Event()
        self._overflow = threading.Event()
        self._feed_lock = threading.Lock()
        self._owner = None
        self._dial_pin = self._dial = None
        self._dial_pin_lock = threading.Lock()
        self._rest = np.zeros(0, np.float32)
        self._flushes = deque(maxlen=128)
        self._fault = None
        self.stall_timeout = stall_timeout
        self.responding = responding
        self.scannable = scannable
        #: The station contact token this port's link holds, if any.
        self.contact = contact
        self._scan_token = None
        self.scan_epoch = 0
        self.capture_retired = False
        #: An unrecoverable source stall or unauthorized capture boundary.
        #: Ordinary resyncs and dropped buffers leave this false.
        self.capture_broken = False
        self.owner_poll = owner_poll
        #: Feeds this port from the station lane on the owner's own thread, so
        #: a read is never a station tick behind the card.
        self.pull = pull
        self._polling = False
        self._identifying = None
        #: The card already holds the burst whose key-up is awaited.
        self.armed = False
        self.keyed_at = None
        self._keyed_start = None
        self.ever_keyed = False
        self.keyed_s = 0.0
        self.corrected_emission_start = self.corrected_emission_end = None
        self.output_enqueue_sample = self.driver_offset_samples = None
        self.lost = self.xruns = self.underruns = 0
        self.lost_at = []
        self.air_at = []
        self.air_lost = 0
        self._source_steps = len(getattr(self.audio, 'lost_at', ()))
        self._source_holes = len(getattr(self.audio, 'air_at', ()))
        self.xrun_at = None

    @property
    def closed(self):
        return self._stop.is_set()

    @property
    def samples(self):
        return int(self.audio.samples)

    @property
    def pending_loss(self):
        return getattr(self.audio, 'pending_loss', 0)

    @property
    def backlog_n(self):
        """Capture the card has published that this owner has not read yet."""
        return max(0, self.samples - self.pos)

    @property
    def holdback(self):
        return self.audio.holdback

    @property
    def _blk(self):
        return self.audio.blocksize

    @property
    def timestamp_limitation(self):
        return getattr(self.audio, 'timestamp_limitation', None)

    @property
    def lat_provenance(self):
        return self.audio.lat_provenance

    @property
    def estimated_lost(self):
        # Core capture keeps uncertain stamp excursions out of StreamFaults.
        return getattr(self.audio, 'estimated_lost', 0)

    @property
    def _lat(self):
        return self.audio.lat

    @property
    def tx_latency_n(self):
        return self.audio.tx_latency_n

    @property
    def key_notice(self):
        return self.audio.loop_lat + arm_notice(self.audio.blocksize)

    @property
    def key_spare_n(self):
        """How far past `key_notice` a queued burst may still key: until its audio leaves the card."""
        return self.key_notice - self.audio.tx_latency_n if self.armed else 0

    def sample_now(self):
        return self.audio.sample_now()

    @property
    def keyed_start(self):
        arbiter = self.link.station.arbiter
        if (self.keyed_at is None or self.capture_broken or self.capture_retired
                or self._overflow.is_set() or arbiter is None
                or arbiter.receive_boundary[0] != self.channel_epoch):
            return None
        return self._keyed_start

    def pin_dial(self):
        with self._dial_pin_lock:
            self._pin()

    def _pin(self):
        rig = self.link.station.rig
        if self.closed:
            raise ConnectionAbortedError('PACTOR station input closed')
        if self._dial_pin is None:
            if not getattr(rig, "asynchronous", False):
                # A CAT round trip: taken once, before the contact keys,
                # because one between a placed slot and its key makes the
                # key late (capture a40d02).
                rig.dial()
            pin = rig.pin_dial()
            self._dial = pin.__enter__()
            self._dial_pin = pin

    @contextmanager
    def moving_dial(self):
        """Our contact's own held retune carries its pin to the new dial.

        Under any other hold the pin stays and the rig refuses the retune. The
        owner's next key waits on the move rather than pinning the old dial.
        """
        arbiter = self.link.station.arbiter
        if arbiter is None or not arbiter.holds_contact('pactor', self.contact()):
            yield
            return
        with self._dial_pin_lock:
            pin, self._dial_pin = self._dial_pin, None
            if pin is None:
                yield
                return
            pin.__exit__(None, None, None)
            try:
                yield
            finally:
                # Pinned here, not at the next key: a CAT read between a placed
                # slot and its key makes the key late.
                with suppress(RigError, ConnectionAbortedError):
                    self._pin()

    def unpin_dial(self):
        with self._dial_pin_lock:
            pin, self._dial_pin = self._dial_pin, None
            if pin is not None:
                pin.__exit__(None, None, None)

    @property
    def scan_token(self):
        return self._scan_token

    def begin_scan_hold(self):
        # This can run inside serial owner polling. It neither consumes capture
        # nor submits a key, and must not recursively service the endpoint.
        self._check_owner()
        if self._scan_token is not None:
            return True
        if self.closed or self._fault is not None or self._overflow.is_set():
            return False
        arbiter = self.link.station.arbiter
        if arbiter is None:
            return False
        token = arbiter.acquire_scan_hold('pactor', eligible=self.scannable)
        if token is None:
            return False
        self._scan_token = token
        self.unpin_dial()
        self.scan_epoch += 1
        self.capture_retired = True
        return True

    def end_scan_hold(self):
        self._check_owner()
        # Release is also required while unwinding a closed/faulted port.
        if self._scan_token is not None:
            self.link.station.arbiter.release_scan_hold(self._scan_token)
            self._scan_token = None
            self.scan_epoch += 1

    def clamp_late(self, at):
        return max(0, self.samples + self.key_notice - at)

    def _check_owner(self):
        if self._owner is None:
            self._owner = threading.current_thread()
        elif self._owner is not threading.current_thread():
            raise RuntimeError('PACTOR station I/O must run on its contact owner')

    def _check(self, *, service=True):
        self._check_owner()
        if self._polling:
            raise RuntimeError('PACTOR owner I/O poll cannot consume capture or transmit')
        self._check_state()
        if service and self.owner_poll is not None:
            self._polling = True
            try:
                arbiter = self.link.station.arbiter
                if arbiter is None:
                    self.owner_poll()
                else:
                    arbiter.run_owner_poll(self.owner_poll)
            except BaseException:
                self._fault = 'PACTOR owner I/O failed'
                self._stop.set()
                self.unpin_dial()
                raise
            finally:
                self._polling = False
            self._check_state()

    def service_host(self):
        """Between post-key decodes, service serial I/O without taking capture."""
        self._check()

    def _check_state(self):
        arbiter = self.link.station.arbiter
        if arbiter is not None and arbiter.receive_boundary[0] != self.channel_epoch:
            # Our own linked QSY moved the dial under the contact's hold: the card
            # clock and raster go on, and the air during the move was only missed.
            boundary = arbiter.contact_retune_boundary('pactor', self.contact(), self.channel_epoch)
            if boundary is None:
                self.capture_retired = True
            else:
                self.channel_epoch = boundary[0]
        self._sync_loss()
        if self._overflow.is_set():
            self._overflow.clear()
            self.xruns += 1
            if self.xrun_at is None:
                self.xrun_at = self.pos
        if self._fault is not None:
            raise ConnectionAbortedError(self._fault)
        if self.closed:
            raise ConnectionAbortedError('PACTOR station input closed')
        if self.capture_retired:
            raise ConnectionAbortedError('PACTOR capture retired by a retune or scanner hold')

    def _sync_loss(self):
        # Same journals consumed by onair._LossRead and _CycleEvidence. Missing
        # air moves the grid; timestamp-only steps await frame corroboration.
        steps = getattr(self.audio, 'lost_at', ())
        holes = getattr(self.audio, 'air_at', ())
        # Never advance a cursor past entries appended while copying.
        end_steps, end_holes = len(steps), len(holes)
        for at, n, silence in steps[self._source_steps:end_steps]:
            if at >= self._epoch_floor:
                self.lost_at.append((at, n, silence))
                self.lost += n
        for at, n in holes[self._source_holes:end_holes]:
            if at >= self._epoch_floor:
                self.air_at.append((at, n))
                self.air_lost += n
        self._source_steps, self._source_holes = end_steps, end_holes

    def _fail(self, reason):
        self._fault = reason
        self.capture_broken = True
        host = getattr(self, 'host', None)
        if host is not None:
            host.capture_failure = reason
        self.close()
        raise ConnectionAbortedError(reason)

    def feed(self, chunk: StreamChunk):
        """Copy bounded fresh capture from the station; never touch the host."""
        with self._feed_lock:
            if self.closed or self.capture_retired:
                return
            # A freshly published contact port may be handed older blocks
            # already waiting in the station's lane. They are outside this
            # port's epoch, including faults strictly before its birth floor.
            # Current-boundary faults are journaled by the contact; old faults
            # cannot move the new contact's grid.
            faults = tuple(f for f in chunk.faults if f.index >= self._epoch_floor and not f.at_stream_start
                and not (f.cause == 'flush' and self._birth_tx is not None
                         and self._birth_tx.sequence > 0
                         and f.index == self._birth_tx.end == self._epoch_floor
                         and f.serial <= self._birth_fault_serial))
            if chunk.at + len(chunk.samples) <= self._epoch_floor and not faults:
                return
            first = min(len(chunk.samples), max(0, self._epoch_floor - chunk.at))
            for offset in range(first, max(first + 1, len(chunk.samples)), CHUNK):
                samples = np.array(chunk.samples[offset:offset + CHUNK], np.float32, copy=True)
                part = StreamChunk(chunk.at + offset, samples,
                                   faults if offset == first else (), ())
                try:
                    self._frames.put_nowait(part)
                except queue.Full:
                    self._overflow.set()
                    self.link.lost_audio += self._others(chunk.at + offset,
                                                         chunk.at + len(chunk.samples))
                    return

    def _others(self, start, end):
        """How much of a capture span lies outside our own key."""
        # The owner thread moves both between keys.
        began, held = self.keyed_at, self.keyed_s
        if began is None:
            return end - start
        stop = began + round(held * FS) if held else end
        return end - start - max(0, min(end, stop) - max(start, began))

    def _capture(self, timeout):
        self._check(service=False)
        try:
            chunk = self._frames.get(timeout=timeout)
        except queue.Empty:
            return False
        for fault in chunk.faults:
            if fault.cause == 'flush' and fault.index in self._flushes:
                self._flushes.remove(fault.index)
            elif fault.cause in ('resync', 'timestamp loss', 'index gap', 'deque drop'):
                self.xruns += 1
                if self.xrun_at is None:
                    self.xrun_at = fault.index
            else:
                self._fail(f'station capture {fault.cause} at sample {fault.index}')
        self._sync_loss()
        end = chunk.at + len(chunk.samples)
        if end <= self._skip_before:
            # Queued pre-transmit capture is older than our authorized floor.
            return True
        if chunk.at > self._next:
            # These samples have card indices: this reader lost them, the card
            # clock did not. Match standalone ring-overrun recovery with zeros
            # at those indices, so no two sides of a hole splice into a frame.
            self.xruns += 1
            self.rx_skipped = getattr(self, 'rx_skipped', 0) + chunk.at - self._next
            self._rest = np.concatenate((np.zeros(chunk.at - self._next, np.float32),
                                         chunk.samples))
        else:
            # A duplicate suffix never replays already consumed samples.
            skip = min(len(chunk.samples), self._next - chunk.at)
            self._rest = chunk.samples[skip:]
        self._next = max(self._next, end)
        return True

    def _arrive(self, timeout):
        """One more chunk: queued, pulled off the lane, or waited for on the card.

        Pulling, the owner sleeps on the card's delivered count and wakes on
        the next callback, not on the station's next tick.
        """
        if self.pull is None:
            return self._capture(min(timeout, .05))
        if self._capture(0):
            return True
        self.pull()
        if self._capture(0):
            return True
        until = time.monotonic() + min(timeout, .05)
        while not self._stop.is_set():
            time.sleep(_HOP_S)
            if self.audio.samples > self._next or time.monotonic() >= until:
                break
        self.pull()
        return self._capture(0)

    def read(self, count):
        """Read on the card clock, marking unavailable indexed capture as silence."""
        self._check()
        count = max(0, int(count))
        parts = []
        deadline = serviced = time.monotonic()
        deadline += self.stall_timeout
        while count:
            now = time.monotonic()
            service = now - serviced >= SERVICE_S
            if service:
                serviced = now
            self._check(service=service)
            if not self._rest.size:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._fail('station capture stopped')
                if self._arrive(left):
                    deadline = time.monotonic() + self.stall_timeout
                continue
            take = min(count, len(self._rest))
            parts.append(self._rest[:take])
            self._rest = self._rest[take:]
            self.pos += take
            count -= take
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def take(self, seconds):
        return self.read(round(seconds * FS))

    def take_until(self, index):
        return self.read(max(0, int(index) - self.pos))

    def take_ready(self, index):
        """What the card has already delivered, up to `index`, without waiting.

        The pre-key drain: anything still in flight is the post-key flush's.
        """
        self._check()
        if self.pull is not None:
            self.pull()
        count = max(0, int(index) - self.pos)
        parts = []
        while count and (self._rest.size or self._capture(0)):
            take = min(count, len(self._rest))
            parts.append(self._rest[:take])
            self._rest = self._rest[take:]
            self.pos += take
            count -= take
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def read_ready(self):
        self._check()
        if self.pull is not None:
            self.pull()
        parts = []
        queued = self._frames.qsize()
        for _ in range(queued + 1):
            if self._rest.size:
                parts.append(self._rest)
                self.pos += len(self._rest)
                self._rest = np.zeros(0, np.float32)
            if not self._capture(0):
                break
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def wait_until(self, index):
        self._check()
        began = time.monotonic()
        self.audio.wait_until(index,
            deadline=began + max(0, index - self.sample_now()) / FS + self.stall_timeout,
            cancelled=self._wait_cancelled if self.owner_poll is not None else self._stop.is_set)
        self._check()
        return (time.monotonic() - began) * 1000

    def _wait_cancelled(self):
        self._check()
        return self.closed

    def flush_to(self, index):
        self._check()
        index = int(index)
        if index < self.pos:
            raise ValueError('PACTOR capture cannot move backwards')
        if index > self.pos:
            # The caller names our carrier's end on the capture. Across a capture
            # hole that is the output's end moved by the transmitter's skew
            # (onair `tx_skew`): a few hundred samples, never a whole burst.
            # Any other floor leaves the capture unplaceable: a fault of this
            # contact's capture, which ends the contact and not its owner.
            tx, self._completed_tx = self._completed_tx, None
            if tx is None or abs(index - tx[1]) >= tx[1] - tx[0]:
                self._fail('PACTOR capture flush requires its completed transmission')
        # Preserve a delivered suffix if the floor falls inside that chunk.
        rest_at = self._next - len(self._rest)
        self._rest = self._rest[max(0, index - rest_at):]
        self.pos = index
        self._next = max(self._next, index)
        self._skip_before = max(self._skip_before, index)

    @contextmanager
    def identification_scope(self, call, *, centre_hz, unproto=False, required_cw=False):
        """Credit only the native producer's configured station identity after output.

        The producer still owns the waveform, gain and guarded raster slot.
        This scope gives that emission the station's identification request
        type, so an overdue ID can discharge its own interlock.
        """
        self._check()
        arbiter = self.link.station.arbiter
        identity = arbiter.identity if arbiter is not None else None
        if (identity is None or not self._valid_id(identity, call, unproto, required_cw)
                or not math.isfinite(centre_hz)):
            raise ValueError('PACTOR ID must identify the configured station')
        if self._identifying is not None:
            raise RuntimeError('PACTOR identification scope is already active')
        # The contact retains the channel through the guarded ID.
        identity.end()
        self._identifying = (call, centre_hz, identity, unproto, identity.mode)
        try:
            yield
        finally:
            self._identifying = None

    @staticmethod
    def _valid_id(identity, call, unproto, required_cw):
        if identity.mycall != call:
            return False
        if unproto:
            return identity.mode == 'mode' and not required_cw
        return identifies(identity.mode) or required_cw and identity.mode == 'none'

    def transmit(self, audio, *, at=None, settle=0.0, key=None,
                 max_key=40.0, admit=None):
        """Use only the station arbiter, including its actual PTT notifications.

        The driver's key callback is deliberately never called: it does not own
        the station key. Producer admission is rechecked by the arbiter just
        before physical key-up. Output gain survives the arbiter's normalization.
        """
        # Owner polling can fail before submission, and must not reuse the previous start.
        self._keyed_start = None
        self._check()
        self.corrected_emission_start = self.corrected_emission_end = None
        samples = np.asarray(audio, np.float32)
        if (samples.ndim != 1 or not samples.size or not np.isfinite(samples).all()
                or not math.isfinite(settle) or settle < 0
                or not math.isfinite(max_key) or max_key <= 0
                or len(samples) / FS > max_key):
            raise ValueError('invalid or overlong PACTOR station transmission')
        station = self.link.station
        if station.arbiter is None or station.rig is None:
            raise ConnectionAbortedError('PACTOR station has no transmit owner')
        peak = float(np.max(np.abs(samples)))
        ceiling = float(station.arbiter.drive)
        if not math.isfinite(ceiling) or ceiling <= 0 or peak > ceiling + 1e-7:
            raise ValueError('PACTOR waveform exceeds the station output ceiling')
        gain = min(1.0, peak / ceiling)
        self.keyed_at = None
        self.keyed_s = 0.0

        def ptt(on):
            now = int(self.sample_now())
            if on:
                self.keyed_at = now
                self.ever_keyed = True
            elif self.keyed_at is not None:
                self.keyed_s = (now - self.keyed_at) / FS

        def current():
            # Final key admission must not run a parser or other owner work.
            self._check(service=False)
            if at is not None and self.pending_loss:
                from .onair import _MissedTxSlot, _pending_key_loss
                if _pending_key_loss(self):
                    raise _MissedTxSlot("pending capture loss")
            if 'pactor' in station.arbiter.hushed:
                from .onair import _MissedTxSlot
                raise _MissedTxSlot('while the new dial is listened to')
            if self._identifying is not None:
                call, _, identity, _, mode = self._identifying
                if (station.arbiter.identity is not identity or identity.mycall != call
                        or identity.mode != mode):
                    raise ValueError('PACTOR station identity changed before keying')
            if admit is not None:
                admit()

        current()
        self.pin_dial()
        unproto = self._identifying is not None and self._identifying[3]
        emission = (self.link.waveform.emission(self._dial,
                        power_w=station.cfg.declared_power_w)
                    if self._identifying is None or unproto else
                    centred(self._dial, cwid.BANDWIDTH_HZ,
                            centre_hz=self._identifying[1], power_w=station.cfg.declared_power_w))
        request = TxRequest(priority=LIVE, seq=0,
            protocol='pactor' if self._identifying is None else 'ident', audio=samples,
            about=dict(packet_kind='unproto', call=self._identifying[0]) if unproto else None,
            rate=FS, at=at, settle_s=settle, responding=self.responding(), gain=gain,
            emission=emission,
            on_ptt=ptt, admit=current,
            owner_poll=self._check if self.owner_poll is not None else None)
        history = station.arbiter.transmit_history()
        self.armed = True
        try:
            end = station.arbiter.submit(request)
        except MissedIndex as exc:
            from .onair import _MissedTxSlot
            raise _MissedTxSlot(exc.shortfall) from exc
        except BaseException:
            retired = station.arbiter.transmit_history()
            if (self.keyed_at is not None and retired.sequence > history.sequence
                    and retired.request_ref is not None and retired.request_ref() is request):
                self.corrected_emission_start = retired.emission_start
                self._keyed_start = retired.emission_start
            raise
        finally:
            self.armed = False
        first = end - len(samples)
        self.corrected_emission_start, self.corrected_emission_end = first, end
        self._keyed_start = first
        self._completed_tx = first, end
        self._flushes.append(end)
        return first, end

    def cancel(self):
        """Wake an owner from another thread without touching its host state."""
        self._stop.set()
        self.unpin_dial()

    def close(self):
        self._check_owner()
        if self._polling:
            raise RuntimeError('PACTOR owner I/O poll must cancel instead of closing capture')
        self.end_scan_hold()
        self.unpin_dial()
        with self._feed_lock:
            self._stop.set()
            self._rest = np.zeros(0, np.float32)
            while True:
                try:
                    self._frames.get_nowait()
                except queue.Empty:
                    break

    def clock_report(self):
        return f'PACTOR station clock: sample {self.samples}; shared station capture'

    # A contact on the station path is recorded by the station's own capture,
    # which already holds the session's rx and submitted-tx lanes under its
    # policy. The contact names that recording rather than writing a second one.
    @property
    def _rec(self):
        capture = getattr(self.link.station, 'capture', None)
        return None if capture is None else capture.session

    @property
    def _rx_lane(self):
        return self.link.station.capture.rx

    def stream_report(self):
        rec = self._rec
        where = ('no station capture' if rec is None else 'station recording off' if rec.policy == 'off'
                 else f'recorded by the station capture {rec.directory} ({rec.policy})')
        return (f'PACTOR station input: {"closed" if self.closed else "open"}; '
                f'{self._fault or "no capture fault"}; {where}')
