# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA station transport: indexed capture, one owner, no device or PTT owner."""
from collections import deque
import logging
import queue
import threading
import time

import numpy as np

from hfmodem.core import gil, mark
from hfmodem.core.audio import CARD_RATE_HZ, AudioError
from hfmodem.core.recording import inherit_boundaries
from hfhost.waits import join, wait_until

from .audio_runtime import AudioHostRuntime
from .busy_gate import BandGate
from .ui_channel import UIChannel
from .kiss_tx import KissTxDisposition as TxDisposition, KissTxQueue
from ..monitor import Segmenter
from ..vara.vara_arq import VaraIO, VaraState

log = logging.getLogger(__name__)
RATE = 48000
CHUNK = 4800
# The standalone transport discards 0.1 s past transmission, bounded by the
# earliest measured peer answer. This station seam still needs physical timing
# qualification; it does not infer the hardware's mute recovery from software.
ECHO_GUARD = 4800
# A receive backlog past this is logged, and again when it clears. Only the lag
# past it ages VARA frames: the freshness limits were proven with a healthy
# host's lag inside them.
LAG_NOTICE = RATE // 10
# While a link or its setup is up, the delay past LAG_NOTICE goes to the
# session record as its largest figure, no more often than this.
LATE_REPORT_S = 1.


class CaptureFault(ConnectionAbortedError):
    """Capture ended under a contact: it ends that link, never the station's
    VARA. A card gap or a full receive queue is missed air and never raises this."""


#: The bursts a link opens with, by their packet kinds: a call, and a mail and a chat station's answers.
_OPENINGS = 'connect-request', 'connect-response', 'session-chat-setup-response'


class StationTransport(VaraIO):
    station_ptt = True
    def __init__(self, link):
        self.link = link
        self.rx_width = getattr(link.station, 'rx_width', None)
        from hfmodem.station.contact import ContactOwner
        from hfmodem.station.link import marks_openings
        self.contact = ContactOwner(link.station.arbiter, 'vara')
        self._marked = marks_openings(link.station, 'vara')
        self._init_receive_state()

    @property
    def overheard(self):
        return getattr(self.link.station, 'overheard', None)

    def _init_receive_state(self):
        self._channel_boundary = self.contact.receive_boundary
        self._claimant = None
        self._claimant_lock = threading.Lock()
        self.frames = queue.Queue(maxsize=128)
        self.fault = threading.Event()
        self._fault_lock = threading.Lock()
        self._fault_at = None
        self._attached_at = 0
        self.stop = threading.Event()
        self._hs = None
        self.tune_epoch = self._decoder_epoch = 0
        self._rx_generation = 0
        self._skip_before = 0
        self.input_clock = 0
        self._rx_end = None
        self._segment_start = None
        self.burst_start = None
        self._band = BandGate()
        self._segmenter = Segmenter()
        self._ui_channel = UIChannel(self._segmenter, getattr(self, "receive_context", None))
        self._bursts = deque()
        self._metadata = None
        self._sent = False
        self._kiss_keyed = self._physical_keyed = self._keying = False
        self._freshness = (0, 0)
        self._seen_flush = 0
        self._lagging = False
        self._late, self._late_said = 0, float('-inf')
        self.burst_backlog = 0
        self.messages = deque(maxlen=128)

    def diagnostic(self, kind, *, authority=None, **fields):
        router = getattr(self.link.station, 'diagnostics', None)
        if router is not None:
            router.put(kind, authority=authority, **fields)

    @property
    def hs(self):
        return self._hs

    @hs.setter
    def hs(self, value):
        if value is not self._hs:
            self._decoder_epoch = max(self._decoder_epoch,
                                      getattr(self._hs, '_decoder_epoch', 0)) + 1
            self._hs = value
            if value is not None:
                # Capture lost before this attachment is not its fault, as
                # preflight forgives the stream's first callback.
                self._attached_at = int(self.link.station.audio.samples)
                bind = getattr(value, 'bind_capture', None)
                if bind is not None:
                    bind(self.tune_epoch, self._decoder_epoch)
                value.receive_context = getattr(self, "receive_context", None)
                if value.receive_context is not None:
                    value.cq_detector = value.receive_context.detector

    def discontinuity(self, at):
        with self._fault_lock:
            self._fault_at = at if self._fault_at is None else max(self._fault_at, at)
            self.fault.set()

    def capture_gap(self, at, filled):
        """A card overflow or index gap: the link rides it like a fade."""
        self.warning(f'VARA capture gap at sample {at}: '
                     + (f'{filled} samples ({filled * 1e3 / RATE:.1f} ms) refilled with silence'
                        if filled else 'the card index ran on unbroken')
                     + '; receive continues')

    def _resume_live(self, hs):
        """Drop the queued backlog with the audio it had no room for, and listen
        from now. A reply is timed against how much the handshake has heard since
        our key, so the missed span is credited as heard."""
        floor = int(self.link.station.audio.samples)
        missed = max(0, floor - max(self._attached_at, self._skip_before, self._rx_end or 0))
        self._reset_rx(floor)
        credit = getattr(hs, 'rx_missed', None)
        if credit is not None:
            credit(missed)
        return missed

    def _capture_ended(self):
        alive = getattr(self.link.station.audio, 'alive', None)
        try:
            if alive is not None:
                alive()
        except AudioError as error:
            reconnect = getattr(self.link.station, 'reconnect', None)
            if reconnect is not None and reconnect.explains(error):
                return None
            return str(error)
        return None

    def bind_receive_context(self, context):
        self.receive_context = context
        self._ui_channel = UIChannel(self._segmenter, context)

    def bind_station(self, value):
        self.hs = value

    def _reset_rx(self, floor, *, advance_generation=True):
        self._skip_before = max(self._skip_before, floor)
        if advance_generation:
            self._rx_generation += 1
            with self.frames.mutex:
                self.frames.queue.clear()
        self._band.restart()
        self._segmenter = Segmenter()
        self._ui_channel = UIChannel(self._segmenter, getattr(self, "receive_context", None))
        self._bursts.clear()
        self._segment_start = None
        self._rx_end = floor
        self.burst_start = None
        self.burst_backlog = 0
        self.input_clock = max(self.input_clock, floor)
        context = getattr(self, "receive_context", None)
        if context is not None:
            context.gap(floor)
        gap = getattr(self.hs, 'rx_gap', None)
        if gap is not None:
            gap(floor)

    def retuned(self, *, floor=None):
        boundary = self.contact.receive_boundary
        self.tune_epoch += 1
        self._reset_rx(int(self.link.station.audio.samples) if floor is None else floor)
        context = getattr(self, "receive_context", None)
        if context is not None:
            context.retune(self.tune_epoch, self.input_clock)
        retune = getattr(self.hs, 'retuned', None)
        if retune is not None:
            retune(tune_epoch=self.tune_epoch)
        elif self.hs is not None:
            self.hs._reset_stream()
        self._channel_boundary = boundary

    def _receive_frontier(self, hs):
        report = getattr(hs, 'set_receive_frontier', None)
        if report is not None:
            from ..arq.phy import RECEIVE_BACKWARD_REACH
            oldest = (self._segment_start + self._segmenter.oldest_retained_sample
                      if self._segment_start is not None else self.input_clock)
            starts = [oldest, *(at for at, _ in self._bursts)]
            if self.burst_start is not None:
                starts.append(self.burst_start)
            with self.frames.mutex:
                starts.extend(max(at, self._skip_before) for generation, at, _ in self.frames.queue
                              if generation == self._rx_generation)
            report('segmented', min(starts) - RECEIVE_BACKWARD_REACH)

    @property
    def receive_epoch(self):
        return self._rx_generation, self._freshness[0], self.contact.receive_boundary[0]

    def flushed(self, at):
        serial, floor = self._freshness
        self._freshness = serial+1, max(floor, at)

    def before_step(self):
        boundary = self.contact.receive_boundary
        if boundary != self._channel_boundary:
            self.retuned(floor=max(boundary[1], int(self.link.station.audio.samples)))
        serial, floor = self._freshness
        if serial != self._seen_flush:
            self._reset_rx(floor, advance_generation=False)
            if self.hs is not None:
                self.hs._reset_stream()
            self._seen_flush = serial

    @property
    def receiving(self):
        return self._segmenter is not None and bool(self._segmenter.inb)

    def channel_active(self, bw):
        if str(bw) == '500':
            return self._ui_channel.qualified or self._band.active
        return self._ui_channel.active

    @property
    def kiss_receiving(self):
        return self._ui_channel.active

    def feed(self, at, samples):
        if self.stop.is_set():
            return
        self.input_clock = max(self.input_clock, at + len(samples))
        if self._keying:
            return      # Our own key: tx() resumes reading past its end.
        generation = self._rx_generation
        for start in range(0, len(samples), CHUNK):
            try:
                self.frames.put_nowait((generation, at+start,
                    np.array(samples[start:start+CHUNK], np.float32, copy=True)))
            except queue.Full:
                self.discontinuity(at+start)
                return

    def key(self, on):
        # The physical key belongs exclusively to ProtocolLink's arbiter.
        if on:
            self._sent = False

    def tx_metadata(self, **details):
        if details.get('packet_kind') == 'data' and self.hs is not None and 'payload_bytes' in details:
            details['payload'] = self.hs.payload_ledger.unconfirmed[:details['payload_bytes']]
        self._metadata = details

    def tx(self, samples, *, marks=None):
        self._sent = False
        self._kiss_keyed = False
        if (self.stop.is_set() or self.fault.is_set()
                or self._seen_flush != self._freshness[0]):
            return
        metadata, self._metadata = self._metadata, None
        if metadata is None or str(metadata.get('bandwidth_hz')) not in ('500', '2300', '2750'):
            raise ValueError('VARA burst lacks a qualified bandwidth declaration')
        if self._marked and str(metadata.get('packet_kind')).startswith(_OPENINGS):
            samples = mark.put(samples, CARD_RATE_HZ)
        self._reset_rx(int(self.link.station.audio.samples))
        # Only a host-owned handshake carries chat authority; a bare VaraIO has none.
        modem = getattr(self.hs.io, 'modem', None) if self.hs is not None else None
        self.link._transmitting = self._keying = True
        try:
            playback = {'marks': marks} if marks is not None else {}
            self._sent = self.link.emit(samples, str(metadata['bandwidth_hz']),
                                       **playback,
                                       on_ptt=self._report_ptt, about=metadata,
                                       authority=getattr(modem, 'authority', None),
                                       fence=getattr(modem, 'control_fence', None),
                                       responding=self.hs is not None and
                                       (self.hs.role == 'responder' or
                                        self.hs.state in (VaraState.CONNECTED, VaraState.DISCONNECTING)))
        finally:
            self._skip_before = max(self._skip_before,
                int(self.link.station.audio.samples)+ECHO_GUARD)
            self.link._transmitting = self._keying = False

    def _report_ptt(self, on):
        self._physical_keyed = bool(on)
        self._kiss_keyed |= bool(on)
        if self.hs is not None:
            self.hs.io.report_ptt(on)

    def unkey_confirmed(self):
        rig = getattr(self.link.station, 'rig', None)
        return (not self._physical_keyed and not getattr(rig, 'retired', False)
                and getattr(rig, 'line_state', 'low') in ('low', 'none'))

    def admit_kiss(self, modem):
        arbiter = self.link.station.arbiter
        if (self.stop.is_set() or self.fault.is_set() or arbiter is None
                or 'vara' in getattr(arbiter, 'disabled', ())
                or getattr(getattr(self.link.station, 'rig', None), 'retired', False)):
            return TxDisposition.REFUSED_BEFORE_KEY
        if (getattr(getattr(self.link.station, 'rig', None), 'keyed', False)
                or not self.admit_contact(modem)):
            return TxDisposition.CONTENDED
        return None

    def kiss_tx_result(self):
        if self._sent:
            return TxDisposition.SENT
        return (TxDisposition.PARTIAL if self._kiss_keyed
                else TxDisposition.REFUSED_BEFORE_KEY)

    def tx_went_out(self):
        return self._sent

    def tx_playback_end(self):
        """Monotonic last-sample time for the successful burst just emitted."""
        return self.link.playback_ended_at if self._sent else None

    def pending(self):
        pass

    def admit_contact(self, modem):
        with self._claimant_lock:
            if self.stop.is_set() or self._claimant not in (None, modem):
                return False
            if not self.contact.admit(receive_epoch=self._channel_boundary[0],
                                      authority=getattr(modem, 'authority', None),
                                      fence=getattr(modem, 'control_fence', None)):
                return False
            self._claimant = modem
            return True

    def retire_contact(self, modem, *, idle):
        with self._claimant_lock:
            if self._claimant is modem and idle:
                self.contact.close(peer_closed=getattr(modem, 'peer_closed', None))
                modem.peer_closed = None
                self._claimant = None

    def connected(self, caller, called, bw):
        pass

    def log(self, message):
        self.messages.append(message)
        bursts = getattr(self.link.station, 'bursts', None)
        if bursts is not None:
            if message.startswith(('rx ', 'turn granted ')):
                bursts.put('read', sample=self._rx_end, protocol='vara', said=message)
            else:
                bursts.put('sent', said=message)
        log.debug('%s', message)

    def warning(self, message):
        self.messages.append(f'warning: {message}')
        log.warning('%s', message)

    def answer_late(self, frame, peer, age, backlog):
        self.diagnostic('answer_late', authority=getattr(self._claimant, 'authority', None), frame=frame,
                        peer=peer, late_ms=round(age * 1e3), receive_delay_ms=round(backlog * 1e3))

    def peer_heard(self):
        self.diagnostic('peer_heard', authority=getattr(self._claimant, 'authority', None))

    def delivery_lag(self, end):
        """How many samples capture has run past ``end``: the queueing between
        the card and the handshake, including the converter's input latency."""
        now = end if self._rx_end is None else max(end, self._rx_end)
        audio = self.link.station.audio
        # A replay counts what it pumped rather than time, and a WASAPI anchor
        # only estimates capture time; neither may age a frame.
        limitation = getattr(audio, 'timestamp_limitation', 'replay')
        if limitation is None:
            now = max(now, audio.sample_now())
        return max(0, int(now) - end)

    @property
    def behind_s(self):
        """How long the oldest audio not yet read has waited."""
        try:
            _, at, _ = self.frames.queue[0]
        except IndexError:
            return 0.
        return max(0, self.input_clock - at) / RATE

    def _backlog(self, end):
        lag = self.delivery_lag(end)
        return lag, max(0, lag - LAG_NOTICE)

    def _note_lag(self, lag, hs=None):
        lagging = lag > LAG_NOTICE
        if lagging != self._lagging:
            self._lagging = lagging
            self.log(f"receive backlog {lag / RATE:.3f} s" if lagging
                     else f"receive backlog cleared, {lag / RATE:.3f} s")
        modem = getattr(getattr(hs, 'io', None), 'modem', None)
        if lagging and modem is not None and modem.link_engaged():
            self._late = max(self._late, lag)
        now = time.monotonic()
        if self._late and now - self._late_said >= LATE_REPORT_S:
            self.diagnostic('receive_late', authority=getattr(self._claimant, 'authority', None),
                            delay_ms=round(self._late / RATE * 1e3))
            self._late, self._late_said = 0, now

    def next_rx_burst(self, timeout, hs=None):
        self.burst_start = None
        self.burst_backlog = 0
        self._receive_frontier(hs)
        fed = 0
        deadline = time.monotonic()+timeout
        while not self.stop.is_set():
            self.before_step()
            if hs is not None:
                modem = getattr(getattr(hs, 'io', None), 'modem', None)
                if modem is None or modem.link_engaged():
                    ended = self._capture_ended()
                    if ended is not None:
                        raise CaptureFault(f'VARA station capture ended: {ended}')
            if self.fault.is_set():
                with self._fault_lock:
                    self.fault.clear()
                    at, self._fault_at = self._fault_at, None
                missed = self._resume_live(hs)
                if hs is not None and (at is None or at >= self._attached_at):
                    self.link.lost_audio += missed
                    modem = getattr(getattr(hs, 'io', None), 'modem', None)
                    if modem is None or modem.link_engaged():
                        # The ARQ repeats what was in the span; the peer still holds the link.
                        self.warning(f'VARA receive queue overflow: {missed} samples '
                                     f'({missed / RATE:.2f} s) unread; receive continues')
                    else:
                        # No contact is owed without a link: a capture fault costs this
                        # receive span and a CQ or beacon admitted on it, not the attachment.
                        self.warning('VARA idle capture fault (station capture discontinuity/overflow); '
                                     + ('the pending CQ or beacon is not sent; ' if modem.spoil_frame() else '')
                                     + 'listening again')
            if self._bursts:
                self.burst_start, burst = self._bursts.popleft()
                # The stream's backlog at handover, not the bracket's: the
                # hangover behind every bracket is in the limits as proven.
                self.burst_backlog = self._backlog(self._rx_end)[1]
                self._receive_frontier(hs)
                return burst
            left = deadline-time.monotonic()
            # Indexed consumers can resume admission on the next owner step;
            # legacy stream callbacks still drain the queued capture.
            if left <= 0 or (fed >= CHUNK and hasattr(hs, 'rx_gap')
                            and getattr(self, 'receive_context', None) is not None):
                return None
            try:
                generation, at, samples = self.frames.get(timeout=min(left, .05))
            except queue.Empty:
                return None
            if hs is None or generation != self._rx_generation:
                continue
            skip = max(0, self._skip_before-at,
                       (self._rx_end - at) if self._rx_end is not None else 0)
            samples = samples[skip:]
            if not len(samples):
                continue
            at += skip
            fed += len(samples)
            if self._rx_end is not None and at > self._rx_end:
                self._band.restart()
                self._segmenter = Segmenter()
                self._ui_channel = UIChannel(self._segmenter, getattr(self, "receive_context", None))
                self._bursts.clear()
                self._segment_start = None
                gap = getattr(hs, 'rx_gap', None)
                if gap is not None:
                    gap(at)
            if self._segment_start is None:
                self._segment_start = at
            self._rx_end = at + len(samples)
            self._receive_frontier(hs)
            context = getattr(self, "receive_context", None)
            if context is not None:
                self._segmenter.capture_start = self._segment_start
                context.feed(samples, at, sink=self.cq_sink)
            if hasattr(hs, 'rx_gap'):
                lag, backlog = self._backlog(at + len(samples))
                self._note_lag(lag, hs)
                hs.on_rx_stream(samples, sample_start=at, backlog=backlog)
            else:
                hs.on_rx_stream(samples)
            if generation != self._rx_generation:
                return None  # Stream recognition transmitted; retire its old bracket.
            for start, burst in self._ui_channel.push(samples, sink=self.cq_sink,
                    ui=True, activity=self._band.push):
                if len(self._bursts) >= 8:
                    self.discontinuity(self._rx_end)
                    return None
                self._bursts.append((self._segment_start + start, burst))
            self._receive_frontier(hs)
            activity = getattr(hs.io, 'channel_activity', None) if hasattr(hs, 'io') else None
            if activity is not None:
                activity(self.channel_active(getattr(hs.io, 'busy_width', None)))
            if getattr(hs, 'final_request_due_in', lambda: None)() is not None:
                return None
        return None


class StationVaraRuntime:
    def __init__(self, link):
        from hfmodem.station.chat import AttachmentGate
        self.attachments = AttachmentGate()
        inherit_boundaries(self, link.station)
        self.transport = inherit_boundaries(StationTransport(link), self)
        cfg = getattr(link.station, 'cfg', None)
        vara = getattr(cfg, 'protocols', {}).get('vara')
        self.owner = AudioHostRuntime(
            self.transport,
            answer_cipher_modes=getattr(vara, 'answer_cipher_modes', 'none'),
            regulatory=getattr(getattr(cfg, 'station', None), 'regulatory', ''))
        self.owner.bind_kiss(None, KissTxQueue())
        self._thread = None
        self.failure = None
        self._calls = queue.Queue(maxsize=1)
        self._paused = False

    @property
    def paused(self):
        return self._paused

    def retune(self, callback, valid, *, timeout=10):
        """Run bounded CAT work at an audio-owner boundary, never concurrently."""
        if self.transport.stop.is_set() or self._thread is None or not self._thread.is_alive():
            raise ConnectionAbortedError('VARA station owner is not running')
        call = dict(callback=callback, valid=valid, lock=threading.Lock(),
                    done=threading.Event(), cancelled=False, result=None, error=None)
        try:
            self._calls.put_nowait(call)
        except queue.Full as error:
            raise TimeoutError('VARA owner retune queue is full') from error
        if not wait_until(call['done'].wait, time.monotonic() + timeout):
            # The callback owns this lock through completion. A running CAT
            # operation cannot be reported as cancelled while it still moves.
            if call['lock'].acquire(blocking=False):
                try:
                    if not call['done'].is_set():
                        call['cancelled'] = True
                        raise TimeoutError('VARA owner retune timed out before execution')
                finally:
                    call['lock'].release()
            else:
                raise TimeoutError('VARA owner retune remains in progress')
        if call['error'] is not None:
            raise call['error']
        return call['result']

    def _service_calls(self):
        try:
            call = self._calls.get_nowait()
        except queue.Empty:
            return
        with call['lock']:
            if call['cancelled']:
                call['done'].set()
                return
            try:
                if self.transport.stop.is_set() or not call['valid']():
                    raise ConnectionAbortedError('VARA retune authority changed')
                self._paused = True
                call['result'] = call['callback']()
            except BaseException as error:
                call['error'] = error
            finally:
                self._paused = False
                call['done'].set()

    @property
    def clock(self):
        return self.owner.clock

    def bind_kiss(self, kiss, tx_queue):
        self.owner.bind_kiss(kiss, tx_queue)

    @property
    def active(self):
        modem = self.owner.modem
        return bool(modem is not None and not modem._stopping and
                    (modem._intent_active or modem.station.state in
                     (VaraState.CONNECTING, VaraState.CONNECTED, VaraState.DISCONNECTING)))

    def modem_factory(self, *, authority=None, fence=None):
        if self.transport.stop.is_set():
            raise ConnectionAbortedError('VARA station owner stopped')
        return self.owner.modem_factory(authority=authority, fence=fence)

    def start(self):
        if self._thread is not None:
            raise RuntimeError('VARA station owner already started')
        self._thread = threading.Thread(target=self._run, name='station-vara-owner', daemon=True)
        self._thread.start()

    @gil.joined()
    def _run(self):
        try:
            while not self.transport.stop.is_set():
                try:
                    self._service_calls()
                    self.owner.step(timeout=.05)
                except Exception as exc:
                    link_fault = isinstance(exc, CaptureFault)
                    if link_fault:
                        self.transport.warning(f'VARA link ended by a capture fault ({exc}); listening again')
                    else:
                        self.failure = str(exc)
                    modem = self.owner.modem
                    if modem is not None:
                        if not link_fault:
                            self.transport.diagnostic('runtime_failure',
                                authority=getattr(modem, 'authority', None), text=str(exc))
                        observer, was_connected = modem.observer, modem.connected
                        if observer is not None:
                            observer.modem_warning(f'VARA link ended by a capture fault ({exc})' if link_fault
                                                   else f'VARA station owner: {exc}')
                        if not modem._stopping:
                            try:
                                modem.abort()
                            except OSError:
                                modem.stop()  # Even a full command queue must retire.
                        modem.poll()
                        if observer is not None and not was_connected:
                            observer.modem_disconnected()
                    self.transport.hs = None
                finally:
                    modem = self.owner.modem
                    if modem is not None:
                        with modem._lock:
                            self.transport.retire_contact(modem, idle=not self.active)
        finally:
            self._retire()

    def _retire(self):
        while not self._calls.empty():
            call = self._calls.get_nowait()
            with call['lock']:
                call['error'] = ConnectionAbortedError('VARA station owner stopped')
                call['done'].set()
        modem = self.owner.modem
        if modem is not None:
            modem.stop()
            modem.poll()
        while not self.owner._new.empty():
            pending = self.owner._new.get_nowait()
            pending.stop()
            pending.poll()
        while not self.transport.frames.empty():
            self.transport.frames.get_nowait()
        self.transport._bursts.clear()
        self.transport._segmenter = None
        self.transport.contact.close()

    def stop(self):
        self.transport.stop.set()
        if self._thread is not None:
            if not join(self._thread, time.monotonic() + 30):
                raise RuntimeError('VARA station owner still emitting/retiring')
        else:
            self._retire()
