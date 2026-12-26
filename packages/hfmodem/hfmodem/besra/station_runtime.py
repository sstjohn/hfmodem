# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station-specific ARDOP owner: one passive BesraModem, bounded input queues.

Host threads wait for their command's actual effect. The station's decoder only
posts frames; this thread alone applies frames, commands and the ARDOP clock.
Transmission stays in the station arbiter through the injected sample sink.
This does not open an audio device or a radio-control connection.
"""
from concurrent.futures import Future
from contextlib import nullcontext
import queue
import threading
import time

import numpy as np

from hfmodem.core.recording import inherit_boundaries
from hfmodem.core.resample import FirDecimator
from hfhost import waits

from .arq.modem import BesraModem, TransmissionRetired
from .host.modem_core import ModemCore, TransmitRefused
from .host.protocol import ArdopState


class _Observer:
    def __init__(self, runtime):
        self.runtime = runtime

    def modem_accept_caller(self, caller, target):
        accept = getattr(self.runtime._observer, 'modem_accept_caller', None)
        return accept is None or accept(caller, target) is not False

    def __getattr__(self, name):
        def publish(*args):
            if name == 'modem_ptt' and self.runtime.ptt_from_station:
                return
            if name == 'modem_connected':
                contact = self.runtime.contact
                self.runtime.core.attended = bool(contact and getattr(contact.arbiter, 'contact_attended', False))
            self.runtime._snap()
            observer = self.runtime._observer
            if observer is not None:
                fn = getattr(observer, name, None)
                if fn:
                    fn(*args)
        return publish


class StationArdopModem(ModemCore):
    def __init__(self, transmit, *, clock=time.monotonic, bandwidth=500,
                 capture_position=lambda: 0, ptt_from_station=False, contact=None,
                 recording_boundaries=None, recording_positions=None):
        self.recording_boundaries = recording_boundaries
        self.recording_positions = recording_positions
        self.core = inherit_boundaries(BesraModem(bandwidth=bandwidth, threaded=False), self)
        self.core.audio_out = transmit
        self.receive_poll = None
        self.core.receive_poll = self._poll_receive
        self.burst_heard = lambda name: None
        self.core.burst_heard = lambda name: self.burst_heard(name)
        self.core.may_answer = self._may_answer
        self.core.may_identify = self._may_identify
        self.clock = clock
        self.ptt_from_station = ptt_from_station
        self.identified = lambda: None
        self.contact = contact
        self.authority = self.control_fence = None
        self._channel_boundary = contact.receive_boundary if contact is not None else (0, 0)
        self.capture_position = capture_position
        self._observer = None
        self._commands = queue.Queue(maxsize=64)
        self._aux_lock = threading.Lock()
        self._aux_pending = 0
        self._frames = queue.Queue(maxsize=128)
        self._audio = queue.Queue(maxsize=256)
        self._decimate = FirDecimator(48000, 12000)
        self._fault = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self.receive_boundary = (0, 0)
        self._snapshot = {'state': ArdopState.OFFLINE, 'connected': False,
                          'queued': 0, 'bandwidth': bandwidth,
                          'expected_session': None, 'rx_epoch': 0,
                          'identification_pending': False, 'pinging': False}
        self.core._demod._expect_session = self.expected_session
        self.core._demod._rx_epoch = self.rx_epoch

    @property
    def receiving(self):
        burst = self.core._burst
        return burst is not None and burst.busy

    @property
    def generation(self):
        return self.receive_boundary[0]

    @property
    def state(self):
        return self._snapshot['state']

    @property
    def connected(self):
        return self._snapshot['connected']

    @property
    def queued(self):
        return self._snapshot['queued']

    @property
    def bandwidth(self):
        return self._snapshot['bandwidth']

    @property
    def burst(self):
        return self.core.burst

    @property
    def emission_bandwidth(self):
        # Read on this owner's synchronous sample-sink callback, after the
        # producer has declared its actual emission and before it clears it.
        return self.core.emission_bandwidth

    @property
    def drive_scale(self):
        return self.core._drivelevel / 100

    @property
    def active(self):
        with self._aux_lock:
            auxiliary = self._aux_pending > 0
        return (auxiliary or self._snapshot['identification_pending']
                or self._snapshot['pinging']
                or self.state not in (ArdopState.DISC, ArdopState.OFFLINE))

    def _aux_done(self, name):
        if name in ('send_id', 'two_tone_test', 'fec_send'):
            with self._aux_lock:
                self._aux_pending -= 1

    def expected_session(self):
        return self._snapshot['expected_session']

    def rx_epoch(self):
        return self._snapshot['rx_epoch']

    def _snap(self):
        previous = self.state
        self._snapshot = {'state': self.core.state, 'connected': self.core.connected,
                          'queued': self.core.queued, 'bandwidth': self.core.bandwidth,
                          'expected_session': self.core.expected_session(),
                          'rx_epoch': self.core.rx_epoch(),
                          # An ID keeps the station only while ARDOP has it, never from another.
                          'identification_pending': self.core.identification_holds_channel and (
                              self.contact is None or self.contact.arbiter is None
                              or self.contact.token is not None),
                          'pinging': self.core.pinging}
        if previous != ArdopState.DISC and self.state == ArdopState.DISC:
            self._advance_generation()

    def _refresh(self):
        # Between events only: a call announces itself before its state changes,
        # and a release there would drop the contact it was just admitted to.
        self._snap()
        if self.contact is not None:
            self.contact.release_if(lambda: not self.active, ardop_pending=self.core.owes_identification)

    def _advance_generation(self, floor=None):
        self.receive_boundary = (self.generation+1,
                                 int(self.capture_position()) if floor is None else floor)

    @property
    def channel_epoch(self):
        return self._channel_boundary[0]

    def _sync_channel(self):
        boundary = self.contact.receive_boundary if self.contact is not None else (0, 0)
        if boundary != self._channel_boundary:
            self._advance_generation(max(boundary[1], self.receive_boundary[1]))
            self._channel_boundary = boundary
            if self.contact is not None and self.contact.token is None:
                self.core.forgive_identification()
        elif self.contact is None or self.contact.other is None:
            return
        if self.core._burst is not None:
            # A peer whose link has ended is not on a new channel, nor waiting through another
            # protocol's contact. A live link owes none.
            self.core._burst.silenced = True

    def start(self, observer, *, authority=None, fence=None):
        if self._thread is not None:
            raise RuntimeError('ARDOP station owner already started')
        self.authority, self.control_fence = authority, fence
        self._observer = observer
        self._t0 = self.clock()
        self._thread = threading.Thread(target=self._run, name='station-ardop-owner', daemon=True)
        self._thread.start()
        self._call('start', _Observer(self))

    def _call(self, name, *args):
        if self._stop.is_set():
            raise ConnectionAbortedError('ARDOP station owner stopped')
        if self._thread is None:
            # Initial configuration before the owner begins is not concurrent.
            result = getattr(self.core, name)(*args)
            self._refresh()
            return result
        future = Future()
        if name in ('send_id', 'two_tone_test', 'fec_send'):
            with self._aux_lock:
                self._aux_pending += 1
        try:
            self._commands.put_nowait((future, name, args))
        except queue.Full:
            self._aux_done(name)
            raise ConnectionAbortedError('ARDOP owner command queue full') from None
        try:
            return waits.result(future, time.monotonic() + 30)
        except TimeoutError:
            if future.done() or future.cancel():
                raise
            # A begun submission belongs to the station's bounded transmit
            # operation. Do not report a timeout and let it affect a later host.
            return future.result()

    def deliver_frames(self, frames, *, generation=None, channel_epoch=None):
        try:
            self._frames.put_nowait((self.generation if generation is None else generation,
                                    self.channel_epoch if channel_epoch is None else channel_epoch,
                                    tuple(frames)))
        except queue.Full:
            self._fault.set()

    def deliver_audio(self, samples, *, at, generation, channel_epoch):
        """The card index the audio dropped to make room began at, or None."""
        if self._observer is None:
            return      # the station captures before a host starts this owner
        try:
            self._audio.put_nowait((generation, channel_epoch, at, samples))
        except queue.Full:
            # The owner fell behind: what waits is lost as a fade is, and a
            # quiet edge keeps the audio either side from joining into one burst.
            with self._audio.mutex:
                unread = self._audio.queue[0][2] if self._audio.queue else at
                self._audio.queue.clear()
            self._audio.put_nowait((generation, channel_epoch, at,
                                    np.concatenate((np.zeros(4800, np.float32), samples))))
            return unread

    def _may_answer(self):
        return self.contact is None or self.contact.admit(
            receive_epoch=self.channel_epoch, authority=self.authority, fence=self.control_fence)

    def _may_identify(self):
        if self.contact is not None and self.core.owes_identification:
            identity = getattr(self.contact.arbiter, 'identity', None)
            if identity is not None and not identity.unnamed:
                self.core.forgive_identification()
                return False
        # The channel was given up for the pause, so another protocol may hold it,
        # or the station may have retuned since this modem last looked.
        return self.contact is None or self.contact.arbiter is None or self.contact.admit(
            receive_epoch=self.channel_epoch, authority=self.authority, fence=self.control_fence)

    def receive_fault(self):
        self._fault.set()

    def notify_ptt(self, on):
        observer = self._observer
        if observer is not None:
            observer.modem_ptt(on)

    def _time(self):
        now = self.clock() - self._t0
        self.core._clock = now
        if self.core._session is not None:
            self.core._session._now = now
        return now

    def _poll_receive(self, *, force=False):
        pending = self.receive_poll(force=force) if self.receive_poll is not None else False
        self._hear_burst()
        for _ in range(128):
            try:
                generation, channel_epoch, frames = self._frames.get_nowait()
            except queue.Empty:
                break
            if generation == self.generation and channel_epoch == self.channel_epoch:
                try:
                    self._time()
                    if (not self.active and self.contact is not None
                            and not self.contact.admit(receive_epoch=channel_epoch,
                                authority=self.authority, fence=self.control_fence)):
                        self._advance_generation()
                        continue
                    self.core.receive_frames(frames)
                    self._refresh()
                except Exception as exc:
                    self._failed('receive', exc)
        return pending

    def _hear_burst(self):
        chunks = []
        while True:
            try:
                generation, channel_epoch, _, samples = self._audio.get_nowait()
            except queue.Empty:
                break
            if generation == self.generation and channel_epoch == self.channel_epoch:
                chunks.append(samples)
        if not chunks:
            return
        try:
            self._time()
            self.core.receive_stream(32768 * self._decimate.push(np.concatenate(chunks)))
            self._refresh()
        except Exception as exc:
            self._failed('Burst receive', exc)

    def _failed(self, during, exc):
        self.core.abort(silent=True)
        self._refresh()
        if not self._observer or isinstance(exc, TransmissionRetired):
            return
        if isinstance(exc, TransmitRefused):
            self._observer.modem_refused(f'not sent: {exc}')
        else:
            self._observer.modem_fault(f'ARDOP {during} failed: {exc}')

    def _run(self):
        try:
            while not self._stop.wait(.01):
                self._sync_channel()
                if self._fault.is_set():
                    self._fault.clear()
                    self.core.abort(silent=True)
                    self._advance_generation()
                    self._refresh()
                    if self._observer:
                        self._observer.modem_fault('ARDOP station receive queue/clock failed')
                for _ in range(64):
                    try:
                        future, name, args = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    if future.set_running_or_notify_cancel():
                        try:
                            self._time()
                            if name in ('connect', 'burst_connect', 'ping') and self.contact is not None and not self.contact.admit(
                                    authority=self.authority, fence=self.control_fence):
                                if self.contact.arbiter is None:
                                    raise OSError('station cannot transmit without an arbiter')
                                raise ValueError('STATION CHANNEL OWNER BUSY')
                            if name in ('connect', 'burst_connect', 'ping', 'abort'):
                                self._advance_generation()
                            result = getattr(self.core, name)(*args)
                            if name in ('set_codec', 'set_mycall'):
                                self._advance_generation()
                            self._refresh()
                            future.set_result(result)
                        except Exception as exc:
                            # A rejected setting must leave a healthy contact alone.
                            # Failed physical submission instead retires the contact.
                            if (isinstance(exc, OSError)
                                    and name not in ('send_id', 'two_tone_test', 'fec_send')):
                                self.core.abort(silent=True)
                            self._refresh()
                            future.set_exception(exc)
                        finally:
                            self._aux_done(name)
                    else:
                        self._aux_done(name)
                try:
                    self.core.tick(self._time())
                    self._refresh()
                except Exception as exc:
                    self._failed('timing/transmit', exc)
        finally:
            self.core.abort(silent=True)
            self.core.stop()
            self._refresh()
            if self.contact is not None:
                self.contact.close()
            while not self._commands.empty():
                future, name, _ = self._commands.get_nowait()
                if not future.cancelled():
                    future.set_exception(ConnectionAbortedError('ARDOP owner stopped'))
                self._aux_done(name)

    @property
    def stopped(self):
        return self._stop.is_set()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            if not waits.join(self._thread, time.monotonic() + 30):
                raise RuntimeError('ARDOP station owner still emitting/retiring')
        else:
            self.core.stop()
        self._observer = None

    def set_burst(self, on): return self._call('set_burst', on)
    def set_mycall(self, value): return self._call('set_mycall', value)
    def restore_mycall(self, value): return self._call('restore_mycall', value)
    def set_myaux(self, calls): return self._call('set_myaux', tuple(calls))
    def set_gridsquare(self, value): return self._call('set_gridsquare', value)
    def set_listen(self, value): return self._call('set_listen', value)
    def hold_transmit(self, on): self.core.hold_transmit(on)

    def set_protocolmode(self, value):
        with self.transmit_hold() if value == 'RXO' else nullcontext():
            return self._call('set_protocolmode', value)

    def set_bandwidth(self, hz, forced): return self._call('set_bandwidth', hz, forced)
    def set_call_bandwidth(self, hz, forced): return self._call('set_call_bandwidth', hz, forced)
    def set_fskonly(self, on): return self._call('set_fskonly', on)
    def set_monitor(self, on): return self._call('set_monitor', on)
    def set_pingack(self, on): return self._call('set_pingack', on)

    def set_codec(self, value):
        with nullcontext() if value else self.transmit_hold():
            return self._call('set_codec', value)

    def set_drivelevel(self, value): return self._call('set_drivelevel', value)
    def set_autobreak(self, value): return self._call('set_autobreak', value)
    def set_arqtimeout(self, value): return self._call('set_arqtimeout', value)
    def set_leader(self, value): return self._call('set_leader', value)
    def set_trailer(self, value): return self._call('set_trailer', value)
    def set_cwid(self, value): return self._call('set_cwid', value)
    def set_radioctrl(self, value): return self._call('set_radioctrl', value)
    def connect(self, target, repeats=5): return self._call('connect', target, repeats)
    def burst_connect(self, target, repeats=5):
        return self._call('burst_connect', target, repeats)
    def transmit(self, data): return self._call('transmit', bytes(data))
    def reply(self, data): return self._call('reply', bytes(data))
    def disconnect(self, *, discard=False): return self._call('disconnect', discard)
    def abort(self, silent=False): return self._call('abort', silent)
    def purge_buffer(self): return self._call('purge_buffer')
    def restore_buffer(self): return self._call('restore_buffer')
    def forget_purged(self): return self._call('forget_purged')
    settles = True
    def when_settled(self, tell): return self._call('when_settled', tell)
    def break_link(self): return self._call('break_link')
    def fec_send(self, on, mode, repeats, identify):
        return self._call('fec_send', on, mode, repeats, identify)
    def ping(self, target, repeats): return self._call('ping', target, repeats)
    def send_id(self): return self._call('send_id')
    def two_tone_test(self): return self._call('two_tone_test')
