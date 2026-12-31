# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One stream owner for the station's Data2G lane and host attachment."""
from collections import deque
from functools import cache
import queue
import threading

import numpy as np
from scipy.signal import firwin, fftconvolve

from hfmodem.core import mark
from hfmodem.core.levels import Overload
from hfmodem.core.resample import FirDecimator
from . import words
from .messages import NO_FRONT, announcement, pack
from .modes import MODES, WIDTHS
from .receive import OFDM_LOOKAHEAD, SYNC_SAMPLES, acquire, acquire_ofdm, demodulate, identify
from .session import Session
from .wave import FRONT_SAMPLES


@cache
def _passband(width):
    low, high = {500: (1230, 1820), 1200: (880, 2170), 2300: (280, 2770)}[width]
    return firwin(321, (low, high), pass_zero=False, fs=8000)


@cache
def _analytic(band):
    taps = firwin(321, band/2+45, fs=8000)
    return taps*np.exp(2j*np.pi*1525*np.arange(-160, 161)/8000)


def _limit(wave, mode):
    band = max(500, mode.band)
    rate = mode.k/mode.n
    if mode.band == 200 and rate <= .2:
        ratio = 1.
    elif mode.q == 2:
        ratio = max(1.55 if band == 2400 else 1.25, .96+rate)
    elif mode.q == 4:
        ratio = 1.35+.85*rate
    else:
        ratio = 2.2 if mode.q == 6 else 2.45
    ceiling = ratio*np.sqrt(band/50)
    wave[:2560] *= ratio
    # Receivers use the preamble as the amplitude reference for dense constellations.
    if mode.q <= 4:
        wave[2720:4064] *= ratio/1.16

    def filtered(x):
        if mode.band == 200:
            at = 4064+12*192
            y = fftconvolve(x[:at], _analytic(500))
            z = fftconvolve(x[at:], _analytic(200))
            z[:320] += y[at:]
            return np.r_[y[160:at], z[:-160]]
        return fftconvolve(x, _analytic(band), mode='same')

    signal = filtered(2*wave)
    for scale in (1., 1.5, 2., 2.4):
        excess = signal*(1-ceiling/np.maximum(abs(signal), ceiling))
        signal -= scale*filtered(excess)
    return signal.real


def modulate(burst, *, marked=False):
    wave = burst.render()
    if burst.mode.frames:
        missing = 0 if burst.front else FRONT_SAMPLES
        wave = _limit(np.pad(wave, (missing, 0)), burst.mode)[missing:]
    else:
        wave = fftconvolve(wave, _passband(burst.mode.width), mode='same')
    if marked and (burst.call or burst.acceptance):
        wave = mark.put(wave, 8000)
    # The nearest float32 to .85 is slightly above the station ceiling.
    peak = np.nextafter(np.float32(.85), np.float32(0))
    return (peak*wave/abs(wave).max()).astype('f')


class Occupancy:
    """Whether a strong signal is in the middle of the channel, where every burst is,
    against the quiet between the bursts of this contact."""
    BLOCK = 800
    RISE_DB = 12.

    def __init__(self):
        self.quiet = deque(maxlen=600)
        self.reset()

    def reset(self):
        self.recent = deque(maxlen=3)
        self._rest = np.empty(0)

    def push(self, audio, arriving):
        x = np.concatenate((self._rest, audio))
        n = len(x)//self.BLOCK
        self._rest = x[n*self.BLOCK:]
        for block in x[:n*self.BLOCK].reshape(n, self.BLOCK):
            power = abs(np.fft.rfft(block*np.hanning(self.BLOCK))[128:178])**2
            self.recent.append(10*np.log10(power.sum()+1e-12))
            if not arriving:
                self.quiet.append(self.recent[-1])

    @property
    def occupied(self):
        return (len(self.quiet) >= 20 and len(self.recent) == 3
                and max(self.recent) > np.percentile(self.quiet, 10)+self.RISE_DB)


class Receiver:
    abilities = NO_FRONT
    step = 800
    overlap = SYNC_SAMPLES+80

    def __init__(self):
        self.audio = np.empty(16384)
        self.length = 0
        self._locked = self._candidate = None
        self._cursor = self._pilot = 0

    @property
    def start(self):
        return self._locked or self._candidate

    def feed(self, samples, *, connected=False):
        if not connected and self._locked and not self._locked.header.front:
            self._locked = None
        end = self.length+len(samples)
        if end > len(self.audio):
            self.audio = np.resize(self.audio, max(2*len(self.audio), end))
        self.audio[self.length:end] = samples
        self.length = end
        while True:
            x = self.audio[:self.length]
            if self._candidate and self.length >= self._candidate.head_end+120:
                # Alignment can move the candidate. Resume from the original
                # search peak so even a rejected header makes forward progress.
                peak = self._candidate.at
                if identify(x, self._candidate):
                    self._locked = self._candidate
                    self._cursor = peak+self.step
                    self._pilot = self._locked.head_end
                else:
                    self._cursor = peak+16
                self._candidate = None
            if self._locked and self.length >= self._locked.end:
                try:
                    yield demodulate(x, self._locked)
                finally:
                    self._discard(self._locked.end)
                continue
            if self._candidate:
                return
            window = x[self._cursor:self._cursor+12800]
            advance = len(window)-self.overlap
            ready = advance >= (2*self.step if self._locked else self.step)
            hit = acquire(window) if ready else None
            # Allow the longest competing sequence and timing refinement to finish.
            if hit and hit.at < advance and (not self._locked or hit.strength > self._locked.strength):
                hit.at += self._cursor
                self._candidate = hit
                continue
            # The shortest OFDM answer ends before a full front search window.
            span = self._cursor+len(window)-self._pilot-OFDM_LOOKAHEAD
            if connected and span >= self.step:
                pilot = acquire_ofdm(x[self._pilot:], span)
                if pilot:
                    pilot.at += self._pilot
                    self._locked = pilot
                    self._cursor = pilot.at+self.step
                    self._pilot = pilot.head_end
                    continue
                self._pilot += span
            if not ready:
                return
            if self._locked:
                self._cursor += advance
            else:
                self._discard(self._cursor+advance)

    def _discard(self, count):
        self.audio[:self.length-count] = self.audio[count:self.length]
        self.length -= count
        self._locked = self._candidate = None
        self._pilot = max(0, self._pilot-count)
        self._cursor = 0


class StationModem:
    widths = tuple(map(str, WIDTHS))
    default_compression = 'OFF'
    supports_frame_force = True

    def __init__(self, air, *, authority=None, fence=None, marked=False):
        self.marked = marked
        self.air = air
        self.binding = dict(authority=authority, fence=fence)
        self.session = Session(air.longest, self._notify, self._claim)
        self.session.abilities = Receiver.abilities
        self.left_out = sorted({m.band for m in MODES.values() if not m.frames and m.samples(1) > 8000*air.longest})
        self.observer = None
        self._end_report = None
        self._lock = threading.RLock()
        self._chunks = queue.Queue(maxsize=512)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, name='Data2G', daemon=True)
        self._epoch = air.contact.receive_boundary[0]
        self._until = self._floor = 0
        self._sending = False
        self._overload = Overload()
        self._occupancy = Occupancy()
        self._reset()

    def _reset(self):
        self._decimate = FirDecimator(48000)
        self._rx = Receiver()
        self._occupancy.reset()
        self._next = None

    @property
    def now(self):
        return self.air.position/48000

    @property
    def arriving(self):
        return self._rx.start is not None

    @property
    def others_on(self):
        return self.now < self._until

    @property
    def stopped(self):
        return self._stop.is_set()

    @property
    def active(self):
        return self.session.active or self._sending

    @property
    def connected(self):
        return self.session.link is not None

    @property
    def attended(self):
        with self._lock:
            return self.session.attended

    @attended.setter
    def attended(self, value):
        with self._lock:
            self.session.attended = value

    @property
    def unacknowledged(self):
        return self.session.waiting

    @property
    def room(self):
        return max(0, 65536-self.unacknowledged)

    def _notify(self, name, *args):
        if name == 'connected':
            arbiter = getattr(self.air.contact, 'arbiter', None)
            self.attended = getattr(arbiter, 'contact_attended', False)
        # The host may release the lane as soon as DISCONNECTED is delivered.
        if name == 'over' and (args[0] or self._sending):
            self._end_report = args
            return
        if name == 'disconnected' and self._end_report is not None:
            return
        self._publish(name, *args)

    def _publish(self, name, *args):
        fn = getattr(self.observer, 'modem_'+name, None)
        if fn:
            fn(*args)

    def _claim(self):
        return self.air.contact.admit(receive_epoch=self._epoch, **self.binding)

    def _release(self):
        self.air.contact.release_if(lambda: not self.active, peer_closed=self.session.peer_closed)
        if not self.active and self._end_report is not None:
            end, self._end_report = self._end_report, None
            self._publish('over', *end)
            self._publish('disconnected')

    def start(self, observer):
        self.observer = observer
        self._worker.start()

    def stop(self):
        self._stop.set()
        if self._worker.ident is not None and threading.current_thread() != self._worker:
            self._worker.join(timeout=self.air.longest+2)
        self.abort()

    def set_mycall(self, calls):
        for call in calls:
            pack(call)
        self.session.calls = [call.upper() for call in calls]

    def set_listen(self, on):
        self.session.listen = on

    def set_bandwidth(self, bandwidth):
        self.session.limit = WIDTHS.index(int(bandwidth))

    def set_chat(self, on):
        self.session.chat = on

    def set_session_mode(self, mode):
        self.set_chat(mode == 'P2P')

    def set_compression(self, mode):
        self.session.compress = mode != 'OFF'

    def request_heartbeat(self, reply):
        if not self.stopped:
            reply()

    def connect(self, source, target, vias=None):
        if vias:
            raise ValueError('Data2G has no digipeaters')
        with self._lock:
            self._epoch = self.air.contact.receive_boundary[0]
            self._occupancy = Occupancy()
            self.session.connect(source, target, self.now)

    def send_cq(self, call, bandwidth=0, *, force=False):
        limit = WIDTHS.index(int(bandwidth)) if bandwidth else self.session.limit
        burst = announcement(MODES[9 if limit else 31], call, limit=limit)
        with self._lock:
            if self.active or not self._claim():
                raise ValueError('Station busy')
            self.session.pending = (burst,)

    def defer_cq_rejection(self, reject):
        return False

    def send_beacon(self, text, *, force=False):
        raise ValueError('Data2G supports CQ only')

    def transmit(self, data):
        with self._lock:
            if len(data) > self.room:
                raise OSError('Data2G buffer full')
            if self.connected:
                self.session.write(data, self.now)

    reply = transmit

    def withdraw_tx_buffer(self):
        with self._lock:
            link = self.session.link
            if link:
                link.withdraw()
                self._notify('buffer', link.waiting)

    def clean_tx_buffer(self):
        with self._lock:
            link = self.session.link
            if link and link.pending:
                self._notify('clean_tx_buffer', 'FAILED')
                return
            if link:
                link.queue.clear()
                link.waiting = 0
                self._notify('buffer', 0)
            self._notify('clean_tx_buffer', 'OK')

    def disconnect(self):
        with self._lock:
            self.session.disconnect(self.now)
            self._release()

    def abort(self):
        with self._lock:
            if self._end_report is not None:
                self._end_report = (False, self._end_report[1])
            self.session.abort()
            self._release()

    def feed(self, chunk):
        if not self.stopped and not self._sending:
            try:
                self._chunks.put_nowait(chunk)
            except queue.Full:
                self._notify('warning', 'Data2G receive queue overflow')

    def _hear(self, chunk):
        epoch, floor = self.air.contact.receive_boundary
        if chunk.faults or self._next != chunk.at or epoch != self._epoch:
            self._reset()
            self._until = 0
        self._epoch = epoch
        self._next = chunk.at+len(chunk.samples)
        start = max(0, floor-chunk.at, self._floor-chunk.at)
        if start >= len(chunk.samples):
            return
        if (self.session.call or self.session.link) and self._overload.push(chunk.samples[start:]):
            self._notify('told', 'warn', self._overload.ADVICE)
        audio = self._decimate.push(chunk.samples[start:])
        if self.session.active:
            self._occupancy.push(audio, self.arriving)
        for rx in self._rx.feed(audio, connected=self.connected):
            if epoch != self.air.contact.receive_boundary[0]:
                return
            if not self.session.hear(rx, self.now):
                self._until = self.now+10
            else:
                self._notify('snr', rx.snr)

    def _send(self, bursts):
        wave = np.concatenate([modulate(b, marked=self.marked) for b in bursts])
        if self.stopped:
            return
        if len(wave) > self.air.longest*8000:
            raise ValueError('Data2G burst exceeds station key limit')
        width = str(max(b.mode.width for b in bursts))
        self._overload.turn()
        for burst in bursts:
            line = words.sent(burst)
            link = self.session.link
            if link and line.startswith(('answer,', 'data,')) and (link.reply or line.startswith('answer,')):
                line += link.receipt('tx')
            self._notify('told', 'tx', line)
        responding = not bursts[0].call and self.session.action != 'call'
        try:
            from hfmodem.station.bursts import carrying
            data = b''.join(block.source for burst in bursts for block in burst.blocks)
            end = self.air.send(wave, width, responding=responding, about=carrying(data),
                                id_call=next((b.id_call for b in bursts if b.id_call), ''),
                                on_ptt=lambda on: self._notify('ptt', on), **self.binding)
        except Exception as error:
            raise RuntimeError(str(error) or 'Data2G transmission interrupted') from error
        if end is None:
            raise ValueError(self.air.refusal)
        self._floor = end
        self._reset()
        with self._lock:
            if self.session.last_tx and self.session.active:
                self.session.due += max(0, end/48000-self.session.last_tx)
                self.session.last_tx = end/48000

    def _run(self):
        while not self.stopped:
            try:
                try:
                    chunk = self._chunks.get(timeout=.025)
                except queue.Empty:
                    chunk = None
                with self._lock:
                    if chunk is not None:
                        self._hear(chunk)
                    bursts = self.session.tick(self.now, arriving=self.arriving,
                                               occupied=self.session.active and self._occupancy.occupied)
                    self._sending = bool(bursts)
                if bursts:
                    self._send(bursts)
            except FileNotFoundError as error:
                self._notify('warning', str(error))
            except (ValueError, OSError, RuntimeError) as error:
                self._notify('warning', str(error))
                self.abort()
            finally:
                with self._lock:
                    self._sending = False
                    self._release()
