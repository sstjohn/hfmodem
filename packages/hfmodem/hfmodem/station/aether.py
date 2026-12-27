# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Aether HF on the station's radio: one thread owns the receiver and the session.

Applications and the station's listener attach an `AetherModem`, which takes
VARA's host commands. Every transmission goes through the station's arbiter.
"""
import logging
import threading
import time
from collections import deque

import numpy as np

from hfmodem.kite import draft, link as frames, transmit, words
from hfmodem.kite.receiver import Receiver
from hfmodem.kite.session import Session
from hfmodem.core import busy
from hfmodem.core.hostio import report_over
from hfmodem.core.levels import Overload
from hfmodem.core.occupied import OCCUPIED_HZ
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.kestrel.host.modem_core import ModemCore
from hfhost.waits import join

from .contact import ContactOwner

log = logging.getLogger(__name__)
#: The most a program may have waiting to be sent.
_QUEUE = 65536
#: Capture muted past the end of our own transmission.
_ECHO_S = .05
#: A hole in the capture longer than this starts the receiver afresh.
_HOLE_S = 1.
#: From asking for the transmitter to the first sample, beyond the rig's settling time.
_LEAD_S = .2
#: What the card may hold that no chunk has brought yet.
_CHUNK_S = .1
#: How much of our own transmission is still read, for a frame that ended just before it.
_STALE_S = .5
#: How long a beacon waits for a clear channel, and where it goes.
_BEACON_WAIT_S = 60.
_BEACON_BAND = OCCUPIED_HZ['aether', '500']
#: What the closing identifier takes beyond its own length.
_IDENTIFIER_S = 2.


def _log(line):
    log.warning('Aether HF: %s', line)


class Runtime:
    """The lane's thread, and the one session and attachment it serves."""

    def __init__(self, lane):
        from .arbiter import longest_burst_s
        self.lane, self.station = lane, lane.station
        self.contact = ContactOwner(self.station.arbiter, 'aether')
        ptt, identity = self.station.cfg.rig.ptt, getattr(self.station.arbiter, 'identity', None)
        self.session = Session(
            lead_s=max(.35, ptt.settle_s + _LEAD_S),
            longest_s=longest_burst_s(self.station.cfg.rig.max_key_s, ptt.settle_s),
            identifier_s=min(7.5, len(identity.burst()) / CARD_RATE_HZ + _IDENTIFIER_S)
            if identity is not None and identity.mode != 'none' else 0.)
        self.modem = None
        self.keying = False
        self._lock = threading.RLock()
        self._audio, self._muted = deque(), deque(maxlen=4)
        self._receiver, self._origin, self._next, self._airs = None, 0, None, ()
        self._overload = Overload()
        #: The parts in our last transmission, and what it asks an answer to.
        self._parts, self._asked = 0, None
        self._skipped = False               # whether audio was left out before the next chunk
        self._release_at = None
        self._beacon, self._forced, self._look_at, self._beacon_until = None, False, 0., 0.
        #: What the channel sounded like lately.
        self._lately = deque()
        self._wake, self._stop, self._thread = threading.Event(), threading.Event(), None

    @property
    def active(self):
        return self.keying or self.session.active

    def modem_factory(self, *, authority=None, fence=None):
        with self._lock:
            if self.modem is not None:
                raise ConnectionAbortedError('another program is attached to Aether HF')
            self.modem = AetherModem(self, authority, fence)
            return self.modem

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='station-aether-owner', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        rig = self.station.cfg.rig
        if self._thread is not None and not join(self._thread, time.monotonic() + rig.max_key_s + 5):
            raise RuntimeError('Aether HF is still transmitting')

    def feed(self, chunk):
        """Capture from the station, on its own thread."""
        if any(fault.cause == 'flush' for fault in chunk.faults):
            self._audio.clear()         # The receiver starts afresh here.
        self._audio.append(chunk)
        self._wake.set()

    # -- the owner's thread

    def _run(self):
        while not self._stop.is_set():
            try:
                self.step()
            except Exception as error:
                log.exception('Aether HF: the session ended on an error')
                with self._lock:
                    self.session.abort()
                    modem = self.modem
                if modem is not None:
                    modem.fault(str(error) or type(error).__name__)
            self._wake.wait(.02)
            self._wake.clear()
        self.contact.close()

    @property
    def now(self):
        return int(self.station.audio.sample_now()) / CARD_RATE_HZ

    def step(self):
        while self._audio:
            self._hear(self._audio.popleft())
        with self._lock:
            now = self.now
            turn = self.session.due(now, None if self._next is None else self._next / CARD_RATE_HZ + _CHUNK_S)
            beacon = None if self.session.active else self._beacon
            if beacon is not None and not self._may_beacon(now):
                beacon = None
            elif beacon is not None:
                self._beacon = None
        if turn is not None:
            self._key(turn)
        elif beacon is not None and self.contact.admit(**self._authority()):
            self._emit((beacon,), None)
            self._release_at = self.now
        self._tell()
        if self._release_at is not None and self.now >= self._release_at and not self.session.active:
            self._release()

    def _may_beacon(self, now):
        """Whether the channel is clear for the beacon, or the operator forced it."""
        if self._forced:
            return True
        if now < self._look_at:
            return False
        self._look_at = now + 1.
        lately = np.concatenate(self._lately) if self._lately else np.zeros(0)
        if not busy.is_busy(lately, CARD_RATE_HZ, band=_BEACON_BAND)[0]:
            return True
        if now > self._beacon_until:
            self._beacon = None
            self._warn('the beacon was not sent: the channel stayed busy')
        return False

    def _hear(self, chunk):
        if any(start + _STALE_S * CARD_RATE_HZ <= chunk.at and chunk.at + len(chunk.samples) <= end
               for start, end in self._muted):
            # Our own transmission: reading it would put the receiver behind for the answer.
            self._skipped, self._next = True, chunk.at + len(chunk.samples)
            self._lately.clear()
            return
        flushed = any(fault.cause == 'flush' for fault in chunk.faults)
        hole = chunk.at - self._next if self._next is not None else 0
        airs = tuple(width for width in draft.AIRS if width <= self.session.width)
        if airs != self._airs or flushed or not 0 <= hole <= _HOLE_S * CARD_RATE_HZ:
            self._receiver, self._airs = Receiver(CARD_RATE_HZ, airs=airs), airs
            self._origin, hole = chunk.at, 0
        elif self._skipped:
            self._receiver = self._receiver.resumed(round((chunk.at - self._origin) * draft.RATE / CARD_RATE_HZ))
            self._origin, hole = chunk.at, 0
        self._skipped = False
        self._next = chunk.at + len(chunk.samples)
        samples = np.array(chunk.samples, dtype=float)
        if hole or chunk.faults:
            self._lately.clear()
        self._lately.append(samples)
        while sum(map(len, self._lately)) - len(self._lately[0]) >= busy.POUNCE_WINDOW_S * CARD_RATE_HZ:
            self._lately.popleft()
        for start, end in self._muted:
            samples[max(0, start - chunk.at):max(0, end - chunk.at)] = 0
        if self.session.active and self._overload.push(samples):
            self._say('warn', self._overload.ADVICE)
        for frame in self._receiver.feed(np.concatenate((np.zeros(hole), samples))):
            with self._lock:
                self.session.heard(frame, self._origin / CARD_RATE_HZ + frame.start / draft.RATE)

    def _authority(self):
        modem = self.modem
        return {} if modem is None or modem.authority is None else dict(authority=modem.authority, fence=modem.fence)

    def _key(self, turn):
        if not self.contact.admit(**self._authority()):
            with self._lock:
                if self.session.state == Session.ANSWERED:
                    self.session.disconnect()
                self.session.missed(self.now)
            return
        self._release_at = None
        self._describe(turn.frames)
        end = self._emit(turn.frames, turn.at)
        with self._lock:
            if end is None:
                self.session.missed(self.now)
            else:
                self.session.sent(end - transmit.seconds(turn.frames), end)

    def _say(self, way, text):
        tell = getattr(self.modem and self.modem.observer, 'modem_told', None)
        if tell is not None:
            tell(way, text)

    def _describe(self, turn=None):
        """Say how the peer's turn went, then what we send."""
        self._overload.turn()
        with self._lock:
            session = self.session
            (read, session.read), (size, session.size) = (session.read, []), (session.size, 0)
            leads = session.leads
        if read:
            self._say('rx', words.heard(read, size, self._parts))
        elif self._asked and (leads or turn is None):
            self._say('rx', f'no answer to our {self._asked}')
        self._parts, self._asked = 0, None
        if turn is not None:
            line = words.sent(turn)
            self._parts = words.parts(turn)
            if leads and not line.endswith('nothing to send'):
                self._asked = line.partition(',')[0].partition(' ')[0]
            self._say('tx', line)

    def _emit(self, turn, at):
        """When the transmission ended, or None if the station did not send it."""
        audio = transmit.audio(turn, CARD_RATE_HZ)
        begin = int(self.station.audio.sample_now())
        self.keying = True
        try:
            end = self.lane.emit(audio, str(self.session.peer.width if self.session.peer else 500),
                                 at=None if at is None else round(at * CARD_RATE_HZ),
                                 responding=not self.session.leads and self.session.active,
                                 on_ptt=self._ptt, **self._authority())
        finally:
            self.keying = False
            self._muted.append((begin, int(self.station.audio.sample_now()) + round(_ECHO_S * CARD_RATE_HZ)))
        if end is None:
            self._warn(f'not sent: {self.lane.refusals[-1]}')
            return None
        return end / CARD_RATE_HZ

    def _release(self):
        self._release_at = None
        self.contact.release_if(lambda: not self.session.active, peer_closed=self.session.peer_closed)

    def _ptt(self, on):
        if self.modem is not None and self.modem.observer is not None:
            self.modem.observer.modem_ptt(on)

    def _warn(self, line):
        modem = self.modem
        (_log if modem is None else modem.notice)(line)

    def _tell(self):
        """Pass the session's news to whoever is attached."""
        while self.session.events:
            kind, *what = self.session.events.popleft()
            observer = self.modem.observer if self.modem is not None else None
            if kind in ('disconnected', 'failed', 'withdrawn'):
                why, self._release_at = what
                if self._release_at is None:            # the same station called again
                    self._release_at = self.now
                log.info('Aether HF: %s', why)
                self._describe()
                if kind == 'disconnected':
                    self._say('link', words.ended(why, *self.session.ended))
            elif kind == 'warning':
                self._warn(what[0])
            elif kind == 'late':
                self._warn(f'an answer was {what[0]:.2f} s too late to send')
            if observer is None:
                continue
            match kind:
                case 'calling':
                    observer.modem_pending()
                case 'withdrawn':
                    observer.modem_pending(cancel=True)
                case 'connected':
                    peer, leads = what
                    calls = (peer.mine, peer.call) if leads else (peer.call, peer.mine)
                    observer.modem_connected(*calls, str(peer.width))
                case 'data':
                    observer.modem_data_received(what[0])
                case 'snr':
                    observer.modem_snr(what[0])
                case 'queued':
                    observer.modem_buffer(what[0])
                case 'idle':
                    getattr(observer, 'modem_peer_idle', lambda: None)()
                case 'disconnected' | 'failed':
                    if kind == 'disconnected':
                        report_over(observer, why.startswith('disconnected'), self.session.lost)
                    observer.modem_disconnected()
                case 'heard' if what[0].kind == 'BEACON':
                    said, snr_db = what
                    observer.modem_cqframe(said.fields['call'], str(said.fields.get('bandwidth') or 500), snr_db)


class AetherModem(ModemCore):
    """What a program with VARA's host dialect may ask of the lane."""

    supports_frame_force = True

    def __init__(self, runtime, authority=None, fence=None):
        self.runtime, self.authority, self.fence = runtime, authority, fence
        self.observer = None
        #: Where the lane's warnings go, and why it failed.
        self.notice, self.fault = _log, lambda why: None

    def start(self, observer):
        self.observer = observer

    def stop(self):
        with self.runtime._lock:
            if self.runtime.modem is self:
                self.runtime.session.listening = False
                self.runtime.session.abort()
                self.runtime.modem = None

    def _session(self):
        if self.runtime.modem is not self:
            raise ConnectionAbortedError('this program is no longer attached')
        return self.runtime.session

    @property
    def connected(self):
        return self._session().connected

    def set_mycall(self, calls):
        with self.runtime._lock:
            for call in calls:
                frames.packed(call.upper())
            self._session().calls = tuple(call.upper() for call in calls)

    def set_bandwidth(self, bw):
        with self.runtime._lock:
            self._session().width = 500 if bw == '500' else 2300

    def set_compression(self, mode):
        with self.runtime._lock:
            self._session().compress = mode != 'OFF'

    def set_listen(self, on):
        with self.runtime._lock:
            self._session().listening = on

    def set_chat(self, on):
        """Aether HF has one timing for every use."""

    def connect(self, src, dst, vias=None):
        if vias:
            raise ValueError('Aether HF has no digipeaters')
        with self.runtime._lock:
            if self._session().active:
                raise ValueError('a session is already under way')
            if not self.runtime.contact.admit(**self.runtime._authority()):
                raise ValueError('the station has another contact, or owes its identification')
            self.runtime._release_at = None
            self._session().call(src.upper(), dst.upper())

    @property
    def unacknowledged(self):
        """The bytes written that the peer has yet to acknowledge."""
        with self.runtime._lock:
            session = self._session()
            return session.outbox.queued if session.connected else session.lost

    @property
    def room(self):
        """How many more bytes `transmit` takes now."""
        with self.runtime._lock:
            session = self._session()
            return _QUEUE - (session.outbox.queued if session.connected else 0)

    def transmit(self, blob):
        """Bytes for the link that is up; with none, they go nowhere."""
        with self.runtime._lock:
            if len(blob) > self.room:
                raise ConnectionAbortedError('the Aether HF queue is full')
            self._session().write(blob)

    def clean_tx_buffer(self):
        with self.runtime._lock:
            session = self._session()
            empty = not session.connected or not session.outbox.waiting
            session.purge()
        self.observer.modem_clean_tx_buffer('BUFFEREMPTY' if empty else 'OK')

    def send_beacon(self, text, force=False):
        """The draft's beacon has our callsign and whether we answer, and no text."""
        with self.runtime._lock:
            session = self._session()
            if session.active or not session.calls:
                raise ValueError('a beacon needs MYCALL and no contact')
            self.runtime._beacon = transmit.Frame(draft.TONE_KINDS[1], frames.beacon(
                session.calls[0], session.width, session.listening))
            self.runtime._forced, self.runtime._look_at = force, 0.
            self.runtime._beacon_until = self.runtime.now + _BEACON_WAIT_S

    def send_cq(self, call, bw, force=False):
        self.send_beacon('', force)

    def cancel_frame(self):
        self.runtime._beacon = None
        return not self.runtime.keying

    def disconnect(self):
        with self.runtime._lock:
            self._session().disconnect()

    def abort(self):
        with self.runtime._lock:
            self._session().abort()
