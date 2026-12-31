# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""`BesraModem` — the real ARDOP modem: PHY + ARQ behind the host `ModemCore` seam.

This binds the three validated layers into one modem:

  * the ARQ session (`besra.arq.session`) drives the NEWSTATE protocol,
  * the modulator (`besra.phy.modulator`) renders each frame the session sends
    to 12 kHz audio, and
  * the demodulator (`besra.phy.demodulator`) turns received audio back into the
    decoded frames the session consumes.

The modem renders into and decodes out of an injected audio link (`audio_out`
for transmit, `receive_audio` for receive). Time and I/O are driven one of two
ways over the same core:

  * **passive** — a synchronous pump (`besra.sim.air.StepAir`) calls
    `receive_audio`/`tick` directly, for deterministic radioless tests; or
  * **threaded** — `start(observer, threaded=True)` runs a background pump that
    drains delivered audio and advances timers off the wall clock, so the host
    server can drive it live. A single lock serialises the ARQ session across the
    host thread and the pump thread.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import logging
import queue
import threading
import time
from collections import deque

import numpy as np

from ..burst import cipher as CIPHER
from ..burst.stream import KEYING_S
from ..frame import callsign, frame as F
from ..host import protocol as P
from ..host.modem_core import ModemCore, ModemObserver, TransmitRefused
from ..phy import modulator
from ..phy.cwid import render_cwid
from ..phy.demodulator import SAMPLE_RATE, DecodedFrame, Demodulator
from .session import ArqSession, _is_data, peer_quality

log = logging.getLogger(__name__)

# Unattended links count from the first transmission after the last ID.
ID_INTERVAL_S = 540.0
#: An identification is not put off past this long after the last one, less the time to send it.
ID_LIMIT_S = 600.0 - 10.0

PING, PINGACK = 0x3E, 0x3D
#: Seconds between the end of a ping and the next: room for a turnaround and a PingAck.
PING_INTERVAL_S = 2.0


from hfmodem.core import mark
from hfmodem.core.regulatory import NotPermitted, centred
from hfmodem.core.recording import contact_established, contact_ended
from hfhost.waits import join
from hfmodem.core.hostio import report_over


class _ObserverAdapter:
    """Maps the ARQ session's `Observer` calls onto the host `ModemObserver`.

    The two vocabularies differ only in spelling (`newstate` vs `modem_newstate`);
    this is the thin seam that keeps the session ignorant of the host dialect."""

    def __init__(self, obs: ModemObserver, modem=None) -> None:
        self._obs = obs
        self.modem = modem

    def newstate(self, state: str) -> None:
        if self.modem is not None:
            if state == P.ArdopState.DISC:
                self.modem._use_bandwidth(*self.modem._arqbw)
            else:
                self.modem._settled = None
                if self.modem._burst is not None:
                    self.modem._burst.forget_close()
        self._obs.modem_newstate(state)

    def connected(self, remote: str, bw: int) -> None:
        if self.modem is not None:
            if self.modem._burst is not None:
                self.modem._burst.established(remote, bw)
            self.modem._session._recording_reason = 'link interrupted'
            contact_established(self.modem, 'ardop', self.modem._mycall, remote)
        self._obs.modem_connected(remote, bw)

    def disconnected(self) -> None:
        if self.modem is not None:
            reason = getattr(self.modem._session, '_recording_reason', 'link interrupted')
            contact_ended(self.modem, reason)
            report_over(self._obs, reason in ('disconnect', 'disc_timeout'),
                        len(self.modem._session.last_unconfirmed))
            self.modem.ended = reason
        self._obs.modem_disconnected()

    def data_received(self, kind: str, blob: bytes) -> None:
        self._obs.modem_data_received(kind, blob)

    def buffer(self, nbytes: int) -> None:
        self._obs.modem_buffer(nbytes)

    def pending(self, cancel: bool = False) -> None:
        self._obs.modem_pending(cancel)

    def target(self, call: str) -> None:
        self._obs.modem_target(call)

    def status(self, text: str) -> None:
        self._obs.modem_status(text)

    def rejected(self, remote: str, busy: bool) -> None:
        self._obs.modem_rejected(remote, busy)


class TransmissionRetired(ConnectionAbortedError):
    pass


class BesraModem(ModemCore):
    """A radio-capable ARDOP modem. Transmits by rendering frames into its audio
    link; receives by decoding audio the link delivers via `receive_audio`."""

    #: silence padded around a delivered burst so the leader detector has room to
    #: acquire and the decoder to flush (the demod's own convention).
    _PAD_LEAD = 2400
    _PAD_TAIL = 4800
    _BURST_LEAD, _BURST_TAIL = 1200, 7200
    #: Burst reads a stream: which of two headings it follows depends on what has come so far,
    #: so it gets the audio in pieces of a radio's size.
    _BURST_STEP = 1200

    def __init__(self, *, bandwidth: int = 500, timeout_s: int = 90,
                 leader_ms: int = modulator.DEFAULT_LEADER_MS,
                 threaded: bool = False, burst: bool = True) -> None:
        self.burst = burst
        #: `burst.known.Known`, which keeps the stations that Burst links were made with.
        self.burst_known = None
        #: Whether ConReq and ConAck carry the mark of `core.mark`.
        self.marked = False
        self.wide = False
        self.tx_passband_hz = None
        self._profile = None
        self._burst = None
        self._start_threaded = threaded    # host server drives live; sim drives passively
        self._mycall = ""
        self._myaux = ()
        self._session: ArqSession | None = None
        self._gridsquare = ""
        self._arqbw = (bandwidth, False)
        self._call_bandwidth = None
        self._use_bandwidth(*self._arqbw)
        self._listen = False
        self._protocolmode = "ARQ"
        self._timeout_s = timeout_s
        self._leader_ms = leader_ms
        self._trailer_ms = modulator.DEFAULT_TRAILER_MS
        self._codec_online = True
        self._drivelevel = 100
        self._autobreak = True
        self._cwid = 'FALSE'
        self.attended = False
        self.automatic_id = True
        self._closing_id = None
        #: When a deferred ID may go out, and whose. Unlike `_closing_id` it
        #: holds nothing up: a call may go ahead of it, and the call's own ID then does.
        self._owed_id = None
        self._fskonly = False
        self._monitor = True
        self._pingack = True
        self._ping = None
        self._settled = None
        self._fec = None
        self._fec_even = True
        self._fec_last = None
        self._fec_last_at = float("-inf")
        self._tx_bandwidth = None
        self._unidentified_since = None
        self._unidentified_as = None
        self._last_sent = ''
        self._id_given_up = None

        self._observer: ModemObserver | None = None
        self.retired = deque(maxlen=16)
        self.last_payload_status = None
        self._demod = Demodulator(expect_session=self.expected_session,
                                  rx_epoch=self.rx_epoch)
        self._clock = 0.0
        self.audio_out = None            # set by the air / device: called with int16 samples
        self.emitting_call = None
        #: The frame going out, for the operator's display.
        self.emitting = {}
        #: Told of each ARDOP Burst transmission received, for the same display.
        self.burst_heard = lambda name: None
        self.receive_poll = None         # live capture: drain RX before polling timers
        self.may_answer = lambda: True
        self.answer_cipher_modes = 'none'
        self.regulatory = ''             # the station's emission profile, for its notices
        self.may_identify = lambda: True
        self.longest_key_s = KEYING_S    # what the transmitter's own limit admits

        self._lock = threading.RLock()
        self._rx_q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._pump: threading.Thread | None = None
        self._running = False
        self._generation = 0
        self._holds = 0
        self._id_refusal = None
        self._holds_lock = threading.Lock()

    def burst_limits(self, cfg, dial):
        self.tx_passband_hz = cfg.resolved_profile.get('tx_passband_hz')
        self._profile, self._dial = cfg.profile, dial
        self._control, self._power = cfg.control, cfg.declared_power_w

    def permits_burst(self, hz: int) -> bool:
        if self.tx_passband_hz is not None:
            lo, hi = self.tx_passband_hz
            if lo > 1500 - hz / 2 or hi < 1500 + hz / 2:
                return False
        if self._profile is None:
            return True
        if hz > self._profile.max_bandwidth_hz:
            return False
        dial = self._dial()
        if dial is not None:
            try:
                self._profile.check(centred(dial, hz, technique='ardop', power_w=self._power),
                                    control=self._control, responding=self.connected)
            except NotPermitted:
                return False
        return True

    # -- ModemCore lifecycle ----------------------------------------------

    def start(self, observer: ModemObserver, *, threaded: bool | None = None) -> None:
        if self._session is not None or self._pump is not None and self._pump.is_alive():
            raise RuntimeError('ARDOP core already started or still retiring')
        self._generation += 1
        self._rx_q = queue.Queue()
        self._observer = observer
        self.ended = None                    # why the last contact ended
        self._session = ArqSession(
            self._mycall, transport=self, observer=_ObserverAdapter(observer, self),
            bandwidth=self._bandwidth, bandwidth_forced=self._bw_forced,
            timeout_s=self._timeout_s,
            listen=self._listen, identify=self._identify_on_close)
        self._session.myaux = self._myaux
        self._session.burst_wide = self._burst_wide
        self._session.answer_cipher_modes = self.answer_cipher_modes
        self._session.regulatory = self.regulatory
        CIPHER.provider()                    # loading one can take seconds, so not in a call
        self._session.accept_caller = getattr(observer, 'modem_accept_caller', self._session.accept_caller)
        self._session.peer_idle = getattr(observer, 'modem_peer_idle', self._session.peer_idle)
        self._session.fsk_only = self._fskonly
        self._attach_burst()
        self._session.tick(self._clock)      # publishes the initial NEWSTATE DISC
        self._session.autobreak = self._autobreak
        if self._start_threaded if threaded is None else threaded:
            self._t0 = time.monotonic()
            self._running = True
            self._pump = threading.Thread(target=self._run, name="besra-pump",
                                          daemon=True)
            self._pump.start()

    def stop(self) -> None:
        self._running = False
        self._generation += 1
        with self._lock:
            self._closing_id = self._owed_id = self._id_refusal = None
            self._fec = None
            self._ping = None
            if self._session is not None:
                self._session.abort()
                session = self._session
                self.retired.extend(dict(record) for record in session.retired)
                self.last_payload_status = dict(accepted=session.accepted_total,
                    confirmed=session.confirmed_total, discarded=session.discarded_total,
                    unconfirmed=session.last_unconfirmed)
            self._session = None
        pump = self._pump
        if pump is not None and pump is not threading.current_thread():
            if not join(pump, time.monotonic() + 30):
                raise RuntimeError('ARDOP core pump did not retire')
            self._pump = None

    def status(self, text: str) -> None:
        """Say something to the host on the STATUS line, from outside the session —
        the radio backend's receive funnel is the one thing here the ARQ layer
        cannot see. Silent before `start`, when there is no host to say it to."""
        if self._observer is not None:
            self._observer.modem_status(text)

    @property
    def state(self) -> str:
        if not self._codec_online:
            return P.ArdopState.OFFLINE
        if self._fec is not None:
            return P.ArdopState.FECSEND
        return self._session.state if self._session else P.ArdopState.OFFLINE

    @property
    def connected(self) -> bool:
        # `ModemCore.connected` reads `state` alone, which is ISS from the first
        # keyed ConReq — before any ConAck. Defer to the session's own notion,
        # which knows the connect handshake from a link a peer actually granted.
        return self._session.connected if self._session else False

    @property
    def queued(self) -> int:
        with self._lock:
            return self._session.queued if self._session else 0

    @property
    def confirmed(self) -> int:
        """Bytes of this link's payload the peer has acknowledged, read without the lock."""
        session = self._session
        return session.confirmed_total if session else 0

    @property
    def in_flight(self) -> int:
        """Bytes keyed and not yet acknowledged, read without the lock."""
        session = self._session
        if session is None:
            return 0
        burst = session.burst
        return session._in_process or (burst.in_flight if burst is not None else 0)

    @property
    def ahead(self) -> int:
        """Bytes the peer has behind a gap in what it acknowledged, read without the lock."""
        burst = self._session.burst if self._session else None
        return burst.ahead if burst is not None else 0

    @property
    def heard(self) -> int:
        """Frames of this link heard from the peer, read without the lock."""
        session = self._session
        return session.heard if session else 0

    def expected_session(self) -> int | None:
        """The ARQ session id the demodulator should treat as corroborating a bare
        control frame right now (`ArqSession.expected_session`), or None. A method
        rather than a property so it can be handed to a `Demodulator` as its
        `expect_session` callable — the radio backend's decoder polls it live. While
        pinging it is the unconnected session, which a PingAck carries."""
        if self._ping is not None:
            return 0xFF
        s = self._session
        return s.expected_session if s is not None else None

    def rx_epoch(self) -> int:
        """`ArqSession.rx_epoch` for the demodulator's memory ARQ, polled the same
        way and for the same reason as `expected_session`."""
        s = self._session
        return s.rx_epoch if s is not None else 0

    # -- config (the host server pushes these before start) ----------------

    def set_burst(self, on: bool) -> None:
        with self._lock:
            if self._session is not None and self._session.state != P.ArdopState.DISC:
                raise ValueError('burst setting requires an idle modem')
            self.burst = bool(on)
            self._attach_burst()

    def _attach_burst(self):
        self._burst = None
        if self._session is None:
            return
        if self.burst and not self._fskonly:
            from ..burst.link import BurstLink
            self._burst = BurstLink(self)
        self._session.burst = self._burst

    def set_fskonly(self, on: bool) -> None:
        with self._lock:
            if self._session is not None and self._session.state != P.ArdopState.DISC:
                raise ValueError('setting requires an idle modem')
            self._fskonly = on
            if self._session is not None:
                self._session.fsk_only = on
            self._attach_burst()

    def set_mycall(self, call: str) -> None:
        # The host sets MYCALL after start(), so push it into the live session.
        with self._lock:
            if self._closing_id is not None and not self.quiet:
                raise ValueError('closing identification is pending')
            self.restore_mycall(call)

    def restore_mycall(self, call: str) -> None:
        with self._lock:
            self._mycall = call
            if self._session is not None:
                self._session.mycall = call

    def set_myaux(self, calls) -> None:
        with self._lock:
            super().set_myaux(calls)
            if self._session is not None:
                self._session.myaux = self._myaux

    def set_listen(self, on: bool) -> None:
        self._listen = on
        with self._lock:
            if self._session is not None:
                self._session.listen = on and self._protocolmode == "ARQ"

    def set_protocolmode(self, mode: str) -> None:
        with self.transmit_hold() if mode == "RXO" else nullcontext(), self._lock:
            self._protocolmode = mode
            if mode == "RXO":
                self._go_quiet()
            if self._session is not None:
                self._session.listen = self._listen and mode == "ARQ"

    def set_codec(self, on: bool) -> None:
        with nullcontext() if on else self.transmit_hold(), self._lock:
            self._codec_online = on
            if not on:
                self._go_quiet()
            if self._observer is not None:
                self._observer.modem_newstate(self.state)

    def _go_quiet(self):
        self._fec = self._ping = None      # an identification still due waits for the resume
        if self._burst is not None:
            self._burst.silenced = True
        if self._session is not None and self._session.state != P.ArdopState.DISC:
            self._session.abort()
            self._owe_identification()

    def hold_transmit(self, on: bool) -> None:
        with self._holds_lock:
            self._holds += 1 if on else -1
        if on and (burst := self._burst) is not None:
            burst.silenced = True

    @property
    def transmit_held(self) -> bool:
        """A command that ends all sending is waiting: what plays the frame cuts it short."""
        return self._holds > 0

    def set_drivelevel(self, level: int) -> None:
        if not 0 <= level <= 100:
            raise ValueError("drive must be 0..100")
        with self._lock:
            self._drivelevel = level

    def set_autobreak(self, on: bool) -> None:
        with self._lock:
            self._autobreak = on
            if self._session is not None:
                self._session.autobreak = on

    def set_arqtimeout(self, seconds: int) -> None:
        with self._lock:
            self._timeout_s = seconds
            if self._session is not None:
                self._session._timeout_s = seconds

    def set_leader(self, milliseconds: int) -> None:
        if not 120 <= milliseconds <= 2500:
            raise ValueError('leader must be 120..2500 milliseconds')
        with self._lock:
            self._leader_ms = milliseconds

    def set_trailer(self, milliseconds: int) -> None:
        if not 0 <= milliseconds <= 200:
            raise ValueError('trailer must be 0..200 milliseconds')
        with self._lock:
            self._trailer_ms = milliseconds

    def set_cwid(self, mode: bool | str) -> None:
        if isinstance(mode, bool):
            mode = 'TRUE' if mode else 'FALSE'
        if mode not in ('TRUE', 'FALSE', 'ONOFF'):
            raise ValueError('CWID must be TRUE, FALSE or ONOFF')
        with self._lock:
            self._cwid = mode

    settles = True

    def when_settled(self, tell) -> None:
        with self._lock:
            self._settled = tell

    def _tell_settled(self):
        if (self._settled is None or self.state != P.ArdopState.DISC or self._ping is not None
                or self.identification_pending or self._owed_id is not None
                or self._burst is not None and self._burst.keys_next):
            return
        tell, self._settled = self._settled, None
        tell()

    @property
    def identification_pending(self):
        return self._closing_id is not None

    @property
    def owes_identification(self) -> bool:
        return self.identification_pending or self._owed_id is not None

    @property
    def identification_holds_channel(self) -> bool:
        """Not during a pause, nor between tries of one the station refused."""
        if self.quiet:
            return False
        if self._burst is not None and self._burst.answering_close:
            if self._burst.keys_next:
                return True
            if self._owed_id is not None:
                return self._last_sent == 'BurstEnd'
        if self._owed_id is not None:
            return self._burst is None or not self._burst.abort_waits
        return self._closing_id is not None and self._id_refusal is None

    @property
    def finishing(self) -> bool:
        """Whether a program with no more calls to make should stay for the closing ID.
        After a Burst goodbye a new call may go ahead of that ID, so it holds no channel."""
        return self.identification_holds_channel or (
            self._owed_id is not None and not self.quiet
            and self._burst is not None and self._burst.answering_close)

    @property
    def quiet(self) -> bool:
        return self._protocolmode == "RXO" or not self._codec_online

    @property
    def emission_bandwidth(self):
        return self._tx_bandwidth or self._bandwidth

    @property
    def pinging(self) -> bool:
        return self._ping is not None

    def ping(self, target, repeats):
        with self._lock:
            self._require_auxiliary_idle()
            payload = callsign.pack_callsign(self._mycall) + callsign.pack_callsign(target)
            self._ping = dict(payload=payload, left=repeats, due=self._clock)
            self._ping_tick(self._clock)

    def _ping_tick(self, now):
        ping = self._ping
        if now < ping['due']:
            return
        if not ping['left'] or self._session.state != P.ArdopState.DISC:
            self._ping = None
            return
        ping['left'] -= 1
        ping['due'] = now + self._send_probe(PING, ping['payload']) + PING_INTERVAL_S

    def _send_probe(self, frame_type, payload):
        # A ping goes out with twice the set leader.
        leader_ms = self._leader_ms * (2 if frame_type == PING else 1)
        self._tx_bandwidth = 200
        try:
            return self.send(frame_type, payload, 0xFF, leader_ms=leader_ms)
        finally:
            self._tx_bandwidth = None

    def _heard_ping(self, frame):
        ours = frame.target in (self._mycall, *self._myaux)
        if ours or self._monitor:
            self._observer.modem_ping(frame.caller, frame.target, frame.sn_db, frame.quality)
        if ours and self._pingack and self._session.listen and not self.identification_pending:
            answer = bytes([(frame.sn_db + 10) << 3 | max(0, (frame.quality - 30) // 10) & 7])
            self._send_probe(PINGACK, answer * 3)
            self._observer.modem_pingreply()

    def _require_auxiliary_idle(self):
        if self._protocolmode == "RXO":
            raise ValueError('Not from mode RXO')
        if (not self._codec_online or self.state != P.ArdopState.DISC
                or self.identification_pending):
            raise ValueError('unconnected transmission requires an idle online lane')

    def fec_send(self, on, mode, repeats, identify):
        with self._lock:
            if not on:
                self._fec = None
                if self._observer is not None:
                    self._observer.modem_newstate(self.state)
                return
            self._require_auxiliary_idle()
            fd = next(fd for fd in F.FRAMES.values() if fd.name == mode + '.E')
            self._settled = None
            self._fec = dict(frame=fd, repeats=repeats, identify=identify,
                             due=self._clock, payload=None, left=0)
            self._observer.modem_newstate(self.state)

    def _fec_tick(self, now):
        fec = self._fec
        if now < fec['due']:
            return
        if fec['payload'] is None:
            if not self._session.queued:
                return
            fec['payload'] = bytes(self._session._outbound[:fec['frame'].net_payload])
            fec['left'] = fec['repeats'] + 1
        ft = fec['frame'].type + int(not self._fec_even)
        self._tx_bandwidth = int(fec['frame'].name.split('.')[1])
        try:
            duration = self.send(ft, fec['payload'], 0xFF)
        finally:
            self._tx_bandwidth = None
        fec['left'] -= 1
        fec['due'] = now + duration
        if fec['left']:
            return
        self._session.fec_sent(len(fec['payload']))
        self._fec_even = not self._fec_even
        fec['payload'] = None
        if not self._session.queued:
            if fec['identify']:
                self._send_identification(self._mycall, self._gridsquare, self._cwid)
            self._fec = None
            self._observer.modem_newstate(self.state)

    def send_id(self):
        with self._lock:
            self._require_auxiliary_idle()
            self._send_identification(self._mycall, self._gridsquare, self._cwid)

    def _send_identification(self, call, grid, cwid):
        # ARDOP_Win uses the explicit NO-GS marker when no locator is set.
        grid = grid.upper() if grid else 'NO-GS'
        payload = callsign.pack_callsign(call) + callsign.packed6_encode(grid)
        samples = modulator.render_frame(0x30, payload=payload, session_id=0xff,
                                        leader_ms=self._leader_ms,
                                        trailer_ms=self._trailer_ms)
        if cwid != 'FALSE':
            samples = np.concatenate((samples, np.zeros(4800, dtype='<i2'),
                                      render_cwid(call, on_off=cwid == 'ONOFF')))
        # Morse's two tones and transitions need the 500 Hz profile even if
        # the ARQ bandwidth is 200. Declare it before the station sink is called.
        self._tx_bandwidth = max(self._bandwidth, 500 if cwid != 'FALSE' else 200)
        try:
            label = 'IDFrame' + (' + CWID' if cwid != 'FALSE' else '')
            duration = self._emit_samples(samples, identifies=call, label=label)
        finally:
            self._tx_bandwidth = None
        if self._owed_id is not None and self._owed_id[1][0] == call:
            self._owed_id = None
        if self._observer is not None:
            self._observer.modem_data_received('IDF', f' {call}:[{grid}] '.encode('ascii'))
        return duration

    def _send_closing_identification(self):
        """Send the identification due. Cut short or refused, it stays due; a
        transmitter that failed is reported and not tried again."""
        _, identity = self._closing_id
        try:
            self._send_identification(*identity)
        except TransmissionRetired:
            raise
        except TransmitRefused as exc:
            self._closing_id = (self._clock + 5, identity)
            if str(exc) != self._id_refusal and self._observer is not None:
                self._observer.modem_refused(f'closing identification not sent: {exc}')
            self._id_refusal = str(exc)
        except BaseException:
            self._closing_id = self._id_refusal = None
            self._id_given_up = self._unidentified_since
            raise
        else:
            self._closing_id = self._id_refusal = None

    def _identify_on_close(self, reason):
        if not self.automatic_id and self._cwid == 'FALSE':
            return
        identity = self._identity
        if reason in ('peer_disc', 'peer_abort'):
            # Give the closer the first ID. A Burst reply can yield to a new call.
            pending = min(self._clock + 5., self._id_limit), identity
            if self._burst is not None and self._burst.answering_close:
                self._owed_id = pending
            else:
                self._closing_id = pending
        else:
            try:
                self._send_identification(*identity)
            except TransmissionRetired:
                self._closing_id = (self._clock, identity)      # cut short, so still due
                raise

    @property
    def ended_calling(self) -> bool:
        """Whether the last thing sent was a connect request, which carries both callsigns."""
        return self._last_sent.startswith(('ConReq', 'BurstReq'))

    @property
    def _identity(self):
        return self._mycall, self._gridsquare, self._cwid

    def _owe_identification(self, after=5., identity=None):
        """After an abort, for what has gone out since the last ID. Each goodbye repeated to a
        Burst peer, given with the ``identity`` of its contact, puts the ID off again."""
        if not self.automatic_id and self._cwid == 'FALSE':
            return
        if (self._unidentified_since in (None, self._id_given_up) or self._closing_id is not None
                or self._owed_id is not None and identity is None):
            return
        self._owed_id = self._clock + after, identity or self._unidentified_as

    def forgive_identification(self):
        """The channel is another one now: what went out on the last is not identified here."""
        with self._lock:
            self._closing_id = self._owed_id = self._id_refusal = None
            self._unidentified_since = self._id_given_up = None

    def _owed_id_due(self, now) -> bool:
        if (self._owed_id is None or now < self._owed_id[0] or self.quiet
                or self.state != P.ArdopState.DISC or self._ping is not None):
            return False
        # Admission comes last: it takes the station.
        return (self._burst is None or self._burst.clear_for_id(
            now, self._owed_id[0], self._id_limit)) and self.may_identify()

    @property
    def _id_limit(self) -> float:
        return float('inf') if self._unidentified_since is None else (
            self._unidentified_since + ID_LIMIT_S)

    def two_tone_test(self):
        with self._lock:
            self._require_auxiliary_idle()
            # 250 alternating 20 ms leader symbols, with the sync repetition.
            signs = (-1) ** np.arange(250)
            signs[-1] *= -1
            self._emit_samples((signs[:, None]*modulator.LEADER_50BD).ravel(), label='two-tone test')

    def break_link(self) -> None:
        with self._lock:
            if self._session is not None and self._codec_online:
                self._session.request_break()

    @property
    def bandwidth(self) -> int:
        """The session bandwidth in force, which is also the passband a burst
        occupies — `radio.RadioLink` states the emission from it, and a host
        `ARQBW` moves both at once."""
        return self._bandwidth

    def set_bandwidth(self, hz: int, forced: bool) -> None:
        # ARQBW arrives after start() too, so push it into the live session —
        # otherwise the next ConReq goes out at whatever the modem was built
        # with, and the host's setting is a stored number that governs nothing.
        with self._lock:
            self._arqbw = (hz, forced)
            self._use_bandwidth(hz, forced)

    @contextmanager
    def _at_call_bandwidth(self):
        """An outgoing call's CALLBW, until the contact it opens is over."""
        if self._call_bandwidth is not None and self._session.state == P.ArdopState.DISC:
            self._use_bandwidth(*self._call_bandwidth)
        try:
            yield
        finally:
            if self._session.state == P.ArdopState.DISC:
                self._use_bandwidth(*self._arqbw)

    def _use_bandwidth(self, hz: int, forced: bool) -> None:
        self._bandwidth = min(hz, 2000)
        self._burst_wide = hz == 2400
        self._bw_forced = forced
        if self._session is not None:
            self._session.bandwidth = self._bandwidth
            self._session.burst_wide = self._burst_wide
            self._session.bandwidth_forced = forced

    # -- ModemCore session verbs ------------------------------------------

    def connect(self, target: str, repeats: int = 10, *, burst_only: bool = False,
                 try_burst_more: bool = False) -> None:
        with self._lock:
            if not self._codec_online:
                raise ValueError("codec is offline")
            if self._fec is not None:
                raise ValueError("FEC transmission active")
            if self._protocolmode != "ARQ":
                raise ValueError("protocol mode is not ARQ")
            if self.identification_pending:
                raise ValueError('waiting for end-of-call identification')
            if self._session is None:
                raise ValueError('modem session is not running')
            self._ping = None
            if self._burst is not None and self._session.idle:
                self._burst.caller = True
            try:
                with self._at_call_bandwidth():
                    self._session.connect(target, repeats, burst_only=burst_only,
                                          try_burst_more=try_burst_more)
            finally:
                if self._burst is not None and self._session.idle:
                    self._burst.caller = False

    def burst_connect(self, target: str, repeats: int = 5) -> None:
        with self._lock:
            self._require_auxiliary_idle()
            if self._burst is None:
                raise ValueError('burst is off')
            if self._protocolmode != "ARQ":
                raise ValueError("protocol mode is not ARQ")
            if self._session.burst_can_call(target):
                self._ping = None
                with self._at_call_bandwidth():
                    self._session.burst_call(target, repeats)
            else:
                self.connect(target, repeats)

    def transmit(self, blob: bytes) -> None:
        with self._lock:
            if not self._codec_online:
                raise ValueError("codec is offline")
            if self._session is None:
                return
            self._session.queue_data(blob)

    def reply(self, blob: bytes) -> None:
        """`transmit` on the link that is up. With none, the bytes go nowhere,
        where `transmit` would keep them for the next link."""
        with self._lock:
            if self._session is not None and self._session.connected:
                self.transmit(blob)

    def purge_buffer(self) -> None:
        with self._lock:
            if self._fec is not None:
                self.fec_send(False, "", 0, False)
            if self._session is None:
                return
            self._session.purge()

    def restore_buffer(self) -> None:
        with self._lock:
            if self._session is not None and self._session.purged:
                self.transmit(self._session.purged)

    def forget_purged(self) -> None:
        with self._lock:
            if self._session is not None:
                self._session.purged = b''

    @property
    def close_acknowledged(self) -> bool:
        return self._session is not None and self._session.close_acknowledged

    def disconnect(self, discard: bool = False) -> None:
        with self._lock:
            if self._session is not None:
                self._session.disconnect(discard=discard)

    def abort(self, silent: bool = False) -> None:
        """End the contact at once. A Burst peer is told, unless ``silent``. An identification
        owed follows once the channel is free."""
        with self._lock:
            self._fec = None
            self._ping = None
            if (self._closing_id is not None and not (self.quiet or self.transmit_held)
                    and self.may_identify()):
                # The contact already ended; abort cuts short only the wait
                # before its closing ID, never the ID itself.
                try:
                    self._send_closing_identification()
                except TransmissionRetired:
                    pass
                except Exception as exc:
                    if self._observer is not None:
                        self._observer.modem_fault(f'closing identification failed: {exc}')
            if self._session is None:
                return
            if self._burst is not None and (silent or self.quiet or self.transmit_held):
                self._burst.silenced = True
            elif self._burst is not None:
                try:
                    self._burst.hang_up()
                except TransmissionRetired:
                    pass
                except Exception as exc:
                    if self._observer is not None:
                        self._observer.modem_fault(f'abort not sent: {exc}')
            self._session.abort()
            self._owe_identification()

    # -- the ARQ session's Transport: render a frame into the audio link ---

    def send(self, frame_type: int, payload: bytes, session_id: int, *,
             leader_ms: int | None = None) -> float:
        identification_duration = 0.0
        data = _is_data(frame_type)
        if self.connected and data and self._id_due():
            identification_duration = self._send_identification(self._mycall, self._gridsquare, 'FALSE')
        self._report_speed(frame_type, 'TX')
        # ConReq/Ping/ID (unconnected frames) go out with Session ID 0xFF; both
        # ends re-derive the real session from the callsigns (spec §2.1).
        wire_session = 0xFF if F.FRAMES[frame_type].forces_session else session_id
        samples = modulator.render_frame(frame_type, payload=payload,
                                         session_id=wire_session,
                                         leader_ms=self._leader_ms if leader_ms is None else leader_ms,
                                         trailer_ms=self._trailer_ms)
        # The caller's own ConAck, like the answerer's to the last bit, stays plain: were the
        # caller to hear itself, it would take its mark for the answerer's.
        if self.marked and (0x31 <= frame_type <= 0x38
                            or 0x39 <= frame_type <= 0x3C and self.state == P.ArdopState.IRS):
            samples = mark.put(samples, SAMPLE_RATE).round().clip(-32768, 32767).astype('<i2')
        caller = (callsign.unpack_callsign(payload[:6])
                  if 0x31 <= frame_type <= 0x38 or frame_type == PING else None)
        return identification_duration + self._emit_samples(
            samples, label=F.FRAMES[frame_type].name, payload_bytes=len(payload),
            position=self.confirmed if data else None, identifies=caller, payload=payload if data else None)

    def _report_speed(self, frame_type, way):
        name, dot, parity = F.FRAMES[frame_type].name.rpartition('.')
        if dot and self.connected:
            size = 'S' if name.endswith('S') else 'N'
            self._observer.modem_speed(f'1/{size}/{name.split(".")[1]} {way} {name}')

    def _id_due(self) -> bool:
        return ((self.automatic_id or self._cwid != 'FALSE') and not self.attended
                and self._unidentified_since is not None
                and self._clock - self._unidentified_since >= ID_INTERVAL_S)

    def _emit_samples(self, samples, *, label='', payload_bytes=None, attempt=None, position=None,
                      identifies=None, form='', payload=None):
        if self.quiet:
            return 0.0
        if self.transmit_held:
            raise TransmissionRetired('ARDOP transmission stopped by the host')
        if self._drivelevel != 100:
            samples = np.rint(samples.astype(float) * self._drivelevel / 100).astype("<i2")
        else:
            samples = np.asarray(samples, dtype='<i2')
        stream = self._burst.stream if label.startswith('Burst.') and self._burst else None
        recut = None
        if payload_bytes and position is not None:
            if stream is not None:
                if stream.recut:
                    recut = (*stream.recut, stream.repeated, stream.sent - stream.new_from)
                log.info("payload %d bytes at %d repeated=%d new=%d:%d try=%d again=%d%s",
                         payload_bytes, position,
                         stream.repeated, stream.new_from, stream.sent, attempt, stream.again,
                         ' recut=%s missed=%d' % stream.recut if recut else '')
            else:
                log.info("payload %d bytes at %d", payload_bytes, position)
        receipt = ''
        if stream is not None and ' answer' in label:
            receipt = stream.our_receipt(self._session.received_total)
        elif label.startswith(('DATAACK', 'DATANAK')) and self._session and self._session.receipt:
            receipt = self._session.receipt + ' bytes'
        log.info("TX %s %.2fs%s%s", label, len(samples) / SAMPLE_RATE, form and f" {form}", receipt)
        self.emitting = dict(packet_kind=label, payload_bytes=payload_bytes, attempt=attempt)
        if stream is not None and payload_bytes:
            payload = b''.join(part.payload for part in stream._flight)
        if payload is not None:
            self.emitting['payload'] = bytes(payload)
        if recut:
            self.emitting['recut'] = recut
        if receipt:
            self.emitting['receipt'] = receipt
        obs = self._observer
        generation = self._generation
        since = self._unidentified_since
        # Repeating a lost answer belongs to the contact already identified.
        if label in ('END', 'BurstEnd') and self.state == P.ArdopState.DISC and since is None:
            self.emitting['closing_repeat'] = True
        elif since is None:
            self._unidentified_since = self._clock
        self._unidentified_as = self._identity
        try:
            if obs is not None:
                obs.modem_ptt(True)
            if generation != self._generation:
                raise TransmissionRetired('ARDOP transmission cancelled before submission')
            if self.audio_out is not None:
                self.emitting_call = identifies
                try:
                    self.audio_out(samples)
                except Exception as exc:
                    if self.transmit_held:
                        raise TransmissionRetired('ARDOP transmission stopped by the host') from exc
                    raise
                finally:
                    self.emitting_call = None
            if generation != self._generation:
                raise TransmissionRetired('ARDOP transmission retired during submission')
            self._id_given_up, self._last_sent = None, label
            if identifies:
                self._unidentified_since = None
        except TransmitRefused:
            self._unidentified_since = since        # nothing went out
            raise
        finally:
            if obs is not None:
                obs.modem_ptt(False)
        # The transmit-frame duration, so the session can schedule its repeat from
        # when the frame *ends* (the reference anchors dttNextPlay after playback),
        # not from when it starts — otherwise a 1.75 s ConReq eats the listen window.
        return len(samples) / SAMPLE_RATE

    # -- receive / timing --------------------------------------------------

    def deliver_rx(self, samples: np.ndarray) -> None:
        """Hand received audio to the modem. In threaded mode it is queued for
        the pump; passively it decodes inline."""
        if self._running:
            self._rx_q.put(samples)
        else:
            self.receive_audio(samples)

    def receive_audio(self, samples: np.ndarray) -> None:
        if not self._codec_online:
            return
        with self._lock:
            if self._burst is not None and self._session is not None:
                audio = np.concatenate([
                    np.zeros(self._BURST_LEAD, dtype=np.float32),
                    np.asarray(samples, dtype=np.float32),
                    np.zeros(self._BURST_TAIL, dtype=np.float32)])
                heard = [self._burst.feed(audio[at:at + self._BURST_STEP])
                         for at in range(0, len(audio), self._BURST_STEP)]
                if any(heard) or self._burst.owns:
                    return
        padded = np.concatenate([
            np.zeros(self._PAD_LEAD, dtype="<i2"), samples,
            np.zeros(self._PAD_TAIL, dtype="<i2")])
        self.receive_frames(self._demod.decode(padded))

    def receive_stream(self, samples: np.ndarray) -> bool:
        with self._lock:
            if self._burst is None or self._session is None or not self._codec_online:
                return False
            if len(samples):
                if self._running:
                    self._clock = self._session._now = time.monotonic() - self._t0
                self._burst.feed(np.asarray(samples, dtype=np.float32))
            return self._burst.owns

    @property
    def burst_keys_next(self) -> bool:
        return self._burst is not None and self._burst.keys_next

    def peer_receipt(self, frame):
        if self._session is None:
            return ''
        now = time.monotonic() - self._t0 if self._running else self._session._now
        return self._session.peer_receipt(frame, now)

    def receive_frames(self, frames: list[DecodedFrame]) -> None:
        """Feed already-decoded frames to the session. The radio backend decodes a
        rolling window on its own thread and reports each frame once it has decoded,
        so it enters here rather than through `receive_audio` — its windows overlap,
        and the same frame decoded a second time would replay its DATAACK and clear a
        data frame the peer never acknowledged. The one repeat it does hand up is a
        position it had only failed at before (`RollingDecoder.DEDUP_S`), which
        arrives as a NAK this end now has the payload to correct."""
        for frame in frames:
            fd = F.FRAMES.get(frame.type)
            # A DATAACK/DATANAK's own type carries the peer's grade of the frame it
            # answers — the whole of our transmit-rate feedback, and invisible while
            # all 32 codes logged under the one frame name.
            graded = peer_quality(frame.type)
            log.info("RX %s sess=%#04x ok=%s%s%s%s%s%s%s", fd.name if fd else hex(frame.type),
                     frame.session_id,
                     "UNVERIFIED" if frame.unverified else frame.ok,
                     " HEADER-ONLY" if frame.header_only else "",
                     "" if graded is None else f" theirq={graded}",
                     "" if frame.quality is None else f" q={frame.quality}",
                     # q=0 is a legal grade and also what is left when the body ran
                     # off the end of the capture (`DecodedFrame.truncated`), and
                     # five of the second kind were carried for days as the first.
                     " TRUNCATED" if frame.truncated else "",
                     f" {frame.caller}>{frame.target}" if frame.caller else "",
                     self.peer_receipt(frame) if graded is not None else "")
        with self._lock:
            if self._session is None or not self._codec_online:
                return
            # The timer pump is held off this lock for a whole transmission, so the
            # session's clock can be a frame old here, and a repeat scheduled from it
            # keys with no gap left to hear the answer in.
            if self._running:
                self._clock = self._session._now = time.monotonic() - self._t0
            for frame in frames:
                if self._fec is not None:
                    continue
                fd = F.FRAMES.get(frame.type)
                if (self._ping is not None and frame.type == PINGACK and frame.ok
                        and frame.session_id == 0xFF):
                    self._ping = None
                    self._observer.modem_pingack(frame.pingack_sn_db, frame.pingack_quality)
                    continue
                if self._session.state == P.ArdopState.DISC and frame.session_id == 0xFF:
                    if frame.type == PING:
                        if frame.ok:
                            self._heard_ping(frame)
                        continue
                    if frame.type == 0x30 and frame.ok:
                        self._fec_last = None
                        if self._burst is not None:
                            self._burst.identified(frame.caller)
                        if self._monitor:
                            self._observer.modem_data_received('IDF',
                                f' {frame.caller}:[{frame.grid or "NO-GS"}] '.encode('ascii'))
                        continue
                    if fd is not None and fd.has_crc and not frame.header_only:
                        if self._fec_last is not None and frame.type != self._fec_last[0]:
                            self._fec_last = None
                        if frame.ok:
                            identity = (frame.type, frame.payload)
                            if (self._monitor or self._protocolmode == 'FEC') and (
                                    identity != self._fec_last or self._clock - self._fec_last_at > 30):
                                self._observer.modem_data_received('FEC', frame.payload)
                            self._fec_last = identity
                            self._fec_last_at = self._clock
                        continue
                if self.identification_pending:
                    # Retain the previous session's lost-END recovery without
                    # accepting another call during its closing identification.
                    if frame.type != 0x29:
                        continue
                if frame.ok and frame.session_id == self._session.expected_session:
                    self._report_speed(frame.type, 'RX')
                self._session.on_receive(frame.type, self._frame_payload(frame),
                                         frame.session_id, frame.ok, frame.quality,
                                         header_only=frame.header_only)

    def tick(self, now: float) -> None:
        self._clock = now
        with self._lock:
            self._tell_settled()
            if self.receive_poll is not None:
                # Waiting for the receive lock may itself make IDLE due.
                if self._running:
                    now = self._clock = time.monotonic() - self._t0
                if self._session is not None:
                    # A passive sample-clock owner also needs the new timestamp
                    # before a polled ACK can schedule its next DATA/repeat.
                    self._session._now = now
                if self.receive_poll(force=self._session is not None
                                     and self._session.idle_due(now)):
                    return              # acquired peer frame/trailer still on air
                if self._running:
                    now = self._clock = time.monotonic() - self._t0
            if self._session is not None and self._codec_online:
                if self._fec is not None:
                    self._fec_tick(now)
                    return
                if self._ping is not None:
                    self._ping_tick(now)
                if self._owed_id_due(now):
                    self._closing_id, self._owed_id = self._owed_id, None
                if self._closing_id is not None and not self.quiet:
                    if (now < self._closing_id[0] or not self.may_identify()
                            or now < self._id_limit and self._burst is not None
                            and self._burst.peer_lingers(now)):
                        if self._burst is not None and self._burst.keys_next:
                            self._burst.tick(now)
                        return
                    self._send_closing_identification()
                    return
                self._session.tick(now)

    def _run(self) -> None:
        """Threaded pump: decode delivered audio and advance timers off the wall
        clock until stopped."""
        while self._running:
            try:
                samples = self._rx_q.get(timeout=0.1)
            except queue.Empty:
                samples = None
            if samples is not None:
                try:
                    self.receive_audio(samples)
                except TransmissionRetired:
                    pass
                except Exception as exc:  # a malformed burst must not kill the pump
                    obs = self._observer
                    if obs is not None:
                        obs.modem_fault(f"receive error: {exc}")
            if not self._running:
                break
            try:
                self.tick(time.monotonic() - self._t0)
            except TransmissionRetired:
                pass
            except Exception as exc:
                # Failed timed/closing submissions retire the contact, but
                # must not silently kill the standalone core's only pump.
                self.abort(silent=True)
                obs = self._observer
                if obs is not None:
                    obs.modem_fault(f'timing/transmit error: {exc}')

    @staticmethod
    def _frame_payload(frame: DecodedFrame) -> bytes:
        """Reconstruct the byte payload the ARQ session expects, since the demod
        surfaces some frames as parsed fields rather than raw bytes: the packed
        caller‖target for ConReq/Ping, the packed callsign‖grid for an ID frame,
        the timing triple for a ConAck. Everything else carries its bytes."""
        fd = F.FRAMES.get(frame.type)
        name = fd.name if fd else ""
        if (name.startswith("ConReq") or name == "Ping") and frame.caller and frame.target:
            return callsign.pack_callsign(frame.caller) + callsign.pack_callsign(frame.target)
        if name == "IDFrame" and frame.caller:
            # The ARQ session never consumes an ID's grid, so a missing/short one
            # is zero-filled rather than raising out of the pump (pack_grid is
            # strict about 2/4/6/8-char grids).
            grid = frame.grid or ""
            packed_grid = callsign.pack_grid(grid) if len(grid) in (2, 4, 6, 8) else b"\x00" * 6
            return callsign.pack_callsign(frame.caller) + packed_grid
        if name.startswith("ConAck"):
            t = min(255, (frame.conack_timing_ms or 0) // 10)
            return bytes([t, t, t])
        return frame.payload or b""
