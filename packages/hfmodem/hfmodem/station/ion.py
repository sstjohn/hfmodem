# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF on the station's radio."""
from math import isfinite
from threading import Thread

from hfmodem.kahu import draft, link as frames, tables, transmit, words
from hfmodem.kahu.receiver import Receiver
from hfmodem.kahu.session import Session

from .bursts import carrying
from .aether import AetherModem, Runtime as GrantedRuntime


class Runtime(GrantedRuntime):
    name = 'Ion HF'
    protocol = 'ion'
    draft = draft
    frames = frames
    transmit = transmit
    words = words
    receiver_class = Receiver

    def __init__(self, lane):
        self._heard = []
        self._preparing = None
        super().__init__(lane)

    def start(self):
        self._preparing = 'Ion HF is preparing its tables.'
        self._worker = Thread(target=self._prepare, name='ion-tables', daemon=True)
        self._worker.start()
        super().start()

    def _prepare(self):
        try:
            tables.load()
        except Exception as error:
            self._preparing = str(error) or type(error).__name__
            self._warn(self._preparing)
        else:
            self._preparing = None

    def feed(self, chunk):
        if self._preparing is None:
            super().feed(chunk)

    def _new_session(self, **options):
        return Session(longest_s=options['longest_s'], lead_s=options['lead_s'])

    def _airs_for_session(self):
        return (2450,)

    def _new_receiver(self, airs):
        return Receiver()

    def _resume_receiver(self, at):
        return self._receiver.resumed()

    def _session_heard(self, heard):
        before = self.session.size
        if not heard.partial and not heard.failed and frames.read_user(heard.user).session == 0:
            for raw in heard.frames:
                try:
                    frame = frames.read(raw) if raw else None
                except ValueError:
                    continue
                if frame and frame.kind == 0xfe and not frame.flags and not frame.field:
                    observer = self.modem and self.modem.observer
                    if report := getattr(observer, 'modem_public_frame', None):
                        report(frame.payload, heard.snr_db)
                    return
        self.session.heard(heard, self._origin / draft.RATE)
        if not heard.partial:
            self._heard.append((heard, self.session.size - before))
            if self.modem is not None and self.modem.observer is not None:
                self.modem.observer.modem_snr(heard.snr_db if isfinite(heard.snr_db) else self.session.heard_snr_db)

    def _turn(self, turn):
        return (turn.burst,), turn.at

    def _turn_sent(self, turn, end):
        self.session.sent(turn.at, end)

    def _admission_refused(self):
        if self.session.state == Session.ANSWERING:
            self.session.abort()

    def _describe(self, turn=None):
        heard, self._heard = self._heard, []
        for report, size in heard:
            self._report_read(words.heard(report, size, self._parts), size)
        if not heard and self._asked:
            self._say('rx', f'no answer to our {self._asked}')
        self._parts, self._asked = 0, None
        if turn is not None:
            burst, = turn
            line = words.sent(burst)
            self._parts = len(burst.frames)
            self._asked = next((what for what in ('call', 'data', 'ACK poll', 'disconnect')
                                if line.startswith(what)), None)
            if line.startswith(('ACK,', 'full ACK,')):
                line += f' ack={self.session._receive_at}+{sum(map(len, self.session._held.values()))}'
            self._say('tx', line)

    def _about(self, turn):
        burst, = turn
        read = map(frames.read, burst.frames)
        return carrying(b''.join(frame.payload for frame in read if frame.kind == frames.DATA))

    def _make_audio(self, turn):
        burst, = turn
        return transmit.wave(burst, self.session.peer_slice)

    def _bandwidth(self):
        return '2450'

    def _connected_width(self, peer):
        return '2450'


class IonModem(AetherModem):
    def connect(self, src, dst, vias=None):
        if reason := self.runtime._preparing:
            raise ValueError(reason)
        super().connect(src, dst, vias)

    def set_mycall(self, calls):
        calls = tuple(call.upper() for call in calls)
        for call in calls:
            call.encode('ascii')
            if not call or ' ' in call:
                raise ValueError('callsigns are nonempty ASCII words')
        with self.runtime._lock:
            self._session().calls = calls

    def set_bandwidth(self, bw):
        if str(bw) != '2450':
            raise ValueError('Ion HF links are only 2450 Hz wide')

    def set_compression(self, mode):
        if mode != 'OFF':
            raise ValueError('Ion HF offers no compression')

    def _outbox(self):
        return self._session()

    def send_beacon(self, text, force=False):
        raise ValueError('Ion HF has no beacon')


Runtime.modem_class = IonModem
