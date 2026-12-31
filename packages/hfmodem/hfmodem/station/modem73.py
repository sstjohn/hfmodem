# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""AX.25 contacts on the MODEM73 station lane."""
import secrets

from hfmodem.ax25.connected import SABM, UA
from hfmodem.ax25.frame import parse
from hfmodem.core import mark
from hfmodem.core.hostio import report_over
from hfmodem.core.progress import Transfer
from hfmodem.modem73 import Modem
from hfmodem.modem73.session import RATE, Session, canonical

from .bursts import carrying
from .aether import AetherModem, Runtime as GrantedRuntime


class Runtime(GrantedRuntime):
    name = 'MODEM73'
    protocol = 'modem73'
    _peer_close = None

    def _new_session(self, **options):
        session = Session(lambda: self.now, longest_s=options['longest_s'],
                          vox=self.station.cfg.rig.ptt.backend == 'vox')
        session.admit_contact = lambda: self.contact.admit(**self._authority())
        return session

    @property
    def active(self):
        return super().active or bool(self.session.controls)

    def _airs_for_session(self):
        return (2400,)

    def _new_receiver(self, airs):
        return Modem('NOCALL')

    def _resume_receiver(self, at):
        return self._new_receiver(self._airs)

    def _receive(self, samples):
        packets = self._receiver.feed(samples)
        with self._lock:
            session = self.session
            if self._receiver.last_station == session.identifier:
                session.identifier = secrets.randbelow(65534) + 1
            if self._receiver.busy:
                session.access.busy(self.now)
            for packet in packets:
                if self.modem is not None and self.contact.other is None:
                    before = session.delivered
                    session.heard(packet)
                    if session.active:
                        receipt = f' ack={session.delivered}' if session.delivered > before else ''
                        self._say('rx', f'{packet.format}, {packet.snr:.0f} dB SNR{receipt}')

    def step(self):
        while self._audio:
            self._hear(self._audio.popleft())
        self._tell()
        with self._lock:
            if self._receiver is None or self.now - self._next / RATE > .25:
                return
            burst = self.session.due(self._receiver.busy)
        if burst:
            self._key(burst)
        self._tell()
        if not self.active and self.contact.token is not None:
            self.contact.release_if(lambda: not self.active, peer_closed=self._peer_close)
            self._peer_close = None

    def _key(self, burst):
        from .link import _names_station
        samples = burst.samples()
        frames = [parse(raw) for _, raw in burst.frames]
        control = frames[0].control
        about = carrying(b''.join(frame.info for frame in frames if not frame.control & 1))
        if self.marked and control & 0xef in (SABM, UA):
            samples[38400:] = mark.put(samples[38400:], RATE)
        keys = ' '.join(key for key, _ in burst.frames)
        what = 'control' if control & 1 else 'data'
        self._say('tx', f'{what}, {keys}, {len(samples)/RATE:.2f} s')
        begin = int(self.station.audio.sample_now())
        end = None
        self.keying = True
        try:
            if self.contact.admit(**self._authority()):
                end = self.lane.emit(samples, '2400', on_ptt=self._ptt, about=about,
                                     responding=not self.session.leads,
                                     identifies=_names_station(self.station.arbiter, burst.source),
                                     **self._authority())
        finally:
            self.keying = False
            self._muted.append((begin, int(self.station.audio.sample_now()) + RATE // 20))
            with self._lock:
                self.session.sent(None if end is None else end / RATE)
        if end is None:
            self._warn('MODEM73 transmission refused')

    def _tell(self):
        session = self.session
        while session.events:
            if session.events[0][0] == 'disconnected' and session.controls:
                return
            kind, *args = session.events.popleft()
            observer = self.modem and self.modem.observer
            if observer is None:
                continue
            if kind == 'calling':
                observer.modem_pending()
            elif kind == 'connected':
                self.transfer = Transfer()
                self._peer_close = None
                observer.modem_connected(*args, '2400')
            elif kind == 'data':
                self.transfer.received += len(args[0])
                observer.modem_data_received(args[0])
            elif kind == 'queued':
                self.transfer.acknowledge(session.delivered, self.now)
                observer.modem_buffer(session.queued)
            elif kind == 'snr':
                observer.modem_snr(args[0])
            elif kind == 'ui':
                if report := getattr(observer, 'modem_group', None):
                    report(*args)
            elif kind == 'cq':
                observer.modem_cqframe(args[0], '2400', args[1])
            elif kind == 'disconnected':
                why, lost = args
                self._peer_close = why == 'peer disconnect'
                self._say('link', why)
                report_over(observer, self._peer_close or why == 'peer confirmed disconnect', lost)
                observer.modem_disconnected()


class StationModem(AetherModem):
    widths = ('2400',)
    supports_frame_force = False
    default_compression = 'OFF'

    def stop(self):
        with self.runtime._lock:
            if self.runtime.modem is self:
                super().stop()
                self.runtime.session.events.clear()

    def set_mycall(self, calls):
        calls = tuple(map(canonical, calls))
        with self.runtime._lock:
            self._session().calls = calls

    def connect(self, src, dst, vias=None, *, scan_s=0):
        if vias:
            raise ValueError('MODEM73 calls are direct')
        with self.runtime._lock:
            self._session().call(src, dst)

    def set_bandwidth(self, bw):
        if str(bw) != '2400':
            raise ValueError('MODEM73 takes 2400 Hz')

    def set_compression(self, mode):
        if mode != 'OFF':
            raise ValueError('MODEM73 offers no link compression')

    def _outbox(self):
        return self._session()

    @property
    def confirmed(self):
        return self.runtime.session.delivered

    @property
    def ahead(self):
        return 0

    def send_cq(self, call, bw, force=False):
        self.set_bandwidth(bw)
        with self.runtime._lock:
            session = self._session()
            if session.active or session.controls or canonical(call) not in session.calls:
                raise ValueError('a CQ needs MYCALL and no contact')
            session.mycall = session.local = canonical(call)
            session.leads = True
            session.unproto('CQ', b'CQ')

    def send_beacon(self, text, force=False):
        raise ValueError('MODEM73 has no callsign beacon')

    def cancel_frame(self):
        with self.runtime._lock:
            if self.runtime.keying:
                return False
            session = self._session()
            if not session.active and session.controls and parse(session.controls[0][0]).control == 3:
                session.controls.clear()
            return True


Runtime.modem_class = StationModem
