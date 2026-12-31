# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""OHF 2800 on the station's capture clock."""
import codecs
from math import log10

from hfmodem.aplomado import frames as f, gears, messages, wave
from hfmodem.aplomado.air import Beacon
from hfmodem.aplomado.receiver import NARROW_CARRIERS, Receiver
from hfmodem.aplomado.session import CAPS, Driver, Session
from hfmodem.core import mark
from hfmodem.core.downloads import flat, save_file
from hfmodem.core.hostio import report_over
from hfmodem.core.progress import Transfer
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.session_transcript import one_line

from .bursts import carrying
from .aether import AetherModem, Runtime as GrantedRuntime

_NAMES = {f.CONNECT: 'call', f.REPLY: 'answer', f.DATA: 'data', f.PARTS: 'data',
          f.ACK: 'ACK', f.DATAGRAM: 'datagram', f.ID: 'ID', f.DISC: 'disconnect',
          f.RESUME: 'resume', f.BUSY: 'busy', f.ANSWER: 'QSY answer'}
_CHAT = 'hfmodem-chat'


def width(narrow):
    return '500' if narrow else '2800'


class Runtime(GrantedRuntime):
    name = 'OHF 2800'
    protocol = 'ohf2800'

    downloads = None

    def _save_file(self, name, data):
        from hfmodem.core.public_data import data_root
        root = self.downloads or data_root() / 'vmail' / 'downloads'
        return save_file(root, flat(name), data)

    def _new_session(self, **options):
        session = Session(save_file=self._save_file)
        self.driver = Driver(session, Receiver(narrow=NARROW_CARRIERS), lambda: self.now)
        self._count = 0
        return session

    @property
    def active(self):
        return super().active or self.session.replying or self.now < (self._release_at or 0.)

    def _airs_for_session(self):
        return (500, 2800)

    def _new_receiver(self, airs):
        self.driver = Driver(self.session, Receiver(narrow=NARROW_CARRIERS), lambda: self.now)
        return self.driver.receiver

    def _resume_receiver(self, at):
        self.driver.receiver = self._receiver.resumed()
        return self.driver.receiver

    def _receive(self, samples):
        with self._lock:
            self.driver.origin = self._origin / CARD_RATE_HZ
            session = self.session
            listening = session.listening
            session.listening = listening and self.contact.other is None
            try:
                reports = self.driver.feed(samples)
            finally:
                session.listening = listening
            if session.connected and not self.contact.token and not self.contact.admit(**self._authority()):
                session.abort()
                session.events.clear()
                return
            for heard in reports:
                if session.connected and getattr(heard.header, 'call', session.peer.call) == session.peer.call:
                    gear = getattr(heard.header, 'gear', 'short ACK')
                    self._say('rx', f'{gear}, {heard.snr_db:.0f} dB SNR ack={session.confirmed}+{session.ahead}')

    def step(self):
        while self._audio:
            self._hear(self._audio.popleft())
        self._tell()
        with self._lock:
            listened = None if self._next is None else self._next / CARD_RATE_HZ
            turn = self.driver.due(listened)
        if turn:
            self._key(turn)
        self._tell()
        if not self.active and self.contact.token is not None:
            self.contact.release_if(lambda: not self.active, peer_closed=self._peer_close)
            self._peer_close = None

    _peer_close = None

    def _refused(self, reason):
        with self._lock:
            self.session.missed(retry=False)
            self.session.abort()
            self.session.datagrams.clear()
            if self.modem:
                self.modem.failure = reason
        self._warn(f'not sent: {reason}')

    def _key(self, turn):
        from .link import _names_station
        session = self.session
        burst = turn.burst
        frame = burst.frame
        beacon = isinstance(frame, Beacon)
        kind = None if beacon else frame.kind
        if not self.contact.admit(**self._authority()):
            self._refused('the station has another contact or owes identification')
            return
        samples = burst.samples(wave)
        if self.marked and kind in (f.CONNECT, f.REPLY):
            samples = mark.put(samples, CARD_RATE_HZ).astype(samples.dtype)
        name = 'beacon' if beacon else _NAMES[kind]
        parts = (frame.body,) if kind == f.DATA else frame.body if kind == f.PARTS else ()
        about = carrying(b''.join(part.plain() for part in parts), name)
        named = beacon or kind in (f.DISC, f.ID, f.DATAGRAM)
        call = frame.call if beacon else frame.src
        narrow = gears.narrow(burst.gear) or burst.gear in ('fast', 'robust')
        receipt = f' ack={self.transfer.received}' if kind == f.ACK and frame.session else ''
        self._say('tx', f'{name}, {burst.gear}, {len(samples) / CARD_RATE_HZ:.2f} s{receipt}')
        begin = int(self.station.audio.sample_now())
        self.keying = True
        try:
            end = self.lane.emit(samples, width(narrow), at=None, on_ptt=self._ptt, about=about,
                                 responding=not session.leads and not beacon and kind != f.DATAGRAM,
                                 identifies=named and _names_station(self.station.arbiter, call),
                                 **self._authority())
        finally:
            self.keying = False
            self._muted.append((begin, int(self.station.audio.sample_now()) + CARD_RATE_HZ // 20))
        with self._lock:
            if end is None:
                self._refused(str(self.lane.refusals[-1]))
            else:
                self.driver.sent((end - len(samples)) / CARD_RATE_HZ, end / CARD_RATE_HZ)
                if kind == f.DISC:
                    # Keep the dial for the other end's closing identification.
                    self._release_at = end / CARD_RATE_HZ + 6

    def _tell(self):
        session = self.session
        while session.events:
            kind, *args = session.events[0]
            if kind == 'disconnected' and not session.connected and session.replying:
                return
            session.events.popleft()
            observer = self.modem and self.modem.observer
            if observer is None:
                continue
            if kind == 'id' and session.ended and args[0] == session.ended[0]:
                self._release_at = None
            elif kind == 'calling':
                observer.modem_pending()
            elif kind == 'connected':
                peer, leads = args
                self._peer_close = None
                self._chat = codecs.getincrementaldecoder('utf8')('replace')
                self.transfer, self.box = Transfer(), None
                calls = (peer.mine, peer.call) if leads else (peer.call, peer.mine)
                self._follow = self._service = None
                observer.modem_connected(*calls, width(session.narrow))
            elif kind == 'snr':
                observer.modem_snr(args[0])
            elif kind == 'queued':
                self.transfer.acknowledge(session.confirmed, self.now, session.ahead)
                observer.modem_buffer(args[0])
            elif kind == 'data':
                self._deliver(observer, session.stream, args[0])
            elif kind == 'stream' and args[0] in (messages.CHAT, messages.MAIL):
                self._deliver(observer, args[0], args[1])
            elif kind == 'saved':
                path, size = args
                self._display(observer, 'file', f'Saved {path} ({size} bytes)')
            elif kind in ('disconnected', 'failed'):
                self._say('link', args[0])
                if kind == 'disconnected':
                    self._peer_close = args[0] == 'disconnected by peer'
                    report_over(observer, args[0].startswith('disconnected'), session.lost)
                observer.modem_disconnected()
            elif kind == 'beacon':
                beacon, heard = args
                if report := self.modem.chat_beacon:
                    report(beacon.call, beacon.grid, int(width(heard.narrow)), heard.snr_db,
                           'BBS' if beacon.flags & 16 else '')
                else:
                    observer.modem_cqframe(beacon.call.partition('-')[0] + '-9', width(heard.narrow), heard.snr_db)
            elif kind == 'datagram':
                frame, content = args
                if frame.stream == 0 and frame.dst == 'CQ':
                    heard = session.last_datagram
                    observer.modem_cqframe(frame.src, width(heard.narrow), heard.snr_db)
                elif (frame.dst == 'ALL' and frame.stream == messages.CHAT
                      and (report := getattr(observer, 'modem_group', None))
                      and report(frame.src, content.encode(), session.last_datagram.snr_db)):
                    continue
                elif frame.stream in (messages.CONTACT, messages.CHAT):
                    if report := getattr(observer, 'modem_public', None):
                        report(frame.src, str(content))
            elif kind == 'warning':
                self._display(observer, 'warn', one_line(args[0]))

    def _deliver(self, observer, stream, data):
        session = self.session
        chat = _CHAT in session.caps
        in_mail = self._follow == messages.MAIL and self._service in ('mail', 'radiopost')
        if stream == messages.CHAT and (not chat or in_mail) and stream != session.stream:
            text = self._chat.decode(data)
            if text:
                self._display(observer, 'chat', one_line(text.rstrip('\r\n')))
            return
        if session.leads:
            if stream == messages.MAIL and session.stream == messages.CHAT:
                return
        else:
            self._follow = session.link.stream = session.stream = stream
        self.transfer.received += len(data)
        observer.modem_data_received(data)

    @staticmethod
    def _display(observer, way, text):
        if getattr(observer, 'modem_told', None):
            observer.modem_told(way, text)
        else:
            observer.modem_warning(text)


class Ohf2800Modem(AetherModem):
    chat_beacon = None
    widths = ('500', '2800')

    failure = None

    @property
    def sending(self):
        return self.runtime.keying or bool(self._session().datagrams)

    @property
    def native_chat(self):
        session = self._session()
        return session.connected and session.stream == messages.CHAT and _CHAT not in session.peer_caps

    def routed(self, service):
        with self.runtime._lock:
            session = self._session()
            self.runtime._service = service
            if session.connected and self.runtime._follow is None:
                mail = service in ('mail', 'radiopost')
                session.stream = session.link.stream = messages.MAIL if mail else messages.CHAT

    def mail_banner(self, data):
        with self.runtime._lock:
            session = self._session()
            if session.connected:
                session.write(data, messages.MAIL)

    def stop(self):
        with self.runtime._lock:
            if self.runtime.modem is self:
                session = self._session()
                session.calls = ()
                self.set_chat(False)
                self.cancel_frame()
                super().stop()

    def connect(self, src, dst, vias=None, *, scan_s=0):
        if vias:
            raise ValueError('OHF 2800 has no digipeaters')
        for call in (src, dst):
            f.address(call.upper())
            if f.group(call.upper()):
                raise ValueError('call a single station')
        super().connect(src, dst)

    def set_mycall(self, calls):
        calls = tuple(call.upper() for call in calls)
        for call in calls:
            f.address(call)
        with self.runtime._lock:
            self._session().calls = calls

    def set_bandwidth(self, bw):
        if str(bw) not in self.widths:
            raise ValueError('OHF 2800 takes 500 or 2800 Hz')
        with self.runtime._lock:
            session = self._session()
            session.answer_narrow = str(bw) == '500'
            session.default = session.answer_narrow, 1500.
            if not session.active:
                session.link.narrow = session.answer_narrow

    def set_chat(self, on):
        with self.runtime._lock:
            session = self._session()
            session.caps = (*CAPS, _CHAT) if on else CAPS
            session.default_stream = messages.CHAT if on else messages.MAIL
            if not session.active:
                session.link.stream = session.stream = session.default_stream

    def set_compression(self, mode):
        """The stations negotiate compression in the call and answer."""

    def _outbox(self):
        return self._session().link

    def clean_tx_buffer(self):
        with self.runtime._lock:
            session = self._session()
            left = session.queued
            if left:
                session.purge()
        self.observer.modem_clean_tx_buffer('OK' if left else 'BUFFEREMPTY')

    def _public(self):
        session = self._session()
        if session.active or not session.calls:
            raise ValueError('a public frame needs MYCALL and no contact')
        self.failure = None
        return session

    def send_cq(self, call, bw, force=False):
        with self.runtime._lock:
            session = self._public()
            narrow = bw == 500
            session.datagram(call, 'CQ', 0, f'CQFRAME {call} {500 if narrow else 2750}',
                             gear='N1' if narrow else 'G1', force=force)

    def broadcast(self, text):
        with self.runtime._lock:
            session = self._public()
            session.datagram(session.calls[0], 'CQ', messages.CONTACT, text)

    def send_beacon(self, text, force=False, *, narrow=None, bbs=False, grid=None):
        with self.runtime._lock:
            session = self._public()
            cfg = self.runtime.station.cfg
            dbm = round(30 + 10 * log10(cfg.declared_power_w)) if cfg.declared_power_w else 0
            self.runtime._count = (self.runtime._count + 1) % 256
            small = session.narrow if narrow is None else narrow
            flags = (0 if small else 64) | (16 if bbs else 0)
            session.beacon(Beacon(session.calls[0], self.runtime._count, flags, min(63, max(0, dbm)),
                                  grid or cfg.station.grid[:6]), narrow=small, force=force)

    def cancel_frame(self):
        with self.runtime._lock:
            if self.runtime.keying:
                return False
            self._session().datagrams.clear()
            return True


Runtime.modem_class = Ohf2800Modem
