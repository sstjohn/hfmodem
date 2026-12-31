# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost mail, as a service of the station listener."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from hfmodem.radiopost.identity import SEND, same_address, station_call
from hfmodem.core.progress import MailScreen
from hfmodem.mailroom.doors import Answerer
from hfmodem.radiopost.session import Answerer as SessionAnswerer
from hfmodem.radiopost.wire import opens_session
from .listener import Service, TYPED
from .listener_mail import Feed, MailAnswer


class RadioPostAnswer(MailAnswer):
    """The caller speaks first and hangs up (RP-3 §4), so this side waits."""

    def __init__(self, listener, store, *, gateway=None, maintenance=None, direct=None,
                 finished=lambda link, session: None):
        self.listener, self.store, self.finished = listener, store, finished
        self.say = listener.warn
        if store.credential is None:
            raise ValueError('This station has no RadioPost credential yet.')
        # Each session signs for the call answered, which RP-0 §6.1 has to be able to write.
        station_call(listener.mycall)
        self.exchanges, self.locks, self.held = {}, {}, None
        self.gateway, self.maintenance = gateway, maintenance
        self.personal = direct if gateway else store
        self.worker = None
        if gateway:
            self.call = store.credential.operator
            if listener.table.get(self.call) not in ('sense', 'radiopost'):
                raise ValueError(f'{self.call} is not a RadioPost call in [listener.services].')
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='RadioPost')
        self.service = listener.register(Service(
            'radiopost', self.connected, self.released, self.poll,
            opened=partial(opens_session, applications=bool(gateway)),
            busy=lambda: bool(self.exchanges),
            answers=lambda mode: not gateway or mode not in TYPED,
            accepts_call=lambda call: self.personal is not None or call == self.call))
        if maintenance:
            self._status()
            maintenance.thread.start()

    def waiting_calls(self):
        yield from self.store.waiting_calls()
        if self.maintenance:
            operator = self.maintenance.operator
            account = operator.credential
            if (account and account.flags & SEND and account.expires > operator.clock()
                    and same_address(account.address, self.store.credential.address)):
                yield from operator.waiting_calls()

    def connected(self, link):
        # Mail in these bytes may quote another service's opening lines.
        link.line = None
        with self._contained(link):
            if link.greeted:
                link.host.clear()
            super().connected(link)

    def _report(self, link, error):
        if self.gateway:
            self.listener.warn(f'{link.mode}: RadioPost session failed ({type(error).__name__})')
        else:
            super()._report(link, error)

    def _session(self, link):
        if self.gateway and (link.called == self.call or not self.personal):
            session = self.gateway(link.called)
        else:
            session = Answerer(self.personal, link.called)
        if self.worker:
            session = Background(session, self.worker)

        def ended(session):
            self._report_end(link, session)
            self.finished(link, session)

        def finish(session):
            if self.worker:
                self.worker.submit(session.finish, ended)
            else:
                session.link_lost()
                ended(session)
        return session, finish

    def _feed(self, link, session):
        if self.gateway and link.called == self.call:
            return GatewayFeed(link, session)
        return super()._feed(link, session)

    def _screen(self, link, client):
        before = 0 if link.greeted else link.written

        def confirmed():
            if link.confirmed_at_start is None:
                return 0
            return max(0, (link.host.confirmed() or 0) - link.confirmed_at_start - before)

        return MailScreen(client, confirmed, link.clock)

    def _tick(self, link, session):
        session.tick(sending=link.sending)

    def poll(self):
        super().poll()
        if self.maintenance:
            self._status()

    def _status(self):
        listener = self.listener
        if listener.incoming or listener.station.arbiter.contact_protocol:
            self.maintenance.update('session', self.maintenance.state[1])
            return
        channels = []
        for mode in listener.hosts:
            if (mode in TYPED or not listener.dial_hz or not listener._armed.get(mode)
                    or self.call not in listener._armed_calls.get(mode, ())):
                continue
            cap = listener.caps.get(mode)
            if not cap:
                continue
            width = ({1: 200, 2: 500, 3: 2500, 4: 2500}[cap] if mode == 'pactor' else
                     int(str(cap).removeprefix('BW').removesuffix('MAX').removesuffix('FORCED')))
            if mode == 'vara' and listener.config.answer_bw is not None:
                width = listener.vara_answer_max
            modem = {'vara': 'vara-hf', 'packet': 'ax25'}.get(mode, mode)
            channels.append(dict(dial_hz=listener.dial_hz, modem=modem, mode='USB', bandwidth_hz=width))
        self.maintenance.update('listening' if channels else 'stopped', channels)

    def close(self):
        try:
            super().close()
        finally:
            if self.worker:
                self.worker.shutdown()
            if self.maintenance:
                self.maintenance.close()


class GatewayFeed(Feed):
    """Hand off one whole frame at a time so a cutoff leaves a resumable prefix."""

    def __init__(self, link, session):
        super().__init__(link)
        self.session = session

    def write(self, data):
        if not self.session.expired:
            self.waiting += data

    def pump(self):
        if self.session.expired:
            self.waiting.clear()
        elif self.waiting and not self.link.sending:
            size = 2 + int.from_bytes(self.waiting[:2], 'big')
            if self.link.host.room() >= 2 * size:
                self.link.write(self.waiting[:size])
                del self.waiting[:size]


class Background:
    def __init__(self, session, worker):
        self.session, self.worker = session, worker
        self.pending, self.buffer = None, bytearray()

    def __getattr__(self, name):
        return getattr(self.session, name)

    def start(self):
        if isinstance(self.session, SessionAnswerer):
            return self.session.start()
        self.pending = self.worker.submit(self.session.start)
        return b''

    @property
    def done(self):
        return self.session.done or getattr(self.session, 'expired', False)

    @property
    def turn_due(self):
        return self.pending is not None and self.pending.done()

    def feed(self, data):
        self.buffer += data
        if len(self.buffer) > 4 << 20:
            raise ValueError('RadioPost receive buffer full')
        if self.pending and not self.turn_due:
            return b''
        out = self.pending.result() if self.pending else b''
        self.pending = None
        if self.buffer:
            self.pending = self.worker.submit(self.session.feed, bytes(self.buffer))
            self.buffer.clear()
        return out

    def tick(self, *, sending=False):
        if self.pending is None:
            self.session.tick(sending=sending)

    def finish(self, finished):
        try:
            if getattr(self.session, 'expired', False):
                self.session.tick()
            if self.buffer:
                self.session.feed(bytes(self.buffer))
        finally:
            self.session.link_lost()
            finished(self.session)
