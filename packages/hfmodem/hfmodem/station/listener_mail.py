# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import contextmanager, suppress

from hfmodem.core import identification
from hfmodem.core.session_transcript import one_line
from hfmodem.winlink import B2FSession, InboxStore, MailClient, MailScreen
from .listener import TYPED, Service

#: A host is given its next piece once it has room for two. Its own thread moves
#: a piece from one count to the other, so `room` may be one piece too high.
PIECE = 16384


class Feed:
    """What the session has for a link, given to the host as its queue drains.
    One turn may carry five whole messages, far more than any host will queue."""

    def __init__(self, link):
        self.link, self.waiting = link, bytearray()

    def write(self, data):
        self.waiting += data
        self.pump()

    def pump(self):
        while self.waiting and self.link.host.room() >= 2 * PIECE:
            self.link.write(self.waiting[:PIECE])
            del self.waiting[:PIECE]

    def clear(self):
        self.waiting.clear()
        self.link.host.clear()

    def drained(self):
        return not self.waiting and self.link.host.drained()


class MailAnswer:
    """The mail service: a Winlink peer-to-peer exchange with whoever calls for one.
    `held` is the station's HeldMail, where it keeps one."""

    def __init__(self, listener, *, client_sid, prepare, directory, grid='', held=None, say=None):
        self.listener, self.prepare, self.held = listener, prepare, held
        self.say = listener.warn if say is None else say
        self.directory = directory
        self.client_sid, self.grid = client_sid, grid
        self.exchanges = {}
        #: The session behind the opening lines of a greeting, for a caller who takes it up.
        self.introduced = {}
        self.service = listener.register(Service('mail', self.connected, self.released, self.poll,
                                                 introduce=self.introduce))

    def _session(self, link):
        outbox, finish = self.prepare(link.caller)
        # The mailbox is the station's, whichever of its calls was called.
        forward = [self.listener.mycall]
        if self.held is not None:
            store = self.held.visit(link.caller, self.directory)
            outbox = [*outbox, *store.outbox]
            forward += store.forward
        else:
            store = InboxStore([self.directory], save_to=self.directory)
        # The station listener announces the mail protocol before its mailbox.
        return B2FSession(link.called, role='answering', target=link.caller,
                          grid=self.grid, client_sid=self.client_sid, outbox=outbox,
                          greeting_sid_first=True, forward=forward, inbox_store=store), finish

    def introduce(self, link):
        """The SID and the calls we take mail for, without the prompt that ends a mail greeting."""
        if link.mode in TYPED:
            return b''
        try:
            session, finish = self._session(link)
        except Exception as error:
            # The other services still greet this caller.
            self._report(link, error)
            return b''
        self.introduced[link.mode] = link, session, finish
        return b''.join(line + b'\r' for line in session.start().split(b'\r')[:2])

    def _report(self, link, error):
        with suppress(Exception):
            self.listener.warn(f'{link.mode}: mail with {one_line(link.caller)} failed: {error!r}')

    def _screen(self, link, client):
        if not isinstance(client.session, B2FSession):
            return

        def reading(read):
            with suppress(Exception):
                return read() or 0
            return 0

        def confirmed():
            return reading(link.host.confirmed) - link.confirmed_at_start

        with suppress(Exception):
            # The link has carried what other services wrote, and of a shared greeting
            # the session counts lines that did not go out.
            offset = link.written - client.traffic.queued_total
            read = confirmed if link.confirmed_at_start is not None else None
            display_only = link.mode in ('aether', 'ion', 'mercury', 'data2g')
            return MailScreen(client, None if display_only else read,
                              lambda: reading(link.host.in_flight), ahead=lambda: reading(link.host.ahead),
                              clock=link.clock, stream=False, offset=offset,
                              display_confirmed=read if display_only else None)

    def _say(self, link, text):
        with suppress(Exception):
            self.say(f'{link.mode.upper()}: {one_line(text)}')

    def _show(self, link, screen, *, ending=False):
        if screen is None:
            return
        with suppress(Exception):
            for line in screen.changes(ending=ending):
                self._say(link, line)
            if ending:
                session = screen.client.session
                why = (f'mail failed: {one_line(session.failure)}' if session.failure else
                       'closed normally' if session.done else
                       'the link was lost' if link.closed else 'mail stopped')
                self._say(link, f'{link.caller}: {why}')

    @contextmanager
    def _contained(self, link, *, end=True):
        """Whatever goes wrong in one exchange ends that contact and nothing else.
        With `end` false the caller has another service, and keeps the link."""
        try:
            yield
        except Exception as error:
            self._report(link, error)
            for step in (lambda: self._finish(link.mode),
                         lambda: link.closed or not end or self.listener.end(link.mode)):
                try:
                    step()
                except Exception as error:
                    self._report(link, error)

    def connected(self, link):
        with self._contained(link):
            self._finish(link.mode)
            greeted, session, finish = self.introduced.pop(link.mode, (None, None, None))
            if greeted is not link:
                session, finish = self._session(link)
            # An introduction can lead to chat instead. Only this link chose mail.
            if hasattr(finish, 'started'):
                finish.started(link)
            feed = Feed(link)
            st = self.listener.station.cfg.station
            supported = link.mode in ('vara', 'pactor')
            if (supported and st.id_in_mail and isinstance(session, B2FSession)
                    and (counts := link.host.payload_counts) is not None):
                # A shared greeting has its own prompt. Align the byte counts at handoff.
                prefix = counts()[0] - session.traffic().queued_total
                session.identify_on_turns(identification.from_station(st).cw_call, since=link.up_at,
                                          interval=st.id_interval_s, clock=link.clock,
                                          confirmed=lambda: counts()[1] - prefix)
            client = MailClient(session, feed.write, feed.clear,
                                reminder_s=st.id_interval_s if supported and st.id_reminder else 0.,
                                say=lambda text, link=link: self._say(link, text))
            screen = self._screen(link, client)
            self.exchanges[link.mode] = link, client, finish, feed, screen
            if greeted is not link:
                client.link_up()
            else:
                client.connected()
            if screen is not None:
                self._say(link, f'{link.caller} connected for mail')

    def released(self, link):
        with self._contained(link, end=False):
            self._finish(link.mode)

    def _tick(self, link, session):
        pass

    def _finish(self, mode):
        exchange = self.exchanges.pop(mode, None)
        if exchange is not None:
            link, client, finish, _, screen = exchange
            self._show(link, screen, ending=True)   # waits for the last save, and the count can rise
            self._settle(client.session)
            finish(client.session)

    def _settle(self, session):
        if self.held is not None:
            session.inbox_store.settle(session)

    def poll(self):
        for link, client, _, feed, screen in tuple(self.exchanges.values()):
            with self._contained(link):
                self._exchange(link, client, feed, screen)
        if self.held is not None:
            self.held.poll()
            self._tell()

    def _exchange(self, link, client, feed, screen):
        if link.closed and not client.session.saves_finished:
            return
        if not link.closed:
            data = link.read()
            if data:
                client.on_link_data(data)
            self._tick(link, client.session)
            client.poll()
            feed.pump()
            self._settle(client.session)
        # PTC writes first enter PtcLink's queue, ahead of the modem host.
        if link.closed or client.done and feed.drained() and not (screen and screen.counting()):
            self._finish(link.mode)
            if not link.closed:
                self.listener.end(link.mode)
        else:
            self._show(link, screen)

    def _tell(self):
        while self.held.notices:
            notice = self.held.notices.popleft()
            with suppress(Exception):
                self.listener.warn(notice)

    def close(self):
        self.listener.unregister(self.service)
        for mode in tuple(self.exchanges):
            link = self.exchanges[mode][0]
            with self._contained(link):
                if not link.closed:
                    self.listener.end(mode)
                self._finish(mode)
        if self.held is not None:
            self.held.close()
            self._tell()
