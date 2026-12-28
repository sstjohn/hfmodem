# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost mail, as a service of the station listener."""
from hfmodem.radiopost.identity import station_call
from hfmodem.core.progress import MailScreen
from hfmodem.radiopost.session import Answerer
from hfmodem.radiopost.wire import opens_session
from .listener import Service
from .listener_mail import MailAnswer


class RadioPostAnswer(MailAnswer):
    """The caller speaks first and hangs up (RP-3 §4), so this side waits."""

    def __init__(self, listener, store, *, finished=lambda link, session: None):
        self.listener, self.store, self.finished = listener, store, finished
        self.say = listener.warn
        if store.credential is None:
            raise ValueError('This station has no RadioPost credential yet.')
        # Each session signs for the call answered, which RP-0 §6.1 has to be able to write.
        station_call(listener.mycall)
        self.exchanges, self.introduced, self.held = {}, {}, None
        self.service = listener.register(Service('radiopost', self.connected, self.released, self.poll,
                                                 opened=opens_session))

    def connected(self, link):
        # Mail in these bytes may quote another service's opening lines.
        link.line = None
        super().connected(link)

    def _session(self, link):
        session = Answerer(self.store, link.called)

        def finish(session):
            session.link_lost()
            self.finished(link, session)
        return session, finish

    def _screen(self, link, client):
        before = link.written

        def confirmed():
            if link.confirmed_at_start is None:
                return 0
            return max(0, (link.host.confirmed() or 0) - link.confirmed_at_start - before)

        return MailScreen(client, confirmed, link.clock)

    def _tick(self, link, session):
        session.tick(sending=link.sending)
