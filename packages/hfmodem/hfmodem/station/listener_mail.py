# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hfmodem.contact.vchat import base_call, callsign
from hfmodem.winlink import B2FSession, InboxStore, MailClient
from .listener import Answer


def mail_call(mycall, configured='', override=''):
    return callsign(override or configured or base_call(mycall) + '-10')


class MailAnswer:
    def __init__(self, listener, *, mycall, client_sid, prepare, directory, mail_ssid='', grid=''):
        self.listener, self.prepare = listener, prepare
        self.mycall = mail_call(mycall, listener.config.mail_ssid, mail_ssid)
        self.directory = directory
        self.client_sid, self.grid = client_sid, grid
        self.exchanges = {}
        if self.mycall == base_call(mycall):
            listener.warn(f'mail and chat share {self.mycall}: '
                          'mail speaks first to a caller who stays silent')
        self.registration = listener.register(Answer(frozenset({self.mycall}),
            frozenset(listener.hosts), speaks_first=True, claims=lambda data: False),
            self.connected, poll=self.poll)

    def connected(self, link):
        self._finish(link.mode)
        outbox, finish = self.prepare(link.caller)
        # The station listener announces the mail protocol before its mailbox.
        session = B2FSession(self.mycall, role='answering', target=link.caller,
                            grid=self.grid, client_sid=self.client_sid, outbox=outbox,
                            greeting_sid_first=True,
                            inbox_store=InboxStore([self.directory], save_to=self.directory))
        client = MailClient(session, link.write, link.host.clear)
        self.exchanges[link.mode] = link, client, finish
        client.link_up()

    def _finish(self, mode):
        exchange = self.exchanges.pop(mode, None)
        if exchange is not None:
            _, client, finish = exchange
            finish(client.session)

    def poll(self):
        for mode, (link, client, _) in tuple(self.exchanges.items()):
            if link.closed and not client.session.saves_finished:
                continue
            if not link.closed:
                data = link.read()
                if data:
                    client.on_link_data(data)
                client.poll()
            # PTC writes first enter PtcLink's queue, ahead of the modem host.
            if link.closed or client.done and link.host.drained():
                self._finish(mode)
                if not link.closed:
                    link.host.command('D' if mode == 'pactor' else 'DISCONNECT')

    def close(self):
        self.listener.unregister(self.registration)
        for mode in tuple(self.exchanges):
            link, _, _ = self.exchanges[mode]
            if not link.closed:
                link.host.command('D' if mode == 'pactor' else 'DISCONNECT')
            self._finish(mode)
