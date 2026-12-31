# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.winlink import B2FSession, MailClient, compose

from .test_session import Channel


def exchange(db, fading, caller, answer):
    air = Channel(db, fading)
    clients = [MailClient(mail, link.write, link.purge)
               for mail, link in zip((caller, answer), air.ends)]

    def done():
        for client, link in zip(clients, air.ends):
            while link.events:
                kind, *args = link.events.popleft()
                if kind == 'connected':
                    client.link_up()
                elif kind == 'data':
                    client.on_link_data(args[0])
                elif kind == 'disconnected':
                    pytest.fail(args[0])
            if client.linked:
                client.poll()
                if isinstance(client.session, B2FSession):
                    client.session.wait_saved()
        return caller.done and all(link.delivered and not link.queued for link in air.ends)

    air.run(done)
    assert [link.delivered for link in air.ends] == [client.delivered for client in reversed(clients)]
    air.close()


@pytest.mark.parametrize('db', [0, 6])
@pytest.mark.parametrize('fading', [False, True])
def test_winlink(db, fading):
    out = compose('A1AA', 'B2BB', 'Report', 'hello', mid='CALLER000001')
    back = compose('B2BB', 'A1AA', 'Reply', 'received', mid='ANSWER000001')
    a = B2FSession('A1AA', role='calling', target='B2BB', outbox=[out])
    b = B2FSession('B2BB', role='answering', target='A1AA', outbox=[back])
    exchange(db, fading, a, b)
    assert a.sent_mids == [out.mid] and b.sent_mids == [back.mid]
    assert [x.render() for x in a.inbox] == [back.render()]
    assert [x.render() for x in b.inbox] == [out.render()]


@pytest.mark.parametrize('db', [0, 6])
@pytest.mark.parametrize('fading', [False, True])
def test_radiopost(tmp_path, db, fading):
    from hfmodem.tests.radiopost.vectors import station, message
    from hfmodem.radiopost.session import Caller, Answerer

    now = 1794249600
    left = station(tmp_path, 'facundo', now=now, outgoing=('facundo-direct',))
    right = station(tmp_path, 'ana', now=now, outgoing=('ana-to-facundo',))
    try:
        a = Caller(left, 'N0CALL', clock=lambda: now)
        b = Answerer(right, 'N0CALL', clock=lambda: now)
        exchange(db, fading, a, b)
        b.link_lost()
        assert not a.failure and not b.failure
        assert a.received == b.sent == [message('ana-to-facundo')]
        assert b.received == a.sent == [message('facundo-direct')]
    finally:
        left.close()
        right.close()
