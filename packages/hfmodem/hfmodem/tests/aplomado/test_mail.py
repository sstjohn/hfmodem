# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The station mail client sees only stream 5 and its contiguous acknowledgement count."""
from hfmodem.station.mail_call import MailCall
from hfmodem.winlink import B2FSession, compose

from .channel import Channel


def exchange(first, second):
    channel = Channel(snr=11)
    calls = [MailCall(end, session, 'test') for end, session in zip(channel.ends, (first, second))]
    channel.a.call('A1AA', 'B2BB')
    losses = iter(['lost', None, None, 'lost'])
    channel.impair = lambda i, tx: next(losses, None) if tx.frame.kind == 4 else None

    def done():
        for modem, call in zip(channel.ends, calls):
            while modem.events:
                kind, *args = modem.events.popleft()
                if kind == 'connected':
                    call.modem_connected('A1AA', 'B2BB', '2800')
                elif kind == 'data':
                    call.modem_data_received(args[0])
                elif kind == 'queued':
                    call.modem_buffer(args[0])
            if call.connected:
                call.client.poll()
                if isinstance(call.client.session, B2FSession):
                    call.client.session.wait_saved()
                assert call.confirmed() <= modem.confirmed
        return first.done and all(c._given and c.confirmed() == c._given for c in calls)

    channel.run(done)
    for call, peer in zip(calls, reversed(calls)):
        assert call.confirmed() == peer.client.delivered


def test_winlink():
    def endpoint(src, dst, role, mid):
        message = compose(src, dst, 'report', 'hello', mid=mid)
        return B2FSession(src, role=role, target=dst, outbox=[message])

    a = endpoint('A1AA', 'B2BB', 'calling', 'CALLER000001')
    b = endpoint('B2BB', 'A1AA', 'answering', 'ANSWER000001')
    exchange(a, b)
    assert a.sent_mids == ['CALLER000001']
    assert b.sent_mids == ['ANSWER000001']


def test_radiopost(tmp_path):
    from hfmodem.tests.radiopost.vectors import station, message
    from hfmodem.radiopost.session import Caller, Answerer

    now = 1794249600
    left = station(tmp_path, 'facundo', now=now, outgoing=('facundo-direct',))
    right = station(tmp_path, 'ana', now=now, outgoing=('ana-to-facundo',))
    try:
        a = Caller(left, 'N0CALL', clock=lambda: now)
        b = Answerer(right, 'N0CALL', clock=lambda: now)
        exchange(a, b)
        b.link_lost()
        assert not a.failure and not b.failure
        assert a.received == b.sent == [message('ana-to-facundo')]
        assert b.received == a.sent == [message('facundo-direct')]
    finally:
        left.close()
        right.close()


def test_several_writes_before_queue_report():
    channel = Channel()
    channel.connect()
    s = channel.a
    s.transmit(b'one')
    s.transmit(b'two')
    assert [e for e in s.events if e[0] == 'queued'] == [('queued', 6)]
    channel.run(lambda: s.confirmed == 6)
    s.transmit(b'undelivered')
    s.purge()
    assert s.confirmed == 6 and s.queued == 11
    s.abort()
    assert s.lost == 11
