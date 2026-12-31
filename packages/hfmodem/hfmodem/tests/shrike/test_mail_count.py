# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The bytes a PACTOR link says the peer has, against the bytes the peer has.

A mail exchange counts its messages by them, so they are the host's bytes: not
the escapes, announcements and fill the packets also carry.
"""
import random

import pytest

from hfmodem.shrike.arq import State
from hfmodem.shrike.ledger import PayloadLedger
from hfmodem.shrike.spec import Protocol
from hfmodem.station.mail import PactorLoopback
from hfmodem.tests.shrike.test_p2qso import _drain, _linked
from hfmodem.tests.shrike.test_qso import rx_of
from hfmodem.tests.shrike.test_staged_runtime import Pair
from hfmodem.winlink import B2FSession, MailExchange, compose
from hfmodem.winlink.screen import MailScreen

ESCAPED = bytes((0x1c, 0x1e, 0x1f, 0x1d, 0x41))      # what the link escapes, and a letter


def noise(size, seed):
    return bytes(random.Random(seed).choices(ESCAPED + bytes(range(256)), k=size))


class Count:
    """One end's count at each step: it never goes back, and never passes what the peer has."""

    def __init__(self, ledger, has):
        self.ledger, self.has, self.seen = ledger, has, [0]

    def look(self):
        reached = self.ledger.reached
        assert self.seen[-1] <= reached <= self.has()
        if reached > self.seen[-1]:
            self.seen.append(reached)


@pytest.mark.parametrize('level, protocol', [(1, Protocol.PACTOR1), (3, Protocol.PACTOR3), (4, Protocol.PACTOR4)])
def test_the_count_is_the_senders_bytes_across_changeovers(level, protocol):
    pair = Pair(level=level, **dict(delay=0, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
                if level == 4 else {})
    hosts = [s.ptc for s in pair.stations]
    pair.command(0, 'connect', hosts[1].mycall)
    pair.until(lambda: all(h.arq.state == State.CONNECTED for h in hosts))
    counts = [Count(hosts[i].arq.payload_ledger, lambda i=i: len(pair.received[1 - i])) for i in (0, 1)]

    def reach(i, total):
        def there():
            for count in counts:
                count.look()
            return counts[i].seen[-1] == total
        pair.until(there, seconds=240)
    first, answer, last = noise(400, 1), noise(200, 2), noise(120, 3)
    pair.command(0, 'data', first)
    reach(0, 400)
    pair.command(1, 'data', answer)
    pair.command(0, 'over')
    reach(1, 200)
    pair.command(0, 'data', last)
    pair.command(1, 'over')
    reach(0, 520)
    assert all(h.protocol == protocol for h in hosts)
    assert bytes(pair.received[1]) == first + last and bytes(pair.received[0]) == answer
    assert len(counts[0].seen) > 3
    assert hosts[0].arq.tx_acked_bytes > 520        # with the escapes


def test_the_count_is_the_senders_bytes_in_pactor_2():
    link = _linked()
    for host in (link.a, link.b):
        host.arq.cfg.speed_up_after = 1
    link.b.offer_pactor2 = True
    link.b._ruled_out.add(Protocol.PACTOR3)
    ends = [(link.b, link.a), (link.a, link.b)]
    before = {id(far): len(rx_of(far)) for _, far in ends}
    counts = [Count(near.arq.payload_ledger, lambda far=far: len(rx_of(far)) - before[id(far)]) for near, far in ends]
    exchange = link.exchange

    def counted(cycles):
        exchange(cycles)
        for count in counts:
            count.look()
    link.exchange = counted
    total = [0, 0]
    for n, size in enumerate((300, 200, 120)):
        near = ends[n % 2][0]
        near.arq.on_host_data(noise(size, n))
        near.arq.on_host_breakin()
        _drain(link, 60)
        total[n % 2] += size
        assert counts[n % 2].seen[-1] == total[n % 2]
    assert link.a.protocol is link.b.protocol is Protocol.PACTOR2
    assert len(counts[0].seen) > 3


def test_two_messages_each_way_count_to_their_sizes():
    def message(sender, to, n):
        return compose(sender, to, f'number {n}', noise(300, n), mid=f'TEST{n:08d}')

    class Mail(PactorLoopback):
        def attach(self, client):
            super().attach(client)
            arq = self.host.arq
            self.screen = MailScreen(client, lambda: arq.payload_ledger.reached, lambda: arq.keyed_bytes,
                                     display_confirmed=lambda: arq.payload_ledger.in_order)
    link = Mail('W9SSJ', 'N0CALL', rms_outbox=[message('N0CALL', 'W9SSJ', n) for n in (3, 4)])
    session = B2FSession('W9SSJ', target='N0CALL', outbox=[message('W9SSJ', 'N0CALL', n) for n in (1, 2)])
    report = MailExchange(session, link, max_steps=1500).run()
    assert session.done and not session.failure, report
    got = link.screen.meter.read()
    assert got.confirmed == link.screen.sent < link.host.arq.tx_acked_bytes
    assert [(m.confirmed, m.state) for m in got.outgoing] == [(m.size, 'delivered') for m in got.outgoing]
    assert [line.split('"')[0].strip() for line in link.screen.result()] == ['result: sent'] * 2 + ['result: received'] * 2


def test_bytes_a_changeover_left_unanswered_count_with_the_next_that_are():
    ledger = PayloadLedger()
    ledger.queue(b'body', b'body')
    ledger.hold()
    assert ledger.reached == 0
    ledger.queue(b'next', b'next')
    assert ledger.reached == 0
    ledger.settle(4)
    assert ledger.confirmed == 4 and ledger.reached == 8
    assert ledger.in_order == 0
    assert ledger.settle_held() == b'body'
    assert ledger.in_order == ledger.reached == ledger.confirmed == 8
