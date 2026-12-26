# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A gateway's error ends VARA mail in the states CLEANTXBUFFER refuses in."""
import types

import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq
from hfmodem.kestrel.vara.ledger import PayloadLedger
from hfmodem.station.mail import VaraLoopback
from hfmodem.tests.kestrel.test_mail import kc
from hfmodem.winlink import compose

ERROR = '*** Error check failed on receiving B2 message. [Received data stream not a correct format] -'


class Contact:
    """`mail_session` on the loopback, one burst of audio at a time."""

    rig, receiving = None, False

    def __init__(self, monkeypatch, tmp_path):
        text = np.random.default_rng(3).integers(0, 256, 1500, np.uint8).tobytes()
        message = tmp_path / 'MAIL0229.b2f'
        message.write_bytes(compose('W9SSJ', 'K7ABC', 'mail', text, mid='MAIL02290229').render())
        self.link = VaraLoopback('W9SSJ', 'K7ABC')
        self.hs, self.peer, self.now = self.link.hs, self.link.peer, 100.
        monkeypatch.setattr(kc.time, 'time', lambda: self.now)
        monkeypatch.setattr(kc.time, 'monotonic', lambda: self.now)
        self.mail, self.session = kc.attach_mail(types.SimpleNamespace(
            mail_send=[str(message)], mail_fetch=False, mail_to='', mail_subject='',
            mail_password='', mail_sid='', mycall='W9SSJ', gateway='K7ABC'), self.hs, self.link.io)
        self.peer.hs.listen(True)
        self.hs.originate('K7ABC', 'W9SSJ')
        self.link._pump(rounds=4)
        assert self.link.connected

    def next_rx_burst(self, timeout, hs=None):
        self.now += min(timeout, .1)
        if self.link._to_peer:
            self.peer.on_air(self.link._to_peer.pop(0))
        return self.link._to_station.pop(0) if self.link._to_station else None


def data_over(samples):
    return len(samples) >= vara_arq._DATA_OVER_MIN


@pytest.mark.parametrize('withdraws', [True, False])
def test_a_refused_message_is_not_keyed_into_the_turn_we_asked_for(monkeypatch, tmp_path, withdraws):
    """Our acknowledgement of FS Y and our first turn request are lost; the
    error comes, and the gateway then grants the turn we ask for."""
    contact = Contact(monkeypatch, tmp_path)
    if not withdraws:       # the queue CLEANTXBUFFER leaves is what goes out
        contact.mail._withdraw = None
    heard, lost, after = contact.peer.on_air, [], []

    def on_air(samples):
        if not contact.session.sent_mids:
            return heard(samples)
        if len(lost) == 2:
            after.append(data_over(samples))
            return heard(samples)
        lost.append(samples)
        if len(lost) == 2:
            contact.peer._await_ack = False
            contact.peer._release_turn = contact.peer._answer       # the grant
            contact.peer.send(ERROR.encode())
            contact.peer._next_over()

    contact.peer.on_air = on_air
    assert not kc.mail_session(contact.hs, contact, contact.mail, timeout=120)
    assert contact.session.remote_refusal.startswith(ERROR)
    assert bool(sum(after)) is not withdraws
    if withdraws:
        assert not contact.hs.data_pending
        assert kc.disconnect_session(contact.hs, contact)


def test_the_over_on_the_air_keeps_its_answer(monkeypatch, tmp_path):
    contact = Contact(monkeypatch, tmp_path)
    heard, after = contact.peer.on_air, []

    def on_air(samples):
        if contact.session.sent_mids and data_over(samples):
            after.append(samples)
            if len(after) == 2:
                assert contact.hs.clean_tx_buffer() == 'FAILED '
                contact.hs.withdraw_tx_buffer()
                assert contact.hs.data_pending and not contact.hs._txq
        return heard(samples)

    contact.peer.on_air = on_air
    kc.mail_session(contact.hs, contact, contact.mail, timeout=30)
    assert len(after) == 2 and not contact.hs.data_pending
    ledger = contact.hs.payload_ledger
    assert not ledger.pending and ledger.discarded and not ledger.wire_pending
    assert contact.link.connected


def test_the_ledger_keeps_the_over_that_waits_for_its_answer():
    ledger = PayloadLedger()
    ledger.queue(b'a' * 30, b'a' * 30)
    ledger.queue(b'b' * 30, b'b' * 30)
    ledger.settle(5)
    ledger.withdraw(20)
    assert (ledger.pending, ledger.wire_pending, ledger.unconfirmed) == (20, 20, b'a' * 20)
    assert ledger.evidence().discarded == ((25, 60),)
    assert ledger.settle(20) == b'a' * 20
    assert not ledger.pending and ledger.evidence().acknowledged == ((0, 25),)
