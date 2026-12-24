# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import compress
from hfmodem.shrike.p4turn import Kind, P4Turn
from hfmodem.tests.shrike import test_p4_roles_1215 as roles
from hfmodem.tests.shrike.test_p4_slot_api_1216 import body_sender, ledger
from hfmodem.tests.shrike.test_p4turn import machine


@pytest.mark.parametrize('admitted', [True, False])
def test_row13_a1_recorded_ack_settles_only_the_live_keyed_loan(monkeypatch, admitted):
    # Row 13 / rule 3, WS8EOC 12-15 15:29Z's submitted login BODY and X27:
    # 31 bytes settle once. Local lender hooks have no stock tape.
    turn, queue, reg = body_sender()
    calls = []
    settle = queue.settle_bytes

    def settled(field):
        calls.append(field)
        settle(field)

    monkeypatch.setattr(queue, 'settle_bytes', settled)
    fallback = turn.arm(60000)
    before = ledger(turn, queue)
    selected = turn.replace(60000, [(reg, 56928)], now=56928,
                            publishable=lambda: admitted)
    assert calls == [] and ledger(turn, queue) == before
    assert selected.kind == ('normal' if admitted else 'body')
    assert (selected is fallback) == (not admitted)
    turn.keyed()
    assert calls == [fallback.payload]
    assert len(calls[0]) == queue.tx_acked_bytes == 31
    assert queue._p4_lent == turn.outbox.inflight == b''
    assert queue._buffer_raw == len(queue._outbuf) == 0


def test_rule1_a1_one_physical_key_notifies_the_driver_once(monkeypatch):
    # Rule 1 / row 13, A1's recorded BODY/X27: publication and ordinary
    # keys each notify once; no stock tape covers local notification hooks.
    turn, queue, reg = body_sender()
    notices = []
    keyed = P4Turn.keyed

    def notified(machine, at=None):
        proposal = keyed(machine, at)
        notices.append(proposal)
        return proposal

    monkeypatch.setattr(P4Turn, 'keyed', notified)
    turn.arm(60000)
    selected = turn.replace(60000, [(reg, 56928)], now=56928,
                            publishable=lambda: True)
    assert turn.keyed() == selected
    assert notices == [selected] and queue.tx_acked_bytes == 31
    next_slot = 120000
    turn.silence(next_slot-turn.lead)
    ordinary = turn.decide(next_slot-turn.lead)
    assert turn.keyed() == ordinary
    assert notices == [selected, ordinary] and queue.tx_acked_bytes == 31


def test_rule1_a1_publication_does_not_notify_physical_admission(monkeypatch):
    # Rule 1, A1's captured BODY/X27: selecting the normal is reversible;
    # local admission hooks have no stock tape.
    turn, queue, reg = body_sender()
    gates = []
    can_key = P4Turn.can_key

    def admitted(machine, proposal):
        gates.append((machine, proposal))
        return can_key(machine, proposal)

    monkeypatch.setattr(P4Turn, 'can_key', admitted)
    turn.arm(60000)
    selected = turn.replace(60000, [(reg, 56928)], now=56928,
                            publishable=lambda: True)
    assert gates == [] and queue.tx_acked_bytes == 0
    assert turn.can_key(selected)
    assert gates == [(turn, selected)]
    turn.keyed()
    assert queue.tx_acked_bytes == 31
    turn.silence(120000-turn.lead)
    ordinary = turn.decide(120000-turn.lead)
    assert turn.can_key(ordinary)
    assert gates == [(turn, selected), (turn, ordinary)]


@pytest.mark.parametrize('read_ack', [False, True])
def test_row14_a1_unread_body_fallback_preserves_its_exact_source_loan(monkeypatch, read_ack):
    # Rows 13-14 / rule 7, A1 15:29Z's submitted source and X27: an
    # available X27 advances bytes; the unread short is local policy without stock
    # tape, and v61 opens a queue this long (k0003 1490.237).
    _, _, reg = body_sender()
    source = roles.source('1529')
    wire = compress.transparent(source)
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925,
                          prekey_lead=.074, managed_application=True)
    queue.on_host_data(source)
    turn._data(0, kind=Kind.BODY)
    first = turn.keyed()
    assert first.payload == wire[:31]
    calls = []

    def watched(name):
        method = getattr(queue, name)

        def call(field):
            calls.append((name, field))
            return method(field)

        return call

    for name in ('lend_bytes', 'settle_bytes', 'return_bytes'):
        monkeypatch.setattr(queue, name, watched(name))
    fallback = turn.arm(60000)
    assert (fallback.kind, fallback.value, fallback.header) == (Kind.SHORT, 61, 'A')
    before = ledger(turn, queue)
    selected = (turn.replace(60000, [(reg, 56928)], now=56928, publishable=lambda: True)
                if read_ack else fallback)
    assert ledger(turn, queue) == before and calls == []
    assert queue._p4_lent == turn.outbox.inflight == wire[:31]
    turn.keyed()
    if read_ack:
        assert calls == [('settle_bytes', wire[:31]), ('lend_bytes', 40)]
        assert (selected.kind, selected.status, selected.payload) == (
            Kind.NORMAL, 1, wire[31:71])
        assert queue.tx_acked_bytes == 31
        assert queue._p4_lent == turn.outbox.inflight == wire[31:71]
        assert bytes(queue._outbuf) == wire[71:]
    else:
        assert calls == [('return_bytes', wire[:31])]
        assert selected is fallback and queue.tx_acked_bytes == 0
        assert queue._p4_lent == turn.outbox.inflight == b''
        assert bytes(queue._outbuf) == wire
    assert queue._buffer_raw == len(queue._outbuf)+len(queue._p4_lent) == (
        len(wire)-(31 if read_ack else 0))
