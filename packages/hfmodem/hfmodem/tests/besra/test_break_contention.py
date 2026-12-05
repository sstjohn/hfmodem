# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The IRS uses an ISS response slot for BREAK (ARDOP 2017 rules 3.3/3.4).

The hfinterop 500 Hz caller-B reverse cell queues Besra's reply at 6.280 s,
exactly when ardopcf starts IDLE (through 6.770 s). Host arrival is not a
transmit grant, even if the IRS heard IDLE earlier.
"""

import pytest

from hfmodem.besra.arq import session as S
from hfmodem.besra.host import protocol as P
from hfmodem.tests.besra.test_arq_session import Pair


@pytest.mark.parametrize('prior_idle', [False, True])
@pytest.mark.parametrize('offer_at', [6.280, 6.500, 6.770])
def test_reverse_cell_autobreak_waits_for_received_idle(prior_idle, offer_at):
    pair = Pair()
    pair.connect()
    irs = pair.responder
    if prior_idle:
        irs.on_receive(S.IDLE, b'', irs._session, True)
    pair.relay.q.clear()
    before = list(pair.relay.log)
    irs.tick(offer_at)
    irs.queue_data(b'reverse payload')
    assert pair.relay.log == before
    assert irs.state == P.ArdopState.IRS
    # Complete IDLE reception, after the peer unkeys, opens the response slot.
    irs.tick(7.020)
    assert pair.relay.log == before
    irs.on_receive(S.IDLE, b'', irs._session, True)
    assert pair.relay.log[-1] == ('K7ABC', S.BREAK)
    pair.pump()
    assert bytes(pair.obs_a.received) == b'reverse payload'
    assert irs.queued == 0


def test_autobreak_does_not_interrupt_data_or_spend_an_old_idle():
    pair = Pair()
    pair.connect()
    irs = pair.responder
    irs.on_receive(S.IDLE, b'', irs._session, True)
    pair.relay.q.clear()
    irs.queue_data(b'reply')
    irs.on_receive(S._type_of('4PSK.500.100.E'), b'peer still sending', irs._session, True)
    assert irs.state == P.ArdopState.IRS
    assert S._is_dataack(pair.relay.log[-1][1])
    assert S.BREAK not in [ft for _, ft in pair.relay.log]
    assert bytes(pair.obs_b.received) == b'peer still sending'


@pytest.mark.parametrize('purge', [False, True])
def test_idle_does_not_break_without_automatic_request(purge):
    pair = Pair()
    pair.connect()
    irs = pair.responder
    irs.autobreak = purge
    irs.queue_data(b'reply')
    if purge:
        irs.purge()
    irs.on_receive(S.IDLE, b'', irs._session, True)
    assert irs.state == P.ArdopState.IRS
    assert S.BREAK not in [ft for _, ft in pair.relay.log]


@pytest.mark.parametrize('ok', [False, True])
def test_manual_break_waits_for_unacked_data_response_slot(ok):
    pair = Pair()
    pair.connect()
    irs = pair.responder
    irs.autobreak = False
    ft = S._type_of('4PSK.500.100.E')
    irs.on_receive(ft, b'already delivered', irs._session, True)
    before = list(pair.relay.log)
    irs.request_break()
    assert pair.relay.log == before
    # A repeated ACKed frame must still be ACKed, never repurposed for BREAK.
    irs.on_receive(ft, b'already delivered', irs._session, ok)
    assert S._is_dataack(pair.relay.log[-1][1])
    irs.on_receive(ft ^ 1, b'not delivered yet', irs._session, ok)
    assert pair.relay.log[-1] == ('K7ABC', S.BREAK)
    assert irs.state == P.ArdopState.IRStoISS
    assert bytes(pair.obs_b.received) == b'already delivered'


def test_manual_break_can_answer_idle_with_autobreak_disabled():
    pair = Pair()
    pair.connect()
    irs = pair.responder
    irs.autobreak = False
    before = list(pair.relay.log)
    irs.request_break()
    assert pair.relay.log == before
    irs.on_receive(S.IDLE, b'', irs._session, True)
    assert pair.relay.log[-1] == ('K7ABC', S.BREAK)


def test_pending_manual_break_does_not_survive_reconnect():
    pair = Pair()
    pair.connect()
    pair.responder.request_break()
    pair.responder.abort()
    pair.caller.abort()
    pair.relay.q.clear()
    pair.connect()
    pair.caller.queue_data(b'new session')
    pair.pump()
    assert bytes(pair.obs_b.received) == b'new session'
    assert pair.responder.state == P.ArdopState.IRS
    assert S.BREAK not in [ft for _, ft in pair.relay.log]


def test_pending_manual_break_ignores_foreign_and_header_only_frames():
    pair = Pair()
    pair.connect()
    irs = pair.responder
    irs.request_break()
    ft = S._type_of('4PSK.500.100.E')
    irs.on_receive(ft, b'foreign', irs._session ^ 1, True)
    irs.on_receive(ft, b'', irs._session, False, header_only=True)
    assert irs.state == P.ArdopState.IRS
    assert S.BREAK not in [kind for _, kind in pair.relay.log]
    irs.on_receive(ft, b'peer', irs._session, True)
    assert pair.relay.log[-1] == ('K7ABC', S.BREAK)
