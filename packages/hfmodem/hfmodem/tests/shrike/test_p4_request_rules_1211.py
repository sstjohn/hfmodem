# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""When a standing wish for the turn becomes the request.

On tape a request answers an offer or an idle rung (k0006 v13; mon
4128.498), and a requester that hears nothing asks again in its next slot
(k0003 1533.338, 1535.188). No tape has a request to a short announcing a
long: v48 and up draw U27, or X27 behind U27, and the sender goes on to its
long (DESIGN-NOTE 3d, 3f). K4MSU-80 12-11 04:26Z kept sending v60 and v52
under our requests, waiting for that word."""

import pytest

from hfmodem.shrike.p4turn import Kind, Proposal, State
from hfmodem.tests.shrike.test_p4_client_turn_1125 import STOCK
from hfmodem.tests.shrike.test_p4turn import machine

FS = 48000
OFFER = 100 * FS
SLOT = round(1.25 * FS)


def standing(last):
    m, _ = machine(role='irs', **STOCK)
    m.state = State.IRS_ANSWER
    m._offer_unanswered = OFFER
    m._register = 'X27'
    m.last = last
    return m


def request(at):
    return Proposal(Kind.BODY, at, status=0x40, state=State.IRS_BREAKIN)


def answer(m, at, **fields):
    m._next = Proposal(Kind.WORD, at, state=State.IRS_ANSWER, **{'word': m._register, **fields})
    return m._request_for_offer()


def is_request(p):
    return (p.kind, p.status, p.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)


@pytest.mark.parametrize('value', [48, 52, 60, 63])
def test_an_announcing_short_draws_its_word_under_a_standing_request(value):
    m = standing(request(OFFER + 2 * SLOT))
    m._peer_heard = OFFER + 3 * SLOT - FS // 4, True
    p = answer(m, OFFER + 4 * SLOT - FS // 4, word='U27', peer_control=value)
    assert (p.kind, p.word) == (Kind.WORD, 'U27')


@pytest.mark.parametrize('value', [13, 8, 2])
def test_an_idle_rung_draws_the_request(value):
    m = standing(Proposal(Kind.WORD, OFFER + SLOT, word='X27', state=State.IRS_ANSWER))
    m._peer_heard = OFFER + 2 * SLOT, True
    assert is_request(answer(m, OFFER + 3 * SLOT, peer_control=value))


def test_a_slot_with_nothing_newer_read_asks_once_per_offer():
    m = standing(Proposal(Kind.WORD, OFFER - SLOT, word='X27', state=State.IRS_ANSWER))
    m._peer_heard = OFFER, True
    assert is_request(answer(m, OFFER + SLOT, purpose='repeat-request'))
    m.last = m._emissions[OFFER + 2 * SLOT] = Proposal(Kind.WORD, OFFER + 2 * SLOT, word='X27',
                                                       state=State.IRS_ANSWER)
    p = answer(m, OFFER + 3 * SLOT, purpose='repeat-request')
    assert (p.kind, p.word) == (Kind.WORD, 'X27')
    assert m.hold_slot(OFFER + 3 * SLOT).word == 'X27'


def test_a_request_met_by_nothing_heard_asks_again():
    m = standing(request(OFFER + SLOT))
    m._peer_heard = OFFER, True
    assert is_request(answer(m, OFFER + 2 * SLOT, purpose='repeat-request'))
    assert is_request(m.hold_slot(OFFER + 2 * SLOT))


def test_a_sender_packet_heard_unread_behind_our_request_draws_the_word_before_it():
    m = standing(request(OFFER + SLOT))
    m._emissions[OFFER - SLOT] = Proposal(Kind.WORD, OFFER - SLOT, word='X27')
    m._peer_heard = OFFER + SLOT + round(.325 * FS), False
    p = answer(m, OFFER + 2 * SLOT, purpose='repeat-request')
    assert (p.kind, p.word) == (Kind.WORD, 'X27')
    assert m.hold_slot(OFFER + 2 * SLOT).word == 'X27'
