# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A close begun in the peer's turn goes on while the peer can be keying over it.

K4MSU-80 12-24 05:56Z sent v45 every 1.25 s from 277.753. Our 0x20 went out at
278.678, 279.928 and 281.178, each under the next v45, and the link was dropped.
K4MSU then held V27 from 283.353, through our identification."""
import pytest

from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4_close_take_1219 import mail_done
from hfmodem.tests.shrike.test_p4turn import FS, machine, word


def n(seconds):
    return round(seconds*FS)


def receiving(heard=277.753):
    """Our V27 of 277.431, the peer's short behind it, and the mail at its end."""
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.03,
                      managed_application=True)
    turn._opening, turn._awaiting_peer_turn = False, True
    turn._next = Proposal(Kind.WORD, n(277.431), word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    mail_done(turn, n(277.45))
    obs = Observation(Kind.SHORT, FS, 0, n(heard), n(heard), .805, 0, .9, value=45, header='A', score=.99)
    turn.observe(RegisteredObservation(obs, Registered.NEW, None, None, turn.last.stream_sample))
    if turn.decide(n(278.648)) is None:
        turn.silence(n(278.648))
    close = turn.keyed()
    assert (close.kind, close.status, close.stream_sample) == (Kind.BODY, 0x20, n(278.678))
    return turn


def unanswered(turn):
    turn.silence(turn.last.stream_sample + n(1.22))
    return turn.keyed() if turn.state != State.DOWN else None


def test_the_close_goes_on_past_a_gateway_that_sends_over_it():
    turn = receiving()
    slots = [unanswered(turn).stream_sample/FS for _ in range(3)]
    assert slots == pytest.approx([279.928, 281.178, 282.428], abs=.001)
    turn.observe(word('V27', n(283.353), responds_to=turn.last.stream_sample))
    turn.silence(n(283.648))
    close = turn.keyed()
    assert (close.status, close.stream_sample) == (0x20, n(283.678))
    turn.observe(word('X27', n(284.603), responds_to=close.stream_sample))
    turn.silence(n(284.898))
    assert turn.keyed().value == 37


def test_eight_closes_are_the_most():
    turn = receiving()
    for _ in range(7):
        assert unanswered(turn).status == 0x20
    assert unanswered(turn) is None and turn.reason == 'close silence'
