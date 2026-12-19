# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4_climb_1215 import sf8
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, recording
from hfmodem.tests.shrike.test_p4_rx_ladder_1216 import GatewayTurn, P4Turn, receiver
from hfmodem.tests.shrike.test_p4turn import FS


@cache
def recorded_longs():
    probe, _, submitted = recording('ve3kpg-1545')
    rows = [row for row in probe['emissions'] if row.get('kind') == Kind.LONG
            and n(95) < row['audio_start'] < n(104)]
    assert len(rows) == 3
    fields = []
    for row in rows:
        at = row['output_enqueue_sample'] - 46
        obs = sf8(submitted[at-n(.1):at+n(3.4)], at-n(.1), at, 8000, 0.)
        assert (obs.frame.status.byte, obs.frame.data) == (
            row['status'], bytes.fromhex(row['payload']).ljust(141, b'\x1e'))
        fields.append(replace(obs, stream_sample=row['audio_start']))
    assert [obs.frame.status.byte for obs in fields] == [0x60, 0x61, 0x42]
    return tuple(fields)


def receiving(cls):
    *previous, offer = recorded_longs()
    turn = receiver(cls)
    turn._register = 'T27'
    rx = P4Receiver(FS, admitted=True)
    for obs, word in zip(previous, ('X27', 'T27'), strict=True):
        due = obs.stream_sample + n(3.425)
        turn.observe(rx.register(obs), now=due-turn.lead-1)
        answer = turn.decide(due-turn.lead)
        # Rows 33/39, VE3KPG 15:45Z c0/c1: the non-offers retain
        # their exact X27/T27 answers on their own long answer slots.
        assert answer.kind == Kind.WORD and answer.word == word
        assert answer.stream_sample == due and answer.current_slot_accepted
        turn.keyed()
    return turn, rx, offer


@pytest.mark.parametrize('cls', [P4Turn, GatewayTurn])
def test_checked_long_replacing_an_unchecked_short_owns_the_offer_phase(cls):
    # Rule 1 / row 43, VE3KPG-40 12-15 15:45Z c2 at 103.090896:
    # the checked offering long owns +3.425 and draws Y27 + body.
    # The unchecked classifier state has no stock tape; its frame/onset
    # and the preceding non-offer controls are the submitted flight fields.
    turn, rx, offer = receiving(cls)
    stale = turn.peer_phase
    guess = replace(offer, kind=Kind.NORMAL, frame=None, duration_s=.8,
                    sf8=False, speedlevel='5', form='normal-short')
    turn.observe(rx.register(guess), now=guess.stream_sample+n(.84))
    assert turn.peer_phase == stale
    reg = rx.register(offer)
    assert reg.outcome == Registered.CONTRADICTED and reg.replaced == guess
    due = offer.stream_sample + n(3.425)
    turn.observe(reg, now=due-turn.lead-1)
    phase = turn.peer_phase
    assert (phase.onset, phase.kind, phase.cycle, phase.generation) == (
        offer.stream_sample, Kind.LONG, n(3.75), turn._peer_generation)
    assert phase.identity == (Kind.LONG, offer.stream_sample,
                              offer.frame.status.byte, offer.frame.data)
    answer = turn.decide(due-turn.lead)
    assert turn._invited()
    assert answer.kind == Kind.BODY and answer.status == 0x40 and not answer.payload
    assert answer.stream_sample == due
    assert answer.state == State.IRS_BREAKIN
    assert answer.ack_identity == (offer.frame.status.byte, offer.frame.data)


@pytest.mark.parametrize('guard', ['unchecked', 'provisional', 'weak', 'unexpected',
                                  'expired', 'no-replacement', 'checked-replacement'])
def test_ineligible_or_conflicting_replacements_leave_the_checked_phase(guard):
    # Rule 1: the same VE3KPG c1 phase remains authoritative without
    # an eligible checked replacement of an unchecked classification.
    turn, _, offer = receiving(P4Turn)
    previous = turn.peer_phase
    guess = replace(offer, kind=Kind.NORMAL, frame=None, sf8=False)
    candidate = replace(offer, frame=None) if guard == 'unchecked' else offer
    if guard in ('provisional', 'weak', 'unexpected'):
        candidate = replace(candidate, **{guard: True})
    old = (None if guard == 'no-replacement' else
           replace(guess, frame=offer.frame) if guard == 'checked-replacement' else guess)
    reg = RegisteredObservation(candidate, Registered.EXPIRED if guard == 'expired'
                                else Registered.CONTRADICTED, replaced=old)
    turn._record_peer_phase(reg, offer.stream_sample+n(3.34))
    assert turn.peer_phase == previous
