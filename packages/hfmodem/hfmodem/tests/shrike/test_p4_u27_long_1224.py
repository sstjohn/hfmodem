# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""U27 behind our announcing short asks for the long it named.

VE3KPG-80 12-24 05:40Z granted our counter body of 584.354 with a V27 that
read .927 on its first 20 symbols and .816 whole, and answered v61 of 585.604
with U27 at 586.528. It then repeated U27 every 3.75 s from 590.279 to 676.53.
"""
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import LADDER_LOADED, Proposal, State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as slots
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_breakin_take_1224 import MAIL, Link
from hfmodem.tests.shrike.test_p4turn import FS, machine


def n(seconds):
    return round(seconds * FS)


def announced():
    """Our counter body granted by a V27 that read weak, and v61 on the air."""
    link = Link(Kind.BODY, 0x00, 28, state=State.IRS_BREAKIN, purpose='counter-body')
    turn = link.turn
    turn._first_data, turn._heard, turn.ladder = True, 'Y27', LADDER_LOADED
    head, whole = read(link, 'V27', turn.last.stream_sample + round(.925*FS), weak=True)
    head()
    rung = turn.keyed()
    whole()
    assert (rung.kind, rung.value) == (Kind.SHORT, 61)
    return link, rung


def read(link, name, at, *, weak=False):
    """The two reads of one word of the peer, to be observed in turn."""
    key = link.turn.last.stream_sample
    head = Observation(Kind.WORD, FS, 0, at, at, .24, 0., .51, word=name, score=.98, provisional=True)
    whole = replace(head, provisional=False, weak=weak)
    return (lambda: link.turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=key),
                                      now=at + round(.25*FS)),
            lambda: link.turn.observe(RegisteredObservation(whole, Registered.CONFIRMED, head,
                                                            responds_to=key), now=at + round(.31*FS)))


def u27(link, at, weak=False):
    for observe in read(link, 'U27', at, weak=weak):
        observe()


@pytest.mark.parametrize('weak', [False, True])
def test_u27_draws_the_long_behind_a_weak_grant(weak):
    link, rung = announced()
    u27(link, rung.stream_sample + round(.925*FS), weak=weak)
    long = link.turn.keyed()
    assert (long.kind, long.status & 3, long.stream_sample) == (
        Kind.LONG, 1, rung.stream_sample + round(1.25*FS))
    assert MAIL.startswith(long.payload) and len(long.payload) > 28 and link.owed == MAIL


@pytest.mark.parametrize('cycles', [1, 2, 20])
def test_u27_repeated_on_the_long_cadence_draws_the_long_while_we_receive(cycles):
    # 590.279 and 3.75 s on, V27 keyed at us since 590.605.
    link, rung = announced()
    turn = link.turn
    turn._requeue()
    turn._next = Proposal(Kind.WORD, rung.stream_sample + round((3.75*cycles + .001)*FS), word='V27',
                          state=State.IRS_ANSWER)
    turn.keyed()
    turn._data_packet = None
    u27(link, rung.stream_sample + round((.925 + 3.75*cycles)*FS))
    long = turn.keyed()
    assert (long.kind, long.status & 3) == (Kind.LONG, 1)
    assert long.stream_sample == rung.stream_sample + round((1.25 + 3.75*cycles)*FS)
    assert MAIL.startswith(long.payload) and link.owed == MAIL


def test_u27_off_the_long_cadence_draws_nothing_new():
    link, rung = announced()
    turn = link.turn
    turn._requeue()
    turn._next = Proposal(Kind.WORD, rung.stream_sample + round(1.25*FS), word='V27',
                          state=State.IRS_ANSWER)
    turn.keyed()
    u27(link, rung.stream_sample + round((.925 + 2.5)*FS))
    assert turn.state == State.IRS_ANSWER


@pytest.mark.parametrize('keyed', [False, True])
@pytest.mark.parametrize('name', ['V27', 'X27'])
def test_a_u27_the_whole_word_takes_back_loses_no_bytes(name, keyed):
    link, rung = announced()
    turn, at = link.turn, rung.stream_sample + round(.925*FS)
    read(link, 'U27', at)[0]()
    if keyed:
        assert turn.keyed().kind == Kind.LONG
    head = Observation(Kind.WORD, FS, 0, at, at, .24, 0., .51, word='U27', score=.98, provisional=True)
    turn.observe(RegisteredObservation(replace(head, provisional=False, word=name), Registered.CONTRADICTED,
                                       head, responds_to=rung.stream_sample), now=at + round(.31*FS))
    # A long on the air stands and goes again; one not yet keyed gives way to the shorts.
    kind = Kind.LONG if keyed else Kind.SHORT
    for _ in range(3):
        if turn._next is None:
            turn.silence(turn.last.stream_sample + round(1.2*FS))
        key = turn.keyed()
        assert key.kind == kind and link.owed == MAIL and MAIL.startswith(key.payload)


def test_a_packet_read_since_ends_the_announcement():
    link, rung = announced()
    turn = link.turn
    turn._requeue()
    turn._next = Proposal(Kind.WORD, rung.stream_sample + round(1.25*FS), word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    at = rung.stream_sample + round(2.4*FS)
    short = Observation(Kind.SHORT, FS, 0, at, at, .805, 0., .9, value=45, header='A', score=.99)
    turn.observe(RegisteredObservation(short, Registered.NEW))
    u27(link, rung.stream_sample + round((.925 + 3.75)*FS))
    assert turn.state == State.IRS_ANSWER


class Recorded:
    """The gateway's words from the recording, behind keys placed as flown."""

    def __init__(self, first, **state):
        self.audio = tape(slots.OPERATOR_DATA / 'captures' / slots.CAPTURES['ve3kpg-80-1224-0540'])
        self.mail = MAIL * 4
        self.turn, queue = machine(data='long', breakin='stock', answer_offset=.925, prekey_lead=.025)
        self.rx = P4Receiver(FS, admitted=True, breakin=True)
        self.rx.expected_words = {'X27', 'V27', 'U27', 'Y27', 'T27', 'Z27', 'W27'}
        queue.on_host_data(self.mail)
        turn = self.turn
        turn._opening = turn._opening_source = False
        for name, value in state.items():
            setattr(turn, name, value)
        turn._next = replace(first, payload=turn.outbox.transfer(len(first.payload)))
        self.key(first.kind)
        turn._data_packet = turn.last

    def key(self, kind):
        sent = self.turn.keyed()
        self.rx.note_emission(Emission(
            sent.kind, Role.IRS if sent.kind == Kind.WORD else Role.ISS, sent.stream_sample,
            {Kind.WORD: .24, Kind.LONG: 3.3}.get(sent.kind, .8)))
        assert sent.kind == kind
        return sent

    def hear(self, at, name, then):
        clock = Clock(Expect.WORD, n(at), .925, 1.25, 7.98)
        self.rx.clock = replace(clock)
        start, slot = n(at - .1), n(at + .325)
        heard = self.audio[start:n(at + .4)].copy()
        heard[slot - start:] = 0
        for reg in self.rx.read_partial(heard[:n(at + .262) - start], start, deadline=slot):
            assert reg.observation.word == name
            self.turn.observe(reg, now=n(at + .262))
        sent = self.key(then)
        self.rx.clock = clock
        for reg in self.rx.read_window(heard, start, whole=True):
            assert reg.observation.word == name
            self.turn.observe(reg, now=n(at + .4))
        return sent


@pytest.mark.slow
@pytest.mark.parametrize('received', [False, True])
def test_ve3kpg_0540_the_recorded_u27_draws_the_long(received):
    call = Recorded(Proposal(Kind.BODY, n(584.354), payload=bytes(28), status=0,
                             state=State.IRS_BREAKIN, purpose='counter-body'),
                    ladder=LADDER_LOADED, _heard='Y27', state=State.IRS_BREAKIN)
    assert call.hear(585.279, 'V27', Kind.SHORT).value == 61
    answered, due = 586.529, 586.854
    if received:
        call.turn._next = Proposal(Kind.WORD, n(589.355), word='V27', state=State.IRS_ANSWER)
        call.key(Kind.WORD)
        answered, due = 590.279, 590.604
    long = call.hear(answered, 'U27', Kind.LONG)
    assert long.stream_sample / FS == pytest.approx(due, abs=.002)
    assert long.status & 3 == 1 and call.mail.startswith(long.payload) and len(long.payload) > 28
