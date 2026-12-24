# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_ws8eoc_0524_1216 as w05
from hfmodem.tests.shrike.test_p4_late_answer_1215 import FS, n, read_word
from hfmodem.tests.shrike.test_p4_slot_api_1216 import ledger
from hfmodem.tests.shrike.test_p4_slotrc2_1216 import monitor_spans, timing, w05_body
from hfmodem.tests.shrike.test_p4turn import machine


@cache
def short(at):
    audio = w05.recording()[1]
    origin = at-n(.1)
    decoded = p4oracle.robust_at(audio[origin:at+n(.85)], FS, .1, -1.8696491688558086)
    return Observation(Kind.SHORT, FS, origin, decoded['first_chip'], at, .76,
        -1.8696491688558086, decoded['coherence'], header=decoded['p4_hdr'],
        value=decoded['p4_value'], walsh_peak=decoded['p4_walsh_peak'], placed=True)


def receiving(active):
    turn, queue = machine(role='irs', data='long', breakin='stock',
        answer_offset=.925, prekey_lead=.079, managed_application=True)
    turn._open_receive_epoch(6795085)
    if not active:
        turn._close_receive_epoch('local acquisition', preserve_source=True)
    turn.observe(RegisteredObservation(w05_body(6795085), Registered.NEW), now=6851991)
    turn.decide(6899485-turn.lead)
    turn.keyed()
    turn._next = Proposal(Kind.WORD, 7079513, word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    assert turn._receive_active is active
    return turn, queue


def take_short(turn, at, completed, *, admit=True):
    obs = short(at)
    head = replace(obs, provisional=True)
    previous = turn.last.stream_sample
    first = RegisteredObservation(head, Registered.NEW, responds_to=previous)
    whole = RegisteredObservation(obs, Registered.CONFIRMED, replaced=head, responds_to=previous)
    due = at+n(.925)
    turn.arm(due, now=completed-2000)
    fallback = turn.replace(due, [(first, completed-220)], now=completed-220,
                            publishable=lambda: True)
    answer = turn.replace(due, [(whole, completed)], now=completed, publishable=lambda: admit)
    return obs, fallback, answer


@pytest.mark.parametrize('active', [False, True])
def test_w05_slot_replacement_keeps_the_taken_v45_word_in_a_previously_opened_epoch(active):
    # Row 35b / rules 1-3, WS8EOC 12-16 05:24Z C75-77: v45/B
    # at 7095093/7155083 keeps V27; distinct v12/A at 7215105 takes X27.
    turn, queue = receiving(active)
    for at, completed, value, header, word in (
            (7095093, 7135529, 45, 'B', 'V27'),
            (7155083, 7195474, 45, 'B', 'V27'),
            (7215105, 7255535, 12, 'A', 'X27')):
        before = ledger(turn, queue)
        assert completed < at+n(.925)-2916
        obs, _, answer = take_short(turn, at, completed)
        assert (obs.value, obs.header) == (value, header)
        assert ledger(turn, queue) == before
        assert (answer.stream_sample, answer.word, answer.current_slot,
                answer.current_slot_accepted) == (at+n(.925), word, at, True)
        assert turn.keyed() == answer
    assert queue.tx_acked_bytes == 0 and turn.close_context is None


def test_w05_driver_keeps_the_robust_short_repeat_then_recovers_on_the_receiver_run():
    # Rows 33/35b/46, WS8EOC 05:24Z: the late fill restores the short
    # raster; v45/B repeats V27, v12/A takes X27, then V27×2 resumes v13.
    recorded, audio, _ = w05.recording()
    body = w05_body(6795085)
    run, initialize = onair._run_p4_link, P4Turn.__init__
    turns = []

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:n(156.8)]
        stream.pos = stream.wall = 6851991
        stream.key_notice, stream.tx_latency_n = 1476, timing(recorded).latency_samples
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = -2.02
        rx.note_emission(Emission(Kind.WORD, Role.IRS, 6839482, .244, word='V27'))
        rx.clock = Clock(Expect.PACKET, 6886322, .330, 1.25, -2.02)
        with rx.scoped_clock(Clock(Expect.WORD, 6795085, .325, 1.25, -2.02)):
            rx._emit(replace(read_word(audio, 6795085, -2.02), extent_s=.796), [])
            rx._emit(body, [])

        def seeded(turn, *args, **kwargs):
            initialize(turn, *args, **{**kwargs, 'managed_application': True,
                'wall_clock': lambda: stream.sample_now()/FS})
            turns.append(turn)
            turn._open_receive_epoch(6795085)
            turn._close_receive_epoch('local acquisition', preserve_source=True)
            turn._next = Proposal(Kind.WORD, 6839482, word='V27', state=State.IRS_ANSWER)
            turn.keyed()
            reg = RegisteredObservation(body, Registered.ENRICHED)
            turn.observe(reg, now=6851991)
            onair._p4_late_body_clock(turn, rx, reg)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    capture = OPERATOR_DATA/'captures'/w05.RECORD
    if not capture.exists():
        capture = w05.COPIED/w05.RECORD
    with patch.dict(flights.CAPTURES, {'slotrc3-w05': str(capture)}), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: monitor_spans(recorded)), \
            patch.object(onair, '_run_p4_link', suffix):
        probe = flights.replay('slotrc3-w05', queue=(), read_window=.004, read_partial=.003,
            p4_data='long', p4_breakin='stock', p4_answer_offset=.925,
            p4_long_answer_offset=3.425, tx_timing_plan=timing(recorded))
    keys = [e for e in probe.link_events if e['event'] == 'Keyed' and e['at'] >= 7130000]
    assert [(e['at'], e['kind'], e.get('word'), e.get('value'), e.get('header'))
            for e in keys] == [
        (7139493, Kind.WORD, 'V27', None, None),
        (7199483, Kind.WORD, 'V27', None, None),
        (7259505, Kind.WORD, 'X27', None, None),
        (7319505, Kind.WORD, 'X27', None, None),
        (7379505, Kind.SHORT, None, 13, 'A'),
        (7439505, Kind.SHORT, None, 13, 'B'),
        (7499505, Kind.SHORT, None, 13, 'A')]
    assert turns[0].outbox.arq.tx_acked_bytes == 0
    assert not [e for e in probe.link_events if e['event'] == 'slot-fault']


def test_w05_expired_replacement_retains_the_prepared_word():
    # Rules 1/34, WS8EOC 05:24Z's v45/B: an inadmissible local
    # publication retains the prepared word; no stock late-decoder tape.
    turn, queue = receiving(False)
    _, fallback, answer = take_short(turn, 7095093, 7135529, admit=False)
    assert answer is fallback and answer.word == 'X27'
    assert turn.keyed() == fallback
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('off_carrier', [False, True])
def test_w05_v27_receiver_run_recovers_the_sender_and_preserves_single_word_fallback(off_carrier):
    # Rows 2/3/46 / rule 5, WS8EOC 05:24Z C78-79: V27 at
    # 7303863/7363877 is a receiver run; no request/offer/counter precedes it.
    turn, queue = receiving(True)
    for at, completed in ((7095093, 7135529), (7155083, 7195474), (7215105, 7255535)):
        take_short(turn, at, completed)
        turn.keyed()
    audio = w05.recording()[1]
    for index, (at, completed, cfo) in enumerate(((7303863, 7317147, -3.36311387999518),
                                                (7363877, 7377194, -3.6737461021581788))):
        obs = read_word(audio, at, cfo)
        assert obs.word == 'V27'
        if off_carrier and index == 1:
            obs = replace(obs, cfo_hz=113.)
        due = 7319505+index*60000
        fallback = turn.arm(due, now=due-turn.lead)
        before = ledger(turn, queue)
        answer = turn.replace(due, [(RegisteredObservation(obs, Registered.NEW), completed)],
                              now=completed, publishable=lambda: True)
        assert ledger(turn, queue) == before
        # Row 46 / K5RAV 22:27Z: a late second V27 keeps this word;
        # receiver-run recovery owns the next slot under the bundle clock.
        assert answer == fallback
        assert answer.kind == Kind.WORD and answer.word == 'X27'
        assert answer.stream_sample == due
        turn.keyed()
    if not off_carrier:
        # Rows 2/18: unchanged captured V27 keeps the empty turn on v13;
        # the sender's own short raster remains 60000 samples throughout.
        for at, value, header in ((7423888, 13, 'A'), (7483875, 13, 'B'),
                                  (7543898, 13, 'A')):
            obs = read_word(audio, at, -3.4)
            assert obs.word == 'V27'
            due = turn.last.stream_sample+60000
            turn.arm(due, now=due-turn.lead)
            answer = turn.replace(due, [(RegisteredObservation(obs, Registered.NEW,
                responds_to=turn.last.stream_sample), at+n(.25))], now=at+n(.25),
                publishable=lambda: True)
            assert (answer.kind, answer.value, answer.header, answer.stream_sample) == (
                Kind.SHORT, value, header, due)
            turn.keyed()
    assert queue.tx_acked_bytes == 0 and turn.close_context is None
