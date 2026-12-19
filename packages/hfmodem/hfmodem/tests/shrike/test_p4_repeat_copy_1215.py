# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike import test_p4_late_answer_1215 as late
from hfmodem.tests.shrike.test_p4turn import machine

FS, n = late.FS, late.n
RECORD = 'onair-20261215T222548523733Z-b939b66e-2c13-4ba5-a2ca-3a9eea60fe8b'


@cache
def recording():
    with patch.dict(late.CAPTURES, {'k4msu-2225': RECORD}):
        return late.recording('k4msu-2225')


@cache
def bodies():
    probe, audio, submitted = recording()
    packets = []
    for row in probe['heard']:
        if row['kind'] != Kind.BODY or not row.get('crc_ok'):
            continue
        at = row['onset_sample']
        rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=row['cfo_hz'])
        rx.enable_hold()
        rx.clock = Clock(Expect.PACKET, at, .925, 1.25, row['cfo_hz'])
        records = rx.read_window(audio[at-n(.15):at+n(1.04)], at-n(.15),
                                 whole=True, reacquire=True)
        packet = next(r for r in records if r.observation.kind == Kind.BODY
                      and r.observation.frame is not None)
        assert abs(packet.observation.stream_sample-at) < n(.003)
        assert packet.observation.frame.status.byte == row['status'] == 0
        assert packet.observation.frame.data == bytes.fromhex(row['data'])
        packet = replace(packet, observation=replace(packet.observation, stream_sample=at))
        packets.append((packet, row['received_at_sample']))
    assert len(packets) == 2
    assert packets[0][0].observation.frame.data == packets[1][0].observation.frame.data
    sent = [e for e in probe['emissions'] if e.get('kind') == Kind.WORD][:3]
    assert [late.read_word(submitted, e['output_enqueue_sample'], 0.).word
            for e in sent] == ['V27', 'X27', 'V27']
    return packets


def opening():
    probe, _, _ = recording()
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    first = bodies()[0][0].observation
    turn._open_receive_epoch(first.stream_sample-n(1.25))
    seed = next(e for e in probe['emissions'] if e.get('kind') == Kind.WORD)
    turn._next = Proposal(Kind.WORD, seed['audio_start'], word='V27', state=State.IRS_ANSWER,
                          purpose='repeat-request', current_slot_accepted=False)
    turn.keyed()
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    packet, available = bodies()[0]
    turn.observe(packet, now=available)
    answer = turn.decide(1112973-turn.lead)
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
    # this is our K4MSU 22:25Z flown-path replay. The first body decoded
    # too late; no copy in this later slot has been read before its key.
    assert (answer.stream_sample, answer.word, answer.accepted_target) == (
        1112973, 'V27', None)
    assert answer.ack_identity is None
    assert not answer.current_slot_accepted
    turn.keyed()
    return turn, queue, delivered


@pytest.mark.parametrize('path', ['decide', 'held', 'rolled'])
def test_rule3_late_repeat_c0_cannot_take_the_unread_c1_at_2444(path):
    probe, audio, _ = recording()
    turn, queue, delivered = opening()
    repeat, available = bodies()[1]
    assert available > turn.last.stream_sample
    turn.observe(repeat, now=available)
    assert turn._read_unacknowledged()
    rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=repeat.observation.cfo_hz)
    rx.enable_hold()
    rx.acked_counter = 0
    previous = 'V27'
    rows = [h for h in probe['heard'] if h['kind'] == Kind.NORMAL and not h['provisional']]
    assert len(rows) == 47
    for i, row in enumerate(rows):
        at = row['onset_sample']
        rx.clock = Clock(Expect.PACKET, at, .925, 1.25, row['cfo_hz'])
        records = rx.read_window(audio[at-n(.15):at+n(1.04)], at-n(.15),
                                 whole=True, reacquire=True)
        assert not any(r.observation.frame is not None for r in records)
        for registered in records:
            turn.observe(registered, now=row['received_at_sample'])
        due = next(e['audio_start'] for e in probe['emissions']
                   if abs(e['audio_start']-at-n(.925)) < n(.003))
        if path == 'held':
            answer = turn.held_answer(due)
        elif path == 'rolled':
            answer = turn.hold_slot(due)
        else:
            answer = turn.decide(due-turn.lead)
            if answer is None:
                answer = turn.held_answer(due)
        # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
        # neither the unread c1 nor the late old c0 authorizes a new take;
        # our actual keyed word after the cancelled opening take is V27.
        assert answer.word == previous == 'V27', (i, at, answer)
        assert answer.ack_identity is None and not answer.current_slot_accepted
        if i == 0:
            assert due == 1172983
        assert answer.accepted_target != at
        turn._next = answer
        turn.keyed()
        rx.note_emission(Emission(Kind.WORD, Role.IRS, due, .244, word=answer.word,
            current_slot=at, current_slot_accepted=False, accepted_target=answer.accepted_target))
    assert delivered == [b'RMS Trimode 1.4.4.0 Welcome to ']
    assert queue.tx_acked_bytes == 0 and turn.acked_counter is None


@pytest.mark.parametrize('late_read', [False, True])
def test_row33_a_distinct_recorded_c1_still_owes_its_taking_word(late_read):
    turn, queue, delivered = opening()
    repeat, available = bodies()[1]
    turn.observe(repeat, now=available)
    assert turn._read_unacknowledged()
    # Rows 13/33: VE3KPG 15:32Z supplies a checked c1; K4MSU's c1 is unread.
    packet = late.normal()
    obs = packet.observation
    assert obs.frame.status.counter == 1
    due = obs.stream_sample+n(.925)
    turn.observe(packet, now=due+n(.1) if late_read else due-turn.lead-1)
    assert turn._read_unacknowledged()
    if late_read:
        due += n(1.25)
        answer = turn.held_answer(due)
    else:
        answer = turn.decide(due-turn.lead)
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
    # this crossed-flight semantic fixture has not keyed a c0 take. A checked
    # current c1 earns X27; its unobserved later slot instead keeps V27.
    expected = 'V27' if late_read else 'X27'
    assert answer.word == expected
    assert answer.ack_identity == (None if late_read else (obs.frame.status.byte, obs.frame.data))
    turn._next = answer
    turn.keyed()
    assert bool(turn._read_unacknowledged()) == late_read
    assert turn.hold_slot(due+n(1.25)).word == expected
    assert len(delivered) == 2 and queue.tx_acked_bytes == 0
