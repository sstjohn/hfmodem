# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4_late_answer_1215 import (
    FS, n, receiver_turn, recording, shorts,
)
from hfmodem.tests.shrike.test_p4turn import machine


@cache
def peer_long(at):
    probe, audio, _ = recording('ve3kpg-1532')
    row = next(h for h in probe['heard'] if h['kind'] == Kind.LONG
               and not h['provisional'] and abs(h['onset_sample'] - n(at)) < n(.003))
    onset = row['onset_sample']
    rx = P4Receiver(FS, admitted=True, chirp=True)
    rx.expected = True
    rx.clock = Clock(Expect.PACKET, onset, .325, 3.75, row['cfo_hz'])
    rows = rx.read_window(audio[onset - n(.1):onset + n(3.45)], onset - n(.1),
                          whole=True, reacquire=False)
    packet = next(r for r in rows if r.observation.kind == Kind.LONG
                  and r.observation.frame is not None)
    assert packet.observation.frame.status.byte == row['status']
    assert packet.observation.frame.data == bytes.fromhex(row['data'])
    return packet


@pytest.mark.parametrize('keyed', [False, True])
def test_row43_request_keys_spend_only_the_read_they_actually_answer(keyed):
    packet = peer_long(95.314521)
    obs = packet.observation
    turn, queue = machine(role='irs', data='body', breakin='y27', answer_offset=.925,
                           long_answer_offset=3.425, prekey_lead=.079)
    turn.first_body = False
    queue.on_host_data(b'TEST\r')
    due = obs.stream_sample + n(3.425)
    turn.observe(packet, now=due - turn.lead - 1)
    proposal = turn.decide(due - turn.lead)
    assert (proposal.kind, proposal.word, proposal.state) == (Kind.WORD, 'Y27', State.IRS_BREAKIN)
    assert proposal.ack_identity == (obs.frame.status.byte, obs.frame.data)
    assert proposal.accepted_target is None
    if keyed:
        turn.keyed()
    else:
        turn.refused('deadline')
    # Rules 3/43: Y27 took this checked long; a refused Y27 took nothing.
    assert turn._read_unacknowledged() is not keyed
    answer = turn._held_proposal(due + n(3.75))
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
    # this fixture never observes the later slot's packet. A refused Y27
    # leaves its receipt owed, but cannot turn that unread slot into X27.
    assert answer.word == 'V27'
    if not keyed:
        assert answer.ack_identity is None and not answer.current_slot_accepted
        assert turn._read_unacknowledged()
    assert queue.tx_acked_bytes == 0 and not turn.outbox.inflight


@pytest.mark.parametrize('checked', [False, True])
def test_rows34_36_unread_long_cannot_inherit_the_refused_announcement_word(checked):
    turn, queue, delivered = receiver_turn('ve3kpg-1532', 77.490625)
    announcement, _ = shorts('ve3kpg-1532', 79., 79.2)[0]
    assert announcement.observation.value == 49
    at = announcement.observation.stream_sample
    turn.observe(announcement, now=at + n(.8))
    assert turn.decide(at + n(.925) - turn.lead).word == 'U27'
    turn.refused('deadline')
    incoming = peer_long(80.314396)
    if not checked:
        incoming = replace(incoming, observation=replace(incoming.observation, frame=None))
    due = incoming.observation.stream_sample + n(3.425)
    turn.observe(incoming, now=due - turn.lead - 1)
    answer = turn.decide(due - turn.lead)
    # Rows 34/36: U27 names the announcement, never an unread data field.
    assert answer.word == ('X27' if checked else 'V27')
    assert answer.peer_control is None
    assert len(delivered) == int(checked) and queue.tx_acked_bytes == 0


def test_row23_exhausted_empty_chirp_keeps_the_captured_long_raster_until_silence_ends_it():
    from hfmodem.tests.shrike.test_p4_k4msu_40_1210_1728 import replay, keys

    probe = replay()
    # Class B / rows 18/26 (k0003 1488.061), coordinator audit 4:
    # empty recovery first offers NORMAL, then three copies per form at
    # the same counter. Its direct LONG-to-chirp recut adds no short onset.
    # The old 89.440/100.690 phase assumed an immediate empty chirp.
    before, = [e for e in keys(probe) if abs(e['at'] - n(89.435375)) < n(.002)]
    after, = [e for e in keys(probe) if abs(e['at'] - n(100.685375)) < n(.002)]
    # Row 23 policy, no stock exhaustion tape: empty fill adds no close.
    assert (before['kind'], before['status'], before.get('payload', '')) == (Kind.CHIRP, 0x41, '')
    assert (after['kind'], after['status'], after.get('payload', '')) == (Kind.CHIRP, 0x41, '')
    assert after['at'] - before['at'] == n(3 * 3.75)
    assert probe.reason == 'session ceiling'


def test_rule1_expired_word_cannot_displace_the_recorded_current_answer_slot():
    from hfmodem.tests.shrike.test_p4_flights_1912 import flown, Station

    probe = flown('ws8eoc-40-1212-1901', 46, Station())
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    current, = [e for e in keys if abs(e['at'] - n(44.987042)) < n(.002)]
    assert (current['kind'], current['word']) == (Kind.WORD, 'V27')
    assert not [e for e in probe.link_events if e['event'] == 'Refused' and e['reason'] == 'deadline']
    # Rules 1/3, WS8EOC 19:01Z: c1 keeps V27 at 19.438-25.688;
    # the distinct c2 at 26.013 owns X27 in its immediate answer slot.
    prior, = [e for e in keys if abs(e['at'] - n(26.938188)) < n(.002)]
    assert (prior['kind'], prior['word']) == (Kind.WORD, 'X27')
    assert [e['word'] for e in keys if n(19.43) < e['at'] < n(25.69)] == ['V27'] * 6
