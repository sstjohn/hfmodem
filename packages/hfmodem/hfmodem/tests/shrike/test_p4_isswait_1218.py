# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""ISSWAIT: receive geometry is not turn ownership (VE3KPG-40 02:31Z)."""

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape
from hfmodem.tests.shrike.test_p4turn import FS, machine, word

CAPTURE = OPERATOR_DATA / 'captures' / 'onair-20261218T023135905923Z-cd63d73b-2937-4c0b-b4cc-7f4adb2e7f90'
FIRST = 3933317
OWN = 4473317
SOURCE = b'M4DFL 6951 3631 0\rF> 24\r'


@cache
def recording():
    probe = json.loads(require_input(CAPTURE / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        return probe, arms.tape(CAPTURE)


def seed(turn, queue, copies=3):
    queue.on_host_data(SOURCE)
    turn._heard, turn._first_data = 'X27', False
    turn._data(FIRST)
    turn.keyed()
    for _ in range(copies-1):
        turn._repeat()
        turn.keyed()
    assert (turn.last.kind, turn.last.level, turn.last.status, turn.last.payload) == (
        Kind.LONG, 2, 0x40, SOURCE)


def sender(copies=3):
    turn, queue = machine(data='long', long_level=2, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079,
        managed_application=True)
    seed(turn, queue, copies)
    return turn, queue


def unread(row):
    return Observation(Kind.NORMAL, FS, 0, row['onset_sample'], row['onset_sample'],
        .805, row['cfo_hz'], row['coherence'], header=row['header'], placed=True,
        lattice=row['coherence'], form=row['form'])


@pytest.mark.parametrize('row_index', range(9))
def test_recorded_observation_and_797_sample_refinement_cannot_erase_iss(row_index):
    probe, _ = recording()
    rows = [h for h in probe['heard'] if h['kind'] == Kind.NORMAL and h['onset_sample'] > 4400000]
    assert len(rows) == 9
    turn, queue = sender()
    obs = unread(rows[row_index])
    event = next(e for e in probe['link_events'] if e['event'] == 'Decision'
                 and abs(e['at']-obs.stream_sample) < FS//10)
    if row_index == 0:
        assert obs.stream_sample-event['at'] == 797
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=rows[row_index]['received_at_sample'])
    turn.decide(event['decision_at'])
    turn.silence(event['decision_at'], answer_due=event['nominal_due'])
    assert turn._next is not None
    assert turn.state == State.ISS_DATA and queue.tx_acked_bytes == 0
    assert turn.data_repeats == 2  # Planning spends no keyed copy.


@pytest.mark.parametrize('copies', [1, 2, 3])
@pytest.mark.parametrize('observed', [False, True])
def test_owned_slot_keys_the_existing_repeat(copies, observed):
    turn, queue = sender(copies)
    due = turn._own_slot()
    if observed:
        row = next(h for h in recording()[0]['heard'] if h['kind'] == Kind.NORMAL and h['onset_sample'] > 4400000)
        obs = replace(unread(row), stream_sample=due-n(.347)+797)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead)
    turn.decide(due-turn.lead)
    turn.silence(due-turn.lead, answer_due=due)
    proposal = turn.decide(due-turn.lead)
    assert proposal.stream_sample == due
    # Rows 7/34: an unanswered long goes again in its form, whatever its count.
    assert (proposal.kind, proposal.status, proposal.payload) == (Kind.LONG, 0x40, SOURCE)
    assert queue.tx_acked_bytes == 0 and turn.counter == 0
    turn.keyed()
    assert turn.outbox.inflight + bytes(queue._outbuf) == SOURCE


@pytest.mark.parametrize('held', ['V27', 'X27', 'T27'])
@pytest.mark.parametrize('kind,offset', [(Kind.NORMAL, .925), (Kind.LONG, 3.425)])
def test_established_receiver_holds_then_refuses_consecutive_unread_normals(held, kind, offset):
    # S2 74.960-78.712 and VE3KPG-40 12-20 03:48Z: no armed trial.
    # The .805 s observation places a normal short, only a fragment of a long.
    row = next(h for h in recording()[0]['heard'] if h['kind'] == Kind.NORMAL and h['onset_sample'] > 4400000)
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
        long_answer_offset=3.425, prekey_lead=.079)
    turn._open_receive_epoch(row['onset_sample']-n(1.25))
    turn._next = Proposal(Kind.WORD, row['onset_sample']-n(.325), word=held, state=State.IRS_ANSWER)
    turn.keyed()
    for i in range(4):
        obs = replace(unread(row), kind=kind, stream_sample=row['onset_sample']+i*n(1.25 if kind == Kind.NORMAL else 3.75))
        turn.observe(RegisteredObservation(obs, Registered.NEW))
        due = obs.stream_sample+n(offset)
        proposal = turn.decide(due-turn.lead)
        expected = 'Z27' if kind == Kind.NORMAL and i else held
        assert (proposal.kind, proposal.word, proposal.stream_sample) == (Kind.WORD, expected, due)
        assert proposal.ack_identity is None and not proposal.current_slot_accepted
        turn.keyed()
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('start,count', [(92.863708, 7), (111.613563, 5)])
def test_tape_short_training_recovers_intervening_opportunities_without_crc(start, count):
    _, audio = recording()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=2.05)
    rx.expected = True
    rx.enable_hold()
    rx.note_emission(Emission(Kind.WORD, Role.IRS, n(start)-n(.325), .244, word='V27'))
    rx.clock = Clock(Expect.PACKET, n(start)-797, .33, 3.75, 2.05)
    # Keep this pin about physical training and scheduling; do not invent a CRC.
    rx.normal_deadline = lambda at: 0.
    for i in range(count):
        at = n(start)+i*n(1.25)
        origin = at-n(.1)
        regs = rx.read_partial(audio[origin:at+n(.85)], origin, deadline=at+n(.85))
        obs = next(r.observation for r in regs if r.observation.kind == Kind.NORMAL)
        assert abs(obs.stream_sample-at) < n(.003) and obs.header == 'B'
        assert obs.frame is None and rx.normal_short_timing(obs)
        assert rx.clock.cycle_s == 1.25
        assert abs(rx.clock.next_due-at) < n(.003)
        rx.new_cycle()


def driver_replay(promoted=False, held=None):
    probe, audio = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == FIRST+2*n(3.75))
    run = onair._run_p4_link
    accounting = dict(keys=[])

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:n(100.6 if held else 130.1)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = n(.030)
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = 2.05
        initialize = P4Turn.__init__
        key = P4Turn.keyed
        owners = []

        def seeded(turn, *args, **kwargs):
            initialize(turn, *args, **{**kwargs, 'prekey_lead': .079})
            owners.append(turn)
            if held:
                # Conditional IRS context: this grant/word is a premise,
                # never inferred from the flight's unread B headers.
                at = n(92.863708)-n(.325)
                turn._open_receive_epoch(at-n(.925))
                turn._next = Proposal(Kind.WORD, at, word=held, state=State.IRS_ANSWER)
                turn.keyed()
                turn.allow_breakin = False
                rx.note_emission(Emission(Kind.WORD, Role.IRS, at, .244, word=held))
                rx.clock = Clock(Expect.PACKET, 4456661, .33, 3.75, 2.05)
            else:
                seed(turn, turn.outbox.arq)
                rx.note_emission(Emission(Kind.WORD, Role.IRS, n(55.688979), .244, word='X27'))
                rx.note_emission(Emission(Kind.LONG, Role.ISS, entry['audio_start'],
                    (entry['audio_end']-entry['audio_start'])/FS, packet_reply=True))
                if promoted:
                    rx.clock.expects = Expect.PACKET

        def keyed(turn, at=None):
            result = key(turn, at)
            if owners and turn is owners[0] and at is not None:
                accounting['keys'].append(dict(acked=turn.outbox.arq.tx_acked_bytes,
                    inflight=turn.outbox.inflight, queued=bytes(turn.outbox.arq._outbuf)))
            return result

        with patch.object(P4Turn, '__init__', seeded), patch.object(P4Turn, 'keyed', keyed):
            result = run(tx, stream, raster)
        accounting.update(acked=tx.p4_link_host.arq.tx_acked_bytes,
            inflight=owners[0].outbox.inflight, queued=bytes(tx.p4_link_host.arq._outbuf))
        return result

    with patch.dict(flights.CAPTURES, {'isswait': str(CAPTURE)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: []), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('isswait', queue=(), p4_breakin='stock', p4_data='long',
            p4_long_level=2, p4_answer_offset=.925, p4_long_answer_offset=3.425)
    return replay, accounting


@pytest.mark.parametrize('promoted', [False, True])
def test_real_driver_keys_every_retained_iss_slot_in_the_held_long_form(promoted):
    # Rows 7/34: VE3KPG-40 02:31Z's unread headers supply no Z27 to SL2 c0.
    replay, accounting = driver_replay(promoted)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed' and OWN <= e['at'] < n(130)]
    assert [e['at'] for e in keys] == [OWN+i*n(3.75) for i in range(10)]
    assert [(e['kind'], e['level'], e['status'], bytes.fromhex(e['payload'])) for e in keys] == [
        (Kind.LONG, 2, 0x40, SOURCE)]*10
    assert accounting['keys'] == [dict(acked=0, inflight=SOURCE, queued=b'')]*10
    # EOF returns the outstanding loan intact; none was credited as taken.
    assert (accounting['acked'], accounting['inflight'], accounting['queued']) == (0, b'', SOURCE)
    assert not [e for e in replay.link_events if e['event'] == 'Refused']
    assert all(e['missed_slots'] == 0 and e['proposed_at'] is not None
               for e in replay.link_events if e['event'] == 'Decision' and OWN <= e['nominal_due'] < n(130))
    decisions = [e for e in replay.link_events if e['event'] == 'Decision' and OWN <= e['nominal_due'] < n(130)]
    assert len(decisions) == 10
    assert all(e['owner'] == 'ISS' and e['geometry'] == 'sender'
               and e['owned_due'] == e['proposed_at']
               and e['published_at_sample'] <= e['key_deadline'] for e in decisions)
    assert [e['fallback'] for e in decisions] == ['sender-repeat']*10


@pytest.mark.parametrize('held', ['V27', 'X27'])
def test_real_driver_conditional_irs_answers_every_short_slot_on_measured_geometry(held):
    replay, accounting = driver_replay(held=held)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed' and n(93) <= e['at'] < n(100)]
    expected = [n(92.863708+.925)+i*n(1.25) for i in range(5)]
    assert len(keys) == len(expected)
    assert all(abs(e['at']-at) <= n(.003) for e, at in zip(keys, expected))
    # S2 74.960-78.712: the second unread copy one cycle later draws Z27.
    assert [e['word'] for e in keys] == [held] + ['Z27']*4
    assert all(e['kind'] == Kind.WORD and e['ack_identity'] is None
               and not e['current_slot_accepted'] for e in keys)
    assert accounting['acked'] == 0
    decisions = [e for e in replay.link_events if e['event'] == 'Decision' and n(93) <= e['nominal_due'] < n(100)]
    assert len(decisions) == 5
    assert all(e['geometry'] == 'short' and e['owner'] == 'IRS'
               and e['fallback'] == 'held-receiver' and e['missed_slots'] == 0
               and e['published_at_sample'] <= e['key_deadline'] for e in decisions)


@pytest.mark.parametrize('elapsed,expected', [(0, 0), (1, 1), (180000, 1), (180001, 2)])
def test_no_proposal_cannot_hide_an_expired_owned_slot(elapsed, expected):
    assert onair._p4_unkeyed_owned_slots(OWN, OWN-n(.03)+elapsed, n(3.75), n(.03)) == expected


@pytest.mark.parametrize('prior_crc', [False, True])
def test_real_unread_long_keeps_full_support_despite_short_alias(prior_crc):
    from hfmodem.tests.shrike import test_p4_deferfix_1217 as controls

    obs = replace(controls.packet(), late_decode=False)
    _, audio = controls.recording()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=obs.cfo_hz)
    rx.enable_hold()
    at = controls.UNREAD
    rx.note_emission(Emission(Kind.WORD, Role.IRS, at-n(.325), .244, word='T27'))
    rx.observations.append(obs if prior_crc else replace(obs, frame=None, placed=True))
    rx.clock = Clock(Expect.PACKET, at, .33, 3.75, obs.cfo_hz)
    alias = replace(unread(next(h for h in recording()[0]['heard']
        if h['kind'] == Kind.NORMAL and h['onset_sample'] > 4400000)), stream_sample=at)
    assert not rx.normal_short_timing(alias)
    rx._emit(alias, [])
    assert rx.clock.cycle_s == 3.75
    origin = at-n(.1)
    rx.read_partial(audio[origin:at+n(.85)], origin, deadline=at+n(.85))
    assert rx.clock.cycle_s == 3.75 and rx.clock.next_due == at
    # The body/word proof is on tape; no short deadline can consume it.
    assert controls.DUE == obs.stream_sample+n(7.175)


@pytest.mark.parametrize('heard,credit', [('X27', 0), ('V27', len(SOURCE))])
def test_changed_ack_takes_once_and_same_word_leaves_the_cut_unanswered(heard, credit):
    turn, queue = sender()
    queue.on_host_data(b'next queued bytes')
    reply = word(heard, turn.last.stream_sample+n(3.425), responds_to=turn.last.stream_sample)
    turn.observe(reply, now=reply.observation.stream_sample+n(.245))
    assert queue.tx_acked_bytes == credit
    turn.observe(reply, now=reply.observation.stream_sample+n(.246))
    assert queue.tx_acked_bytes == credit
    if credit:
        successor = turn._next
        assert successor.payload == b'next queued bytes' and successor.status & 3 == 1
        row = next(h for h in recording()[0]['heard']
            if h['kind'] == Kind.NORMAL and h['onset_sample'] > 4400000)
        obs = replace(unread(row), stream_sample=successor.stream_sample-n(.347)+797)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=successor.stream_sample-turn.lead)
        assert turn._next is successor and turn.owns_data_slot()
        assert turn.arm(successor.stream_sample) == successor
        turn.keyed()
        assert queue.tx_acked_bytes == credit
