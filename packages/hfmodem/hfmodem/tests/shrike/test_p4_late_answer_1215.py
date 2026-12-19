# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfhost.recordings import extents
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4turn import FS, machine

CAPTURES = {
    've3kpg-1545': 'onair-20261215T154547092672Z-2a0253e4-b634-4838-8947-112831f57182',
    've3kpg-1532': 'onair-20261215T153209283667Z-5e2a9cc8-c307-4973-b950-d30a9edd133c',
    'k4msu-1535': 'onair-20261215T153530205361Z-e41cf062-9793-4ff7-b582-d962160e6863',
    've3kpg-1213-1815': 'onair-20261213T181527629305Z-84d1d93f-9be3-4e4c-8ed5-c0474eb924eb-recovered',
}


def n(seconds):
    return round(seconds * FS)


def pending_tape(capture, metadata):
    parts = []
    for name in metadata['segments']:
        stem = Path(name).stem
        held = require_input(capture / f'.{stem}.pending.wav')
        journal = capture / f'.{stem}.pending.extents'
        if not journal.exists():
            journal = capture / f'{stem}.extents'
        runs = extents(require_input(journal), held)
        assert runs.rate == FS
        raw = held.read_bytes()
        parts += [(first, np.frombuffer(raw, '<i2', count=count,
                    offset=runs.payload + 2 * offset)) for first, count, offset in runs.runs]
    audio = np.zeros(max(first + len(pcm) for first, pcm in parts), np.float32)
    for first, pcm in parts:
        audio[first:first + len(pcm)] = pcm / 32768.
    return audio


@cache
def recording(name):
    capture = OPERATOR_DATA / 'captures' / CAPTURES[name]
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        audio = arms.tape(capture)
        submitted = arms.tape(capture, 'submitted-tx.json')
    return recorded, audio, submitted


def read_word(audio, at, cfo):
    origin = at - n(.1)
    obs = p4oracle.word_at(audio[origin:at + n(.85)], FS, origin, .1,
        cfo_hz=cfo, whole=True, reacquire=True,
        expected_words=('X27', 'V27', 'T27', 'U27', 'Y27', 'Z27', 'W27'))
    assert obs is not None and not obs.provisional and not obs.weak
    assert abs(obs.stream_sample - at) < n(.005)
    return obs


@cache
def shorts(name, start, end):
    recorded, audio, _ = recording(name)
    rows = [h for h in recorded['heard'] if h['kind'] == Kind.SHORT
            and not h['provisional'] and n(start) < h['onset_sample'] < n(end)]
    result = []
    for row in rows:
        at = row['onset_sample']
        origin = at - n(.1)
        decoded = p4oracle.robust_at(audio[origin:at + n(.86)], FS, .1, row['cfo_hz'])
        assert (decoded['p4_value'], decoded['p4_hdr'], decoded['p4_walsh_peak']) == (
            row['value'], row['header'], 64)
        assert abs(origin + decoded['first_chip'] - at) < n(.003)
        obs = Observation(Kind.SHORT, FS, origin, decoded['first_chip'], at, .76,
            row['cfo_hz'], decoded['coherence'], header=decoded['p4_hdr'],
            value=decoded['p4_value'], walsh_peak=decoded['p4_walsh_peak'])
        result.append((RegisteredObservation(obs, Registered.NEW), row['received_at_sample']))
    return result


def receiver_turn(name, grant):
    recorded, _, submitted = recording(name)
    entry = next(e for e in recorded['emissions'] if abs(e['audio_start'] - n(grant)) < n(.002))
    at = entry.get('output_enqueue_sample', entry['audio_start'] - 2532)
    assert read_word(submitted, at, 0.).word == 'V27'
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    turn._open_receive_epoch(entry['audio_start'] - n(.925))
    turn._next = Proposal(Kind.WORD, entry['audio_start'], word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    return turn, queue, delivered


@pytest.mark.parametrize('name,grant,start,end,first,count', [
    ('ve3kpg-1545', 118.041417, 118., 165., 13, 38),
    ('ve3kpg-1532', 100.589229, 100.8, 155., 45, 44),
])
@pytest.mark.parametrize('path', ['timely', 'held', 'rolled', 'guarantee'])
def test_rows33_35_38_recorded_idle_ladders_keep_each_decoded_answer(
        name, grant, start, end, first, count, path):
    turn, queue, delivered = receiver_turn(name, grant)
    decoded = shorts(name, start, end)
    assert len(decoded) == count
    assert [(r.observation.value, r.observation.header) for r, _ in decoded[:6]] == [
        (first, 'A'), (first, 'B'), (33, 'A'), (33, 'B'), (5, 'A'), (5, 'B')]
    words = []
    for i, (registered, read_at) in enumerate(decoded):
        obs = registered.observation
        due = obs.stream_sample + n(.925)
        now = due - turn.lead - 1 if path == 'timely' else read_at
        assert path == 'timely' or due - turn.lead < now < due - 1476
        turn.observe(registered, now=now)
        if path == 'rolled':
            proposal = turn.hold_slot(due)
        elif path == 'guarantee':
            proposal = turn.held_answer(due)
        else:
            proposal = turn.decide(max(now, due - turn.lead))
            if proposal is None:
                proposal = turn._held_proposal(due, obs)
        assert proposal.stream_sample == due
        assert proposal.accepted_target == obs.stream_sample
        assert proposal.current_slot_accepted
        assert proposal.peer_control == obs.value and proposal.ack_identity is None
        # Class B, row 35b / KB5LZK 05:33Z and W05 v45/B:
        # repeated short rungs keep their word; per-copy alternation had no authority.
        assert proposal.word == ('V27' if i in (2, 3) else 'X27')
        if path == 'rolled':
            turn.slot_held(proposal)
        else:
            turn._next = proposal
            turn.keyed()
        words.append(proposal.word)
        assert not turn._read_unacknowledged()
        # Row 34: without another decoded packet the keyed word stands.
        assert turn.hold_slot(due + n(1.25)).word == proposal.word
    assert words == ['X27', 'X27', 'V27', 'V27'] + ['X27']*(count-4)
    assert 'T27' not in words
    assert delivered == [] and queue.tx_acked_bytes == 0 and not turn._acked_data


@pytest.mark.slow
@pytest.mark.parametrize('name,grant,start,end', [
    ('ve3kpg-1545', 118.041417, 118., 119.6),
    ('ve3kpg-1532', 100.589229, 100.8, 102.),
])
def test_rule3_driver_keys_the_first_late_decoded_rung_in_its_admissible_slot(name, grant, start, end):
    recorded, audio, _ = recording(name)
    registered, available = shorts(name, start, end)[0]
    onset = registered.observation.stream_sample
    due = onset + n(.925)
    entry = next(e for e in recorded['emissions'] if abs(e['audio_start'] - n(grant)) < n(.002))
    run, observe = onair._run_p4_link, P4Turn.observe
    delivered = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        # Rule 3: subsequent taped rungs answer the flown V27, not our X27.
        stream.audio = stream.audio[:due + n(.3)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        tx.p4_link_host.deliver = delivered.append
        receiver = tx.sessrx.p4
        receiver.new_call()
        receiver.cfo_hz = registered.observation.cfo_hz
        init = P4Turn.__init__

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            turn._open_receive_epoch(entry['audio_start'] - n(.925))
            turn._next = Proposal(Kind.WORD, entry['audio_start'], word='V27', state=State.IRS_ANSWER)
            packet = turn.keyed()
            receiver.note_emission(Emission(Kind.WORD, Role.IRS, packet.stream_sample, .244, word='V27'))

        def completed(turn, reg, **kwargs):
            obs = reg.observation
            if obs.kind == Kind.SHORT and not obs.provisional and abs(obs.stream_sample-onset) < n(.003):
                stream.wall = max(stream.sample_now(), available)
                kwargs['now'] = stream.wall
            return observe(turn, reg, **kwargs)

        with patch.object(P4Turn, '__init__', seeded), patch.object(P4Turn, 'observe', completed):
            return run(tx, stream, raster)

    def own_spans(*args):
        return [(e['audio_start'] - 2532, e['audio_end']) for e in recorded['emissions']]

    with patch.dict(flights.CAPTURES, {name: CAPTURES[name]}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', own_spans), \
            patch.object(onair, '_run_p4_link', suffix):
        probe = flights.replay(name, queue=(), p4_breakin='stock',
                               p4_answer_offset=.925, p4_long_answer_offset=3.425,
                               tx_timing_plan=plan)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed' and abs(e['at']-due) < n(.003)]
    assert len(keys) == 1
    assert keys[0]['kind'] == Kind.WORD and keys[0]['word'] == 'X27'
    assert delivered == []


def k4msu_opening():
    recorded, audio, _ = recording('k4msu-1535')
    turn, queue = machine(breakin='stock', answer_offset=.925, prekey_lead=.079)
    opening = [e for e in recorded['emissions'] if e.get('kind') == Kind.SHORT
               and e['audio_start'] < n(42.)]
    turn.seed_opening(opening, [], values=(7, 38))
    row = next(h for h in recorded['heard'] if h['word'] == 'Y27' and not h['provisional'])
    obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
    assert obs.word == 'Y27'
    obs = replace(obs, stream_sample=row['onset_sample'])
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=row['responds_to']),
                 now=obs.stream_sample + n(.81))
    due = row['onset_sample'] + n(.925)
    proposal = turn.decide(due - turn.lead)
    assert (proposal.word, proposal.purpose) == ('V27', 'repeat-request')
    turn.keyed()
    for _ in range(2):
        due += n(1.25)
        turn.silence(due - turn.lead, answer_due=due)
        proposal = turn.decide(due - turn.lead)
        assert proposal.word == 'V27' and proposal.ack_identity is None
        turn.keyed()
    assert turn.last.stream_sample == n(45.686104)
    return turn, queue


@pytest.mark.parametrize('supersede', [False, True])
def test_rows33_36_k4msu_late_v13_owes_x27_at_46936_until_v49_supersedes_it(supersede):
    turn, queue = k4msu_opening()
    decoded = shorts('k4msu-1535', 44.7, 47.)
    late, read_at = decoded[0]
    assert (late.observation.value, late.observation.header, read_at) == (13, 'B', 2206640)
    turn.observe(late, now=read_at)
    due = turn.last.stream_sample + n(1.25)
    assert due == n(46.936104)
    target = late.observation.stream_sample
    expected = 'X27'
    if supersede:
        following, _ = decoded[1]
        assert following.observation.value == 49
        due = following.observation.stream_sample + n(.925)
        turn.observe(following, now=due - turn.lead + n(.01))
        target, expected = following.observation.stream_sample, 'U27'
    else:
        # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
        # our late-v13 replay has no checked packet for the later 46.936
        # slot. Its owed X27 cannot replace the last keyed V27 there.
        target, expected = None, turn._register
    proposal = turn.held_answer(due)
    assert (proposal.word, proposal.accepted_target, proposal.stream_sample) == (expected, target, due)
    assert proposal.ack_identity is None
    turn.keyed()
    assert bool(turn._read_unacknowledged()) == (not supersede)
    assert turn.hold_slot(due + n(1.25)).word == expected
    assert queue.tx_acked_bytes == 0 and not turn._acked_data


@pytest.mark.parametrize('retire', ['epoch', 'generation', 'keyed'])
def test_rule3_control_receipt_cannot_outlive_its_receive_context_or_answer(retire):
    turn, _, _ = receiver_turn('ve3kpg-1545', 118.041417)
    registered, read_at = shorts('ve3kpg-1545', 118., 165.)[0]
    turn.observe(registered, now=read_at)
    due = registered.observation.stream_sample + n(.925)
    if retire == 'epoch':
        turn._open_receive_epoch(due)
    elif retire == 'generation':
        turn._peer_generation += 1
    else:
        turn._next = turn.hold_slot(due)
        turn.keyed()
    assert not turn._read_unacknowledged()
    proposal = turn.hold_slot(due + n(1.25))
    assert proposal.word == turn._register
    assert proposal.accepted_target is None and proposal.ack_identity is None


@pytest.mark.parametrize('rejected', ['provisional', 'weak', 'unexpected', 'wrong-slot'])
def test_rows33_34_ineligible_or_wrong_slot_controls_keep_the_previous_word(rejected):
    turn, _, _ = receiver_turn('ve3kpg-1545', 118.041417)
    registered, read_at = shorts('ve3kpg-1545', 118., 165.)[0]
    if rejected != 'wrong-slot':
        registered = replace(registered, observation=replace(
            registered.observation, **{rejected: True}))
    turn.observe(registered, now=read_at)
    due = registered.observation.stream_sample + n(.925)
    if rejected == 'wrong-slot':
        due -= n(1.25)
    proposal = turn.hold_slot(due)
    assert proposal.word == 'V27' and proposal.accepted_target is None
    assert proposal.ack_identity is None


@pytest.mark.parametrize('late', [False, True])
def test_row38_a_second_distinct_recorded_rung_keeps_t27_after_the_cutoff(late):
    # Row 38: the 18:15Z group's 7 -> 6 is distinct; a B copy is not.
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    turn._open_receive_epoch(5172576 - n(.325))
    decoded = shorts('ve3kpg-1213-1815', 107.7, 109.1)
    assert [(r.observation.value, r.observation.header) for r, _ in decoded] == [(7, 'A'), (6, 'A')]
    for (registered, _), expected in zip(decoded, ('X27', 'T27')):
        due = registered.observation.stream_sample + n(.925)
        now = due - turn.lead + (n(.01) if late else -1)
        turn.observe(registered, now=now)
        proposal = turn.decide(max(now, due - turn.lead))
        if proposal is None:
            proposal = turn._held_proposal(due, registered.observation)
        assert proposal.word == expected and proposal.current_slot_accepted
        turn._next = proposal
        turn.keyed()


@cache
def normal():
    recorded, audio, _ = recording('ve3kpg-1532')
    row = next(h for h in recorded['heard'] if h['kind'] == Kind.NORMAL
               and not h['provisional'] and n(44.7) < h['onset_sample'] < n(45.))
    at = row['onset_sample']
    rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=row['cfo_hz'])
    rx.enable_hold()
    rx.note_emission(Emission(Kind.WORD, Role.IRS, at - n(.325), .244, word='X27'))
    rx.clock = Clock(Expect.PACKET, at, .925, 1.25, row['cfo_hz'])
    records = rx.read_window(audio[at - n(.1):at + n(.9)], at - n(.1),
                             whole=True, reacquire=False)
    packet = next(r for r in records if r.observation.frame is not None
                  and r.observation.kind == Kind.NORMAL)
    assert packet.observation.frame.status.byte == 0x61
    assert packet.observation.frame.data.startswith(b'120 daily minutes remaining with VE3KPG ')
    return packet


@pytest.mark.parametrize('late', [False, True])
def test_rows33_34_a_checked_data_packet_keeps_its_answer_and_delivers_once(late):
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    packet = normal()
    at = packet.observation.stream_sample
    due = at + n(.925)
    turn._open_receive_epoch(at - n(1.25))
    turn._next = Proposal(Kind.WORD, at - n(.325), word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    if late:
        turn._next = turn.hold_slot(due)
        assert turn.keyed().word == 'X27'
    now = due + n(.1) if late else due - turn.lead - 1
    turn.observe(packet, now=now)
    if late:
        due += n(1.25)
        proposal = turn.hold_slot(due)
    else:
        proposal = turn.decide(due - turn.lead)
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
    # this fixture observes no packet in the late answer's later slot.
    # That slot keeps the keyed X27 and leaves the checked receipt owed.
    assert (proposal.word, proposal.accepted_target) == (
        ('X27', None) if late else ('V27', at))
    assert proposal.ack_identity == (None if late else (0x61, packet.observation.frame.data))
    if late:
        assert not proposal.current_slot_accepted
    turn._next = proposal
    turn.keyed()
    assert bool(turn._read_unacknowledged()) is late
    assert turn.hold_slot(due + n(1.25)).word == ('X27' if late else 'V27')
    assert len(delivered) == 1 and queue.tx_acked_bytes == 0
