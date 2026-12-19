# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4_slot_api_1216 import body_input
from hfmodem.tests.shrike.test_p4turn import FS, machine


COPIED = FLIGHT_RECORDS / 'flights-1217b'
RECORDS = {
    '144609': 'onair-20261217T144609603107Z-9f67ab95-06d5-46e8-b4a4-8afc483a82d7',
    '153929': 'onair-20261217T153929642086Z-f9a792f8-30e2-414d-b233-83d80445c2f8',
    '142452': 'onair-20261217T142452182775Z-f4739c08-2bfa-4341-a19b-94d0e965e98d',
}


@cache
def recording(name):
    capture = OPERATOR_DATA / 'captures' / RECORDS[name]
    if not capture.exists():
        capture = COPIED / RECORDS[name]
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', lane):
        audio, submitted = arms.tape(capture), arms.tape(capture, 'submitted-tx.json')
    body = next(e for e in probe['emissions'] if e.get('kind') == Kind.BODY
        and e.get('payload') and (name == '142452' or e['payload'].startswith('465320')))
    at = body['output_enqueue_sample']
    head = read_word(submitted, at, 0.)
    frame = p4oracle.body_after(submitted[at-n(.1):at+n(.86)], FS, at-n(.1), head)
    assert head.word == 'Y27' and frame is not None
    assert (frame.status.byte, source_payload(frame.status, frame.data)) == (
        body['status'], bytes.fromhex(body['payload']))
    rows = [h for h in probe['heard'] if h.get('responds_to') == body['audio_start']
            and h['kind'] == Kind.WORD]
    partial, whole = rows[:2]
    assert partial['provisional'] and not whole['provisional']
    observed = read_word(audio, whole['onset_sample'], whole['cfo_hz'])
    assert observed.word == partial['word'] == whole['word'] == 'W27'
    provisional = replace(observed, stream_sample=partial['onset_sample'],
                          provisional=True, extent_s=None)
    full = RegisteredObservation(observed, Registered.CONFIRMED, provisional,
        answered=whole['answered'], responds_to=body['audio_start'])
    early = RegisteredObservation(provisional, Registered.NEW,
                                  responds_to=body['audio_start'])
    following = next(e for e in probe['emissions'] if e['audio_start'] > body['audio_start']
                     and e.get('payload'))
    successor = bytes.fromhex(following['payload']) if name == '142452' else b''
    if successor:
        assert following['status'] == 1 and successor.startswith(b'PR: ')
    return capture, probe, audio, body, early, full, partial, whole, successor


def sender(name, state=State.ISS_DATA_ACK):
    _, _, _, body, early, full, partial, whole, successor = recording(name)
    turn, queue = machine(data='long', long_level=3, managed_application=True,
        train_policy='repeat', turn_entry='current', breakin='stock',
        answer_offset=.925, prekey_lead=.079)
    queue.on_host_data(bytes.fromhex(body['payload']) + successor + (b'FF\r' if successor else b''))
    turn._opening = False
    turn._begin_data_turn(body['audio_start'], state)
    assert turn.keyed().payload == bytes.fromhex(body['payload'])
    return turn, queue, early, full, partial, whole, successor


@pytest.mark.parametrize('name', RECORDS)
@pytest.mark.parametrize('expired', [False, True])
@pytest.mark.parametrize('state', [State.ISS_DATA, State.ISS_DATA_ACK])
def test_taking_body_word_credits_once_with_or_without_a_successor(name, expired, state):
    # Rows 1/6/10/33, rule 3: VE3KPG 12-17 14:46:09Z and
    # 15:39:29Z take FS; 14:24:52Z takes SID and continues with PR c1.
    turn, queue, early, full, partial, whole, successor = sender(name, state)
    body = turn.last
    slot = body.stream_sample+n(1.25)
    fallback = turn.arm(slot)
    assert fallback.kind == Kind.SHORT and fallback.value == 13
    published = turn.replace(slot, [(early, partial['received_at_sample'])],
        now=partial['received_at_sample'], publishable=lambda: not expired)
    assert queue.tx_acked_bytes == 0 and turn.counter == 0
    if expired:
        assert published is fallback
    else:
        assert (published.kind, published.status, published.payload) == (
            Kind.NORMAL, 1 if successor else 0x41, successor)
    assert turn.keyed() == published
    assert queue.tx_acked_bytes == 0
    counters, commit = [], turn.outbox.commit

    def credited():
        counters.append(turn.counter)
        commit()

    before_credit = turn.counter
    with patch.object(turn.outbox, 'commit', credited):
        turn.observe(full, now=whole['received_at_sample'])
    assert counters == [before_credit]
    assert queue.tx_acked_bytes == len(body.payload)
    assert turn.counter == 1
    assert turn.outbox.inflight == successor
    assert bytes(queue._outbuf) == (b'FF\r' if successor else b'')
    before = queue.tx_acked_bytes, turn.counter
    turn.observe(full, now=whole['received_at_sample']+1)
    turn.observe(replace(full, outcome=Registered.EXTENDED), now=whole['received_at_sample']+2)
    assert (queue.tx_acked_bytes, turn.counter) == before
    proposal = turn.decide(slot+n(1.25)-turn.lead)
    if proposal is not None:
        assert body.payload not in proposal.payload
        assert turn.keyed().payload == proposal.payload


@pytest.mark.parametrize('name', ['144609', '153929'])
def test_unchanged_body_word_never_credits_the_fallback_source(name):
    # Rule 3 / row 7: the same taped W27 with a held register is a repeat.
    turn, queue, early, full, partial, whole, _ = sender(name)
    turn._heard = 'W27'
    slot = turn.last.stream_sample+n(1.25)
    fallback = turn.arm(slot)
    turn.replace(slot, [(early, partial['received_at_sample'])],
        now=partial['received_at_sample'], publishable=lambda: False)
    assert turn.keyed() == fallback
    turn.observe(full, now=whole['received_at_sample'])
    assert queue.tx_acked_bytes == 0 and turn.outbox.queued


@pytest.mark.parametrize('name', ['144609', '153929'])
@pytest.mark.parametrize('bad', ['weak', 'unexpected', 'expired', 'unassociated'])
def test_unqualified_late_word_cannot_credit_the_fallback_body(name, bad):
    turn, queue, _, full, _, whole, _ = sender(name)
    turn.arm(turn.last.stream_sample+n(1.25))
    turn.keyed()
    if bad in ('weak', 'unexpected'):
        full = replace(full, observation=replace(full.observation, **{bad: True}))
    elif bad == 'expired':
        full = replace(full, outcome=Registered.EXPIRED)
    else:
        full = replace(full, responds_to=None)
    turn.observe(full, now=whole['received_at_sample'])
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('expired', [False, True])
def test_recorded_x27_also_takes_an_empty_successor_body(expired):
    # Rows 1/13/33, rule 3: 12-15 15:29Z's checked login X27
    # retains its source take across the same local unread-body fallback.
    payload, obs = body_input()
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925,
        prekey_lead=.074, managed_application=True)
    queue.on_host_data(payload)
    turn._opening = False
    turn._begin_data_turn(0, State.ISS_DATA_ACK)
    turn.keyed()
    partial = replace(obs, provisional=True, extent_s=None)
    reg = RegisteredObservation(partial, Registered.NEW, responds_to=0)
    fallback = turn.arm(60000)
    assert (fallback.kind, fallback.value) == (Kind.SHORT, 13)
    published = turn.replace(60000, [(reg, 56928)], now=56928,
                             publishable=lambda: not expired)
    if not expired:
        assert (published.kind, published.status, published.payload) == (Kind.NORMAL, 0x41, b'')
    turn.keyed()
    assert queue.tx_acked_bytes == 0
    whole = RegisteredObservation(obs, Registered.CONFIRMED, partial,
                                  answered=60000, responds_to=0)
    turn.observe(whole, now=60001)
    assert queue.tx_acked_bytes == len(payload) and turn.counter == 1
    assert not turn.outbox.inflight and not turn.outbox.queued
    turn.observe(whole, now=60002)
    assert queue.tx_acked_bytes == len(payload) and turn.counter == 1


@pytest.mark.parametrize('name', RECORDS)
def test_driver_does_not_key_credited_body_bytes_at_counter_one(name):
    # Rows 1/6/10/33, rule 3: replay the FS/SID answer and the flown
    # W27 repeats through the slot where the faulty flights re-keyed FS.
    capture, probe, audio, body, _, full, _, _, successor = recording(name)
    run, init = onair._run_p4_link, P4Turn.__init__
    ledgers, turns = [], []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic',
        336, 0, False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:body['audio_start']+n(5.5 if successor else 9.5)]
        stream.pos = stream.wall = body['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [body.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = full.observation.cfo_hz

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            turn.outbox.arq.on_host_data(bytes.fromhex(body['payload'])+successor
                                        +(b'FF\r' if successor else b''))
            turn._opening = False
            turn._begin_data_turn(body['audio_start'], State.ISS_DATA_ACK)
            turn.keyed()
            turns.append(turn)
            rx.note_emission(Emission(Kind.BODY, Role.ISS, body['audio_start'], .796))

        with patch.object(P4Turn, '__init__', seeded):
            result = run(tx, stream, raster)
        ledgers.append(tx.p4_link_host.arq.tx_acked_bytes)
        return result

    with (patch.dict(flights.CAPTURES, {'creditfix': str(capture)}),
          patch.dict(flights._cache, clear=True),
          patch.object(flights, 'tape', lambda *args: audio.copy()),
          patch.object(flights, 'own_transmissions', lambda *args:
              [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]),
          patch.object(onair, '_run_p4_link', suffix)):
        replay = flights.replay('creditfix', queue=(), p4_data='long',
            p4_breakin='stock', p4_answer_offset=.925, p4_long_answer_offset=3.425,
            tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed'
            and e['at'] > body['audio_start']]
    assert keys and keys[0]['at'] == body['audio_start']+n(1.25)
    assert ledgers == [len(bytes.fromhex(body['payload']))]
    assert len([e for e in replay.link_events if e['event'] == 'IssAck'
                and e.get('responds_to') == body['audio_start']
                and e.get('verdict') == 'ack']) == 1
    assert all(bytes.fromhex(body['payload']) not in p.payload
               for p in turns[0]._emissions.values()
               if p.stream_sample > body['audio_start'] and p.status & 3 == 1)
    if successor:
        first = turns[0]._emissions[keys[0]['at']]
        assert (first.kind, first.status, first.payload) == (Kind.NORMAL, 1, successor)
