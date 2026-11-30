# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair, p4turn
from hfmodem.shrike.p4receiver import Emission, Expect, Kind, Observation, P4Receiver, Role
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4turn import ack_frame, body, machine, word


CAPTURE = 'onair-20261126T050942875167Z-c7eea602-f7aa-4b38-9eaa-42c1f3f59295'
HEAD = 1187988
FIRST_ANSWER = HEAD + round(.920 * FS)
CYCLE = 60000


def replay(clock_step, *, resolve=False, grant_run=False):
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / CAPTURE / 'p4-probe.json').read_text())
    opening = [e.copy() for e in recorded['emissions'] if e.get('value') is not None]
    assert [e['value'] for e in opening] == [7] * 7 + [38] * 8
    assert opening[-1]['audio_start'] == 1142770
    rows = [r for r in recorded['heard'] if 24 * FS < r['onset_sample'] < 40 * FS]
    assert [(r['outcome'], r['onset_sample']) for r in rows[:3]] == [
        ('new', 1187985), ('confirmed', 1187990), ('extended', HEAD)]
    assert rows[2]['extent_s'] == pytest.approx(.7960416666666674)
    assert all(not r.get('crc_ok') for r in rows)
    assert [r['onset_sample'] for r in rows[3:]] == [
        1248383, 1308379, 1368379, 1428383,
        1608386, 1668383, 1728383, 1788379]
    events = []
    for row in rows:
        at = row['onset_sample']
        obs = Observation(Kind(row['kind']), FS, 0, at, at,
            .242 if row['kind'] == 'word' else .796, row['cfo_hz'], row['coherence'],
            word=row['word'], provisional=row['provisional'], extent_s=row['extent_s'],
            score=row['score'], lattice=row['lattice'], placed=row['placed'], form=row['form'])
        support = (.180 if obs.provisional else .796
                   if obs.extent_s is not None or obs.kind == Kind.NORMAL else .300)
        events.append([at + round(support * FS), obs])
    if resolve:
        at = HEAD + 13 * CYCLE
        events.append([at + round(.796 * FS),
                       ack_frame(at, b'greeting', 0, Kind.NORMAL).observation])
    repeat_answers = []
    if grant_run:
        for slot in (11, 12):
            at = FIRST_ANSWER + slot * CYCLE + round(.935 * FS)
            repeat_answers.append([at + round(.300 * FS), word('V27', at).observation])
    stream = Stream(np.zeros(43 * FS + (2 * CYCLE if grant_run else 0), np.float32))
    stream.pos = stream.wall = opening[-1]['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.key_notice, stream._blk, stream.tx_latency_n = 1796, 128, 144
    stream.transmit, stream.lost = True, 0
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    raster = onair._MasterGrid(2770, CYCLE, 0, packet_n=36000, cs_n=12000, d_max_n=4800)
    take = stream.take_until

    def step():
        if clock_step and not stream.lost and stream.pos >= 1243769:
            stream.lost = clock_step
            raster.note_capture_step(clock_step, at=1204096)

    def capture(end):
        part = take(end)
        step()
        return part

    stream.take_until = capture
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = opening
    tx.p4_probe.values = (7, 38)
    for option in ('p4_data', 'p4_normal_ack', 'p4_first_ack', 'p4_chain_reset',
                   'p4_train_policy', 'p4_word_render'):
        setattr(tx.p4_link_options, option, recorded['config'][option])
    tx.p4_link_options.p4_link_timeout = (len(stream.audio) - stream.pos) / FS
    received, machines = [], []
    tx.p4_link_host.deliver = received.append
    receiver = tx.sessrx.p4

    def read(audio, origin, *, partial=False, **kwargs):
        result = []
        for event in events:
            available, obs = event
            if obs is None or stream.pos < available:
                continue
            if partial and (obs.kind == Kind.WORD and not obs.provisional
                            or obs.kind == Kind.NORMAL and receiver.clock.expects == Expect.WORD):
                continue
            result.append(receiver.register(obs))
            event[1] = None
        return result

    receiver.read_partial = lambda *a, **kw: read(*a, partial=True, **kw)
    receiver.read_window = read
    receiver.refine = lambda **kw: []
    def read_repeat_answer(*args, **kwargs):
        result = []
        for event in repeat_answers:
            available, obs = event
            if obs is not None and stream.pos >= available:
                result.append(receiver.register(replace(
                    obs, unexpected=obs.word not in receiver.expected_words)))
                event[1] = None
        return result

    receiver.read_repeat_answer = read_repeat_answer
    receiver.read_turn_word = lambda *a, **kw: []
    key = tx._tx

    def emit(audio, what):
        key(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)
        step()

    tx._tx = emit
    with ExitStack() as stack:
        declared(stack, stream)
        init = p4turn.P4Turn.__init__

        def remember(machine, *args, **kwargs):
            init(machine, *args, **kwargs)
            machines.append(machine)

        stack.enter_context(patch.object(p4turn.P4Turn, '__init__', remember))
        onair._run_p4_link(tx, stream, raster)
    assert stream.lost == clock_step and raster.anchor == 2770
    return tx.p4_probe, machines[0], received


@pytest.mark.parametrize('clock_step', [0, 188])
def test_c7eea602_measured_opening_keys_twelve_unread_and_empty_answer_slots(clock_step):
    probe, machine, received = replay(clock_step)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert len(keys) >= 13
    for n, key in enumerate(keys[:13]):
        assert abs(key['at'] - (FIRST_ANSWER + n * CYCLE)) < round(.020 * FS)
        assert (key['kind'], key['word'], key['purpose'], key['state']) == (
            Kind.WORD, 'V27', 'repeat-request', p4turn.State.ISS_LADDER)
        assert key['ack_identity'] is None and not key['current_slot_accepted']
        assert any(e.get('word') == 'V27' and e['audio_start'] == key['at']
                   for e in probe.emissions)
    slots = [e for e in probe.link_events if e['event'] == 'Decision'
             and 26 * FS - 1000 <= e['at'] < 40 * FS]
    assert len(slots) == 12 and all(e['expected'] == 'packet' for e in slots)
    assert sum(e['registrations'] == 0 for e in slots) >= 4
    assert machine.first_body and machine._ack_chain is None
    assert machine._opening_answer_head == HEAD
    assert not machine._accepted_roots and machine.adapter._source_counter is None
    assert received == []


@pytest.mark.parametrize('clock_step', [0, 188])
def test_c7eea602_unread_repeats_preserve_crc_ack_acceptance(clock_step):
    probe, machine, received = replay(clock_step, resolve=True)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    before = [e for e in keys if e['at'] < FIRST_ANSWER + 13 * CYCLE - 1000]
    assert len(before) == 13
    assert all(e['word'] == 'V27' and e['ack_identity'] is None
               and not e['current_slot_accepted'] for e in before)
    ack = next(e for e in keys if e['ack_identity'] is not None)
    assert abs(ack['at'] - (FIRST_ANSWER + 13 * CYCLE)) < round(.020 * FS)
    assert (ack['word'], ack['state'], ack['current_slot_accepted']) == (
        'X27', p4turn.State.IRS_ANSWER, True)
    assert not machine.first_body and not machine._owes_opening_answer()
    assert machine._ack_chain == (0, 'X27')
    assert received == [b'greeting']


@pytest.mark.parametrize('clock_step', [0, 188])
def test_c7eea602_measured_opening_uses_repeat_reader_to_take_v27_run(clock_step):
    probe, machine, received = replay(clock_step, grant_run=True)
    turn = next(e for e in probe.link_events if e['event'] == 'turn')
    assert turn['at'] == FIRST_ANSWER + 12 * CYCLE + round(.935 * FS)
    assert turn['word'] == 'V27'
    assert any(e['event'] == 'Keyed' and e['at'] > turn['at']
               and e['purpose'] != 'repeat-request' for e in probe.link_events)
    assert not machine._opening and not machine._owes_opening_answer()
    assert machine._opening_answer_head is machine._opening_breakin_head is None
    assert received == []


def seed_unread_opening(extent, v38_sent):
    m, _ = machine()
    values = (7, 38) if v38_sent else (7,)
    m.seed_opening([dict(audio_start=i * CYCLE, value=value)
                    for i, value in enumerate(values)], [], values=(7, 38))
    at = (len(values) - 1) * CYCLE + round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=extent), now=due - m.lead)
    proposal = m.decide(due - m.lead)
    assert proposal is not None
    assert (proposal.kind, proposal.word, proposal.purpose, proposal.stream_sample) == (
        Kind.WORD, 'V27', 'repeat-request', due)
    assert proposal.ack_identity is None and not proposal.current_slot_accepted
    assert m.keyed() == proposal
    return m, at


@pytest.mark.parametrize('extent', [None, .796])
@pytest.mark.parametrize('wait_word,train_policy', [
    ('X27', 'repeat'), ('Z27', 'passive'), ('W27', 'passive'),
])
def test_opening_answer_retires_wait_and_train_suppression(extent, wait_word, train_policy):
    m, _ = machine(train_policy=train_policy)
    m.seed_opening([dict(audio_start=0, value=7)], [], values=(7, 38))
    if wait_word != 'W27':
        m._short(CYCLE, 1)
        m.keyed()
    root = m.last.stream_sample
    receiver = P4Receiver(FS, admitted=True, breakin=True)
    receiver.note_emission(Emission(
        Kind.SHORT, Role.ISS, root, .758, train=True,
        train_words=frozenset(('X27', 'Z27', 'Y27')) if wait_word != 'W27' else None))
    at = root + round(.935 * FS)
    m.observe(receiver.register(word(wait_word, at).observation), now=at + round(.3 * FS))
    assert m._train_active if wait_word == 'W27' else m._opening_wait
    at = root + CYCLE + round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(receiver.register(word('Y27', at, extent=extent).observation), now=due - m.lead)
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    for slot in range(1, 17):
        at += CYCLE
        due += CYCLE
        if slot % 2:
            m.silence(due - m.lead, answer_due=due)
        else:
            incoming = body(at)
            m.observe(replace(incoming, observation=replace(
                incoming.observation, kind=Kind.NORMAL, frame=None)),
                now=at + round(.810 * FS))
        proposal = m.decide(due - m.lead)
        assert proposal is not None, (wait_word, extent, slot, m.reason)
        assert (proposal.stream_sample, proposal.word, proposal.purpose) == (
            due, 'V27', 'repeat-request')
        assert proposal.ack_identity is None and not proposal.current_slot_accepted
        assert m.can_key(proposal) and m.keyed() == proposal
        assert m.state == p4turn.State.ISS_LADDER and m.first_body
        assert m._ack_chain is None and not m._accepted_roots
    assert not m._opening_wait and not m._train_active


@pytest.mark.parametrize('extent', [None, .796])
@pytest.mark.parametrize('v38_sent', [False, True])
def test_opening_answer_resolves_through_v27_grant_run(extent, v38_sent):
    m, head = seed_unread_opening(extent, v38_sent)
    assert 'V27' in m.expected_words()
    first_due = head + round(.920 * FS)
    for slot in range(2):
        at = first_due + round(.935 * FS) + slot * CYCLE
        m.observe(word('V27', at, responds_to=first_due), now=at + round(.300 * FS))
        if slot == 0:
            assert m._opening and not any(e['event'] == 'turn' for e in m.link_events)
    proposal = m.decide(at + round(.300 * FS))
    assert proposal is not None and proposal.purpose != 'repeat-request'
    assert any(e['event'] == 'turn' and e['at'] == at for e in m.link_events)
    m.keyed()
    assert not m._opening and not m._owes_opening_answer()
    assert not m._repeating_opening_breakin()
    assert m._opening_answer_head is m._opening_unread_head is m._opening_breakin_head is None


@pytest.mark.parametrize('extent', [None, .796])
@pytest.mark.parametrize('v38_sent', [False, True])
@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.BODY])
@pytest.mark.parametrize('slots', [3, 8, 16])
@pytest.mark.parametrize('clock_step', [0, 188])
def test_synthetic_opening_unread_slots_always_key_repeat(
        extent, v38_sent, kind, slots, clock_step):
    m, head = seed_unread_opening(extent, v38_sent)
    first_due = head + round(.920 * FS)
    raster = onair._MasterGrid(first_due, CYCLE, 0,
                              packet_n=36000, cs_n=12000, d_max_n=4800)
    stream = Stream(np.zeros(head + (slots + 2) * CYCLE, np.float32))
    stamp_step = 0
    stream.sample_now = lambda: stream.pos + stamp_step
    ack_state = (m._ack_chain, m._last_ack, m.acked_counter, m.counter,
                 m.adapter._source_counter)
    keyed = []
    for slot in range(1, slots + 1):
        at = head + slot * CYCLE
        due = first_due + slot * CYCLE
        if slot == (slots + 1) // 2:
            stamp_step = clock_step
            if clock_step:
                raster.note_capture_step(clock_step, at=at)
        incoming = body(at)
        incoming = replace(incoming, observation=replace(
            incoming.observation, kind=kind, frame=None))
        stream.take_until(at + round(.810 * FS))
        m.observe(incoming, now=stream.sample_now())
        stream.take_until(due - m.lead)
        proposal = m.decide(stream.sample_now())
        assert proposal is not None, (extent, v38_sent, kind, slot, stamp_step)
        assert (proposal.stream_sample, proposal.kind, proposal.word, proposal.purpose) == (
            raster.boundary(slot), Kind.WORD, 'V27', 'repeat-request')
        assert proposal.ack_identity is None and not proposal.current_slot_accepted
        assert proposal.accepted_target is None
        assert stream.sample_now() + 1796 < due
        assert m.can_key(proposal)
        keyed.append(m.keyed())
        assert m.state == p4turn.State.ISS_LADDER and m._opening and m.first_body
        assert (m._ack_chain, m._last_ack, m.acked_counter, m.counter,
                m.adapter._source_counter) == ack_state
        assert not m._accepted_roots
    assert [key.stream_sample for key in keyed] == [
        first_due + slot * CYCLE for slot in range(1, slots + 1)]
    assert raster.anchor == first_due


@pytest.mark.parametrize('extent', [None, .796])
@pytest.mark.parametrize('v38_sent', [False, True])
@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
def test_synthetic_opening_repeat_never_keys_over_long_peer_span(extent, v38_sent, kind):
    m, head = seed_unread_opening(extent, v38_sent)
    at = head + CYCLE
    due = at + round(.920 * FS)
    m.silence(due - m.lead, answer_due=due)
    withdrawn = m.decide(due - m.lead)
    assert withdrawn is not None and withdrawn.purpose == 'repeat-request'
    incoming = body(at)
    incoming = replace(incoming, observation=replace(
        incoming.observation, kind=kind, frame=None, duration_s=3.355))
    m.observe(incoming, now=due - m.lead + 1)
    assert not m.can_key(withdrawn)
    for slot in range(2):
        answer_due = due + slot * CYCLE
        assert at < answer_due < at + round(3.355 * FS)
        now = answer_due - m.lead + 1
        assert m.decide(now) is None
        m.silence(now, answer_due=answer_due)
        assert m.decide(now) is None
    assert m._repeating_opening_breakin() or m._owes_opening_answer()
    assert m._ack_chain is None and m._last_ack is None and m.first_body


@pytest.mark.parametrize('extent', [None, .796])
@pytest.mark.parametrize('v38_sent', [False, True])
@pytest.mark.parametrize('resolution', ['normal-crc', 'body-crc', 'body-grant', 'bare-grant'])
def test_synthetic_opening_resolution_clears_repeat_obligation(extent, v38_sent, resolution):
    m, head = seed_unread_opening(extent, v38_sent)
    for slot in range(1, 4):
        at = head + slot * CYCLE
        incoming = body(at)
        m.observe(replace(incoming, observation=replace(
            incoming.observation, kind=Kind.NORMAL, frame=None)), now=at + round(.810 * FS))
        proposal = m.decide(at + round(.920 * FS) - m.lead)
        assert proposal is not None and proposal.purpose == 'repeat-request'
        assert m.keyed().word == 'V27'
    at = head + 4 * CYCLE
    due = at + round(.920 * FS)
    incoming = (word('Y27', at, extent=.245) if resolution == 'bare-grant'
                else body(at, b'', 0x40) if resolution == 'body-grant'
                else ack_frame(at, b'resolved', 0,
                               Kind.BODY if resolution == 'body-crc' else Kind.NORMAL))
    m.observe(incoming, now=at + round(.810 * FS))
    proposal = m.decide(due - m.lead)
    assert proposal is not None and proposal.stream_sample == due
    assert proposal.purpose != 'repeat-request'
    if resolution.endswith('grant'):
        assert (proposal.kind, proposal.status, proposal.state) == (
            Kind.BODY, 0x40, p4turn.State.ISS_GRANT)
    else:
        assert (proposal.kind, proposal.word, proposal.state) == (
            Kind.WORD, 'X27', p4turn.State.IRS_ANSWER)
        assert proposal.ack_identity is not None and proposal.current_slot_accepted
    m.keyed()
    assert not m._owes_opening_answer()
    assert not m._unread_opening_breakin() and not m._repeating_opening_breakin()
    assert m._opening_answer_head is m._opening_unread_head is m._opening_breakin_head is None
    assert not m._opening
