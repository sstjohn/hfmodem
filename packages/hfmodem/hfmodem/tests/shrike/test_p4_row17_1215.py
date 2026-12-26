# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import compress, onair, p4waveforms
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.shrike.p4turn import announcing, short_counter
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_firstbody_1215 import complete_pending
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_t27_forms_1213 import answer
from hfmodem.tests.shrike.test_p4turn import FS, machine
from hfmodem.winlink.message import Message
from hfmodem.winlink.session import B2FSession, _Outbound

RECORD = 'onair-20261216T151506232152Z-a118467b-c7aa-4739-a86b-3d005e5237df'
ARM = 'pactor-p4-bench-ws8eoc-40-force-20261216T151505Z-p4-mail-replica--a118467b-c7aa-4739-a86b-3d005e5237df'
POLICIES = ('up', 'same', 'announce', 'long')


@cache
def flight():
    capture = OPERATOR_DATA / 'captures' / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', complete_pending):
        audio, sent = arms.tape(capture), arms.tape(capture, 'submitted-tx.json')
    return probe, audio, sent


@cache
def row17():
    probe, audio, sent = flight()
    short = next(e for e in probe['emissions'] if e['audio_start'] == 2550543)
    long = next(e for e in probe['emissions'] if e['audio_start'] == 2610543)
    field = decode(sent, short['output_enqueue_sample'], Kind.NORMAL, previous=2)
    assert (field.frame.status.byte, field.frame.data, field.header) == (
        3, bytes.fromhex(short['payload']), 'A')
    following = decode(sent, long['output_enqueue_sample'], Kind.LONG, previous=3)
    assert (following.frame.status.byte, following.frame.data) == (0x60, bytes.fromhex(long['payload']))
    obs = read_word(audio, n(54.060875), 0.)
    assert obs.word == 'T27' and not obs.weak and not obs.provisional
    message = OPERATOR_DATA / 'working/pactor/arms' / ARM / 'delivery.b2f'
    body = bytearray()
    B2FSession('W9SSJ')._send_body(_Outbound(Message.parse(require_input(message).read_bytes())), 0, body)
    wire = compress.transparent(bytes(body))
    offset = wire.index(field.frame.data)
    wire = wire[offset:]
    assert wire[40:243] == following.frame.data and len(wire) > 243
    return short, long, obs, wire


def sender(policy=None):
    short, _, _, wire = row17()
    options = {} if policy is None else dict(after_t27_normal_short=policy)
    turn, queue = machine(data='body', normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, **options)
    queue.on_host_data(compress.Supervisor().feed(wire))
    turn._first_data = False
    turn._heard = 'X27'
    turn.counter = 3
    turn._data(short['audio_start'])
    first = turn.keyed()
    assert (first.kind, first.status, first.payload) == (Kind.NORMAL, 3, wire[:40])
    return turn, queue


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('policy', POLICIES)
def test_ws8eoc_1515_row17_first_key_and_neighbours(policy, partial):
    # Row 17 has no SCS sender tape. WS8EOC 12-16 15:15Z supplies c3,
    # changed T27 54.061 and the flown SL5 long; `policy` selects
    # S1 88.680's SL6 short, row 1's same form or row 4's SL4 announcement.
    turn, queue = sender(None if policy == 'up' else policy)
    reachable = p4waveforms.reachable_keys(turn)
    packet = heard(turn, row17()[2], partial)
    wire = row17()[3]
    assert packet.stream_sample == row17()[1]['audio_start'] == 2610543
    assert queue.tx_acked_bytes == 40
    assert packet.header == 'A' and not packet.repeat
    if policy == 'announce':
        assert (packet.kind, packet.value, short_counter(packet.value)) == (
            Kind.SHORT, announcing(4, 0), 0)
        assert not turn.outbox.inflight
    else:
        kind, level, status, capacity = {
            'up': (Kind.NORMAL, 6, 0, 84), 'same': (Kind.NORMAL, None, 0, 40),
            'long': (Kind.LONG, 5, 0x60, 203)}[policy]
        assert (packet.kind, packet.level, packet.status, packet.payload) == (
            kind, level, status, wire[40:40+capacity])
    assert p4waveforms.cache_key(packet.kind, packet.word, packet.value, packet.header,
        packet.payload, packet.status, packet.repeat, packet.chirp_slot, packet.level) in reachable
    repeated = replace(packet, header='A' if policy == 'long' else 'B', repeat=policy == 'long')
    assert p4waveforms.cache_key(repeated.kind, repeated.word, repeated.value, repeated.header,
        repeated.payload, repeated.status, repeated.repeat, repeated.chirp_slot, repeated.level) in reachable

    # Row 1: the recorded X27 at 53.136's preceding short answer still
    # advances in an SL5 normal short under every row-17 policy.
    probe, audio, _ = flight()
    previous = next(e for e in probe['emissions'] if e['audio_start'] == 2490543)
    x = read_word(audio, n(52.811), 0.)
    assert x.word == 'X27'
    neighbour, _ = machine(data='body', after_t27_normal_short=policy,
                           answer_offset=.925, breakin='stock')
    neighbour.outbox.arq.on_host_data(compress.Supervisor().feed(bytes.fromhex(previous['payload']) + wire))
    neighbour._first_data = False
    neighbour._heard, neighbour.counter = 'V27', 2
    neighbour._data(previous['audio_start'])
    neighbour.keyed()
    taken = heard(neighbour, x, partial)
    assert (taken.kind, taken.level, taken.status, taken.header, taken.payload) == (
        Kind.NORMAL, None, 3, 'A', wire[:40])
    assert taken.stream_sample == 2550543

    # Row 9: the retained S2 86.210/T27/89.9618 fields pin SF16 -> SF8
    # under every row-17 policy; the source loan keeps exact escaped bytes.
    from hfmodem.tests.shrike.test_p4_reference_twins_1208 import tape
    from hfmodem.tests.shrike.test_p4turn import word
    stock = tape('s2-1128')
    first = next(r for r in stock if r['t'] == 86.21)
    taken_word = next(r for r in stock if r['t'] == 89.635)
    following = next(r for r in stock if r['t'] == 89.9618)
    assert (first['form'], taken_word['word'], following['form']) == ('robust', 'T27', 'sf8')
    data = bytes.fromhex(first['payload_hex'] + following['payload_hex'])
    long_turn, _ = machine(data='long', after_t27_normal_short=policy, long_level=3,
                           answer_offset=.925, long_answer_offset=3.425)
    long_turn.outbox.arq.on_host_data(compress.Supervisor().feed(data))
    long_turn._first_data, long_turn._heard, long_turn.counter = False, 'X27', 2
    long_turn._data(n(first['t']))
    original = long_turn.keyed()
    obs = word(taken_word['word'], n(taken_word['t']), responds_to=original.stream_sample).observation
    up = heard(long_turn, obs, partial)
    assert (up.kind, up.level, up.status & 3, up.payload) == (
        Kind.LONG, 4, 3, bytes.fromhex(following['payload_hex']))
    assert up.stream_sample == original.stream_sample+n(3.75)
    assert up.stream_sample/FS == pytest.approx(following['t'], abs=.003)


@pytest.mark.parametrize('name', ['Z27', 'W27'])
@pytest.mark.parametrize('partial', [False, True])
def test_sl6_refusal_announces_sl4_without_taking_bytes(name, partial):
    # S1 92.100-95.849: two short counters precede the long.
    # VE3KPG-80 12-19 05:19Z refused the unannounced SL4 cut.
    turn, queue = sender()
    raised = heard(turn, row17()[2], partial)
    before = queue.tx_acked_bytes
    wire = row17()[3]
    assert before == 40 and (raised.status, raised.payload) == (0, wire[40:124])
    for i, (reply, value) in enumerate(((name, 9), ('X27', 56)), 1):
        keys = p4waveforms.reachable_keys(turn)
        short = answer(turn, reply, partial)
        assert (short.kind, short.value, short.header, short.payload) == (Kind.SHORT, value, 'A', b'')
        assert short_counter(value) == i and short.stream_sample == raised.stream_sample+i*n(1.25)
        assert p4waveforms.cache_key(Kind.SHORT, value=value) in keys
        assert not turn.outbox.inflight and bytes(queue._outbuf) == wire[40:]
        assert queue.tx_acked_bytes == before
        if i == 1:
            # A provisional refusal keys the short before the whole word arrives.
            if partial:
                step, = [e for e in turn.link_events if e['event'] == 'step-down']
                assert (step['at'], step['below'], step['refused'], turn._heard) == (
                    short.stream_sample, 4, name == 'Z27', name)
            else:
                decisions = [e for e in turn.link_events if e['event'] == 'IssAck' and e['word'] == name]
                assert decisions[-1]['verdict'] == 'refused'
    keys = p4waveforms.reachable_keys(turn)
    lowered = answer(turn, 'U27', partial)
    assert (lowered.kind, lowered.level, lowered.status, lowered.header, lowered.payload) == (
        Kind.LONG, 4, 2, 'A', wire[40:181])
    assert lowered.stream_sample == raised.stream_sample+n(3.75)
    assert lowered.payload.startswith(raised.payload) and queue.tx_acked_bytes == before
    assert p4waveforms.cache_key(lowered.kind, header=lowered.header, level=4,
                                 payload=lowered.payload, status=lowered.status) in keys


@pytest.mark.parametrize('partial', [False, True])
def test_announcement_repeats_b_then_u27_keys_the_named_long(partial):
    # Rows 2/4: a held T27 repeats the announcer B; changed U27 selects
    # its SL4 long and counter. Row-17 entry itself is untaped policy.
    turn, _ = sender('announce')
    first = heard(turn, row17()[2], partial)
    repeated = answer(turn, 'T27', partial)
    assert (repeated.kind, repeated.value, repeated.header) == (Kind.SHORT, first.value, 'B')
    packet = answer(turn, 'U27', partial)
    assert (packet.kind, packet.level, packet.status & 3, packet.payload) == (
        Kind.LONG, 4, 0, row17()[3][40:181])
    assert packet.stream_sample == repeated.stream_sample+n(1.25)


@pytest.mark.parametrize('header', ['A', 'B'])
def test_sl6_waveform_round_trip_retains_full_84_byte_field(header):
    # S1 88.680 supplies the SL6 normal-short form; WS8EOC's refused
    # 15:15Z source supplies this recut, without a stock row-17 transition.
    turn, _ = sender()
    packet = heard(turn, row17()[2], False)
    key = p4waveforms.cache_key(packet.kind, header=header, payload=packet.payload,
                                status=packet.status, level=6)
    cache = p4waveforms.Waveforms('off')
    wave = p4waveforms.render(cache, key, FS)
    assert len(wave) == 38569 and np.isfinite(wave).all()
    rx = P4Receiver(FS, admitted=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, FS, .33, 1.25, 0.)
    obs = rx._normal(np.r_[np.zeros(n(.1)), wave, np.zeros(n(.1))], FS-n(.1))
    assert obs is not None and obs.frame is not None
    assert (obs.frame.data, obs.frame.status.byte, obs.header, obs.form) == (
        packet.payload.ljust(84, b'\x1e'), packet.status, header, 'normal-short/SL6')


@cache
def greeting():
    probe, audio, _ = flight()
    rows = [r for r in probe['heard'] if r.get('crc_ok') and r['kind'] == Kind.NORMAL
            and n(22) < r['onset_sample'] < n(25)]
    assert [r['counter'] for r in rows] == [1, 2, 3]
    result = []
    for row in rows:
        obs = decode(audio, row['onset_sample'], Kind.NORMAL, row['cfo_hz'],
                     previous=(row['counter'] - 1) % 4)
        assert (obs.frame.status.byte, obs.frame.data) == (row['status'], bytes.fromhex(row['data']))
        result.append(replace(obs, stream_sample=row['onset_sample']))
    return tuple(result)


def receive_probe(enabled, register='V27', fields=None):
    turn, queue = machine(role='irs', data='none', probe_t27_normal_short=enabled,
                          answer_offset=.925)
    turn._register = register
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    keys = []
    for obs in fields or greeting():
        due = obs.stream_sample+n(.925)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
        proposal = turn.decide(due-turn.lead)
        assert proposal.stream_sample == due
        keys.append(turn.keyed())
    return turn, queue, keys, b''.join(delivered)


@pytest.mark.parametrize('register', ['X27', 'V27'])
def test_probe_changes_only_second_clean_greeting_answer_and_preserves_ledger(register):
    # Row 17 has no SCS sender tape. WS8EOC-40 12-16 15:15Z's c1/c2/c3
    # greeting supplies clean packets; the second answer alone is the
    # opt-in changed T27 probe. Rows 1/33 and rule 3 retain every byte once.
    off, off_queue, baseline, source = receive_probe(False, register)
    on, on_queue, probed, delivered = receive_probe(True, register)
    assert baseline[1].word != 'T27' and probed[1].word == 'T27'
    assert probed[0].word != 'T27'
    assert replace(probed[1], word=baseline[1].word) == baseline[1]
    assert [probed[0], probed[2]] == [baseline[0], baseline[2]]
    assert delivered == source == b''.join(source_payload(o.frame.status, o.frame.data) for o in greeting())
    assert on_queue.tx_acked_bytes == off_queue.tx_acked_bytes == 0
    logs = [e for e in on.link_events if e['event'] == 'row17-probe']
    assert len(logs) == 1 and logs[0]['counter'] == 2 and logs[0]['word'] == 'T27'
    assert not any(e['event'].startswith('row17-probe') for e in off.link_events)
    probe, audio, _ = flight()
    following = [r for r in probe['heard'] if r['kind'] == Kind.WORD
                 and not r['provisional'] and not r['weak'] and not r['unexpected']
                 and r['onset_sample'] > greeting()[-1].stream_sample][:3]
    assert len(following) == 3
    for row in following:
        obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
        on.observe(RegisteredObservation(obs, Registered.NEW), now=obs.stream_sample+n(.25))
    next_logs = [e for e in on.link_events if e['event'] == 'row17-probe-next']
    assert len(next_logs) == 3
    assert all(set(('form', 'SL', 'counter', 'status', 'header', 'value', 'word')) <= e.keys() for e in next_logs)
    lines = list(onair._p4_detail_lines(logs + next_logs))
    assert lines[0].startswith('    [probe] row17 at ')
    assert all(line.startswith('    [probe] row17 next ') for line in lines[1:])


@pytest.mark.parametrize('flag', ['provisional', 'weak', 'unexpected', 'late_decode', 'unchecked'])
def test_probe_requires_a_checked_second_short(flag):
    # Rule 3 requires a checked take. WS8EOC's 15:15Z greeting fields
    # cannot supply a second clean packet while unchecked, late, weak
    # or provisional; row-17 probing remains untaped opt-in policy.
    turn, _ = machine(role='irs', probe_t27_normal_short=True)
    fields = greeting()
    pending = dict(receive_epoch=turn._receive_epoch, source_root=None)
    first = turn._accepted_answer(fields[0], pending, checked=True)
    turn._register = first.word
    second = turn._accepted_answer(
        fields[1] if flag == 'unchecked' else replace(fields[1], **{flag: True}),
        pending, checked=flag != 'unchecked')
    assert second.word != 'T27'
    turn._register = second.word
    third = turn._accepted_answer(fields[2], pending, checked=True)
    assert third.word != 'T27' and not turn._probe_short_used


@pytest.mark.parametrize('policy', POLICIES)
def test_row13_first_body_x27_cannot_inherit_a_previous_sl6_short(policy):
    # Row 13, WS8EOC 15:15Z 49.386 body -> X27 -> 50.636 SL5 short:
    # row-17 policy belongs to the later normal-short decision, not this body.
    # A previous SL6 turn is untaped policy history; it cannot alter row 13.
    probe, audio, sent = flight()
    row = next(e for e in probe['emissions'] if e['audio_start'] == 2370543)
    field = decode(sent, row['output_enqueue_sample'], Kind.BODY, previous=3)
    wire = source_payload(field.frame.status, field.frame.data)
    wire += b''.join(bytes.fromhex(e['payload']) for e in probe['emissions']
                     if 2370543 < e['audio_start'] <= 2550543)
    assert len(wire) == 151
    turn, queue = machine(data='body', after_t27_normal_short=policy,
                          answer_offset=.925, breakin='stock')
    queue.on_host_data(compress.Supervisor().feed(wire))
    turn.normal_level = 6
    turn._heard = 'Y27'
    turn._data(row['audio_start'], kind=Kind.BODY)
    first = turn.keyed()
    assert first.payload == wire[:31]
    x = read_word(audio, n(50.311), 0.)
    assert x.word == 'X27'
    packet = heard(turn, x, False)
    assert (packet.kind, packet.level, packet.status, packet.payload, packet.stream_sample) == (
        Kind.NORMAL, None, 1, wire[31:71], 2430543)
