# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Post-T27 trial credit: S2 tape and explicitly inferred body cases. W27
opens no trial (row 10, S2 37.460-44.960)."""
from functools import cache
import json

import pytest

from hfmodem.shrike import compress, p4waveforms
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4turn import sender_reaction
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_t27_forms_1213 import answer
from hfmodem.tests.shrike.test_p4turn import FS, machine, word

# S2 67.460/71.210, EVIDENCE.md's CRC-valid 203-byte field. The retained
# p4-climb/corpus-refined.json additionally recovers 74.960 c1/0x61.
S2 = bytes.fromhex(
    '450030303030303000020043f237020000ecf57a1c7c6d67177fc4de7afafd1c7e0f97c1cdcce5b0fda01f1c7c2c1c7d'
    'f5ed870b77bda3aea77d56a7028d4e1c7dada5b82ff2a01795feb3f94e7d7df325f4a77f7f9a556ce34e64901b75afed'
    '4ff2485000bc3dfb67b1ddb758af06928c35735ebe05fc8b95625c41992d480fbbed633564db48443bdcea2146e8f3a0'
    '3e4212584bde7b3fd244cdcdb7290ad25a82168287f0a66cc77032998b0ffa61d7339b112b8f8121be693c64d2744d37'
    '9c0aa5129f131c7e48e34f'
)
RECORDS = {
    '204254': 'onair-20261216T204254111341Z-a8a4d746-5071-40d2-88fb-2f7135c6a05d',
    '205103': 'onair-20261216T205103911112Z-e8ae3d5e-76ce-4219-88e3-226a08de667d',
    '205802': 'onair-20261216T205802606609Z-e8911d0d-18d2-496b-889f-3fc6e7fbccb7',
    '142452': 'onair-20261217T142452182775Z-f4739c08-2bfa-4341-a19b-94d0e965e98d',
    '153631': 'onair-20261217T153631074387Z-ec50a611-4d8d-4d2b-aa92-fef65bad49cb',
    '183559': 'onair-20261217T183559234837Z-3d7c2525-9298-4a19-bb74-f7f675f033a5',
}


def queue_wire(queue, wire):
    queue.on_host_data(compress.Supervisor().feed(wire))
    assert bytes(queue._outbuf) == wire


def respond(turn, name, onset, partial):
    target = turn.last
    at = round(onset*FS)
    early = word(name, at, partial=partial, responds_to=target.stream_sample)
    turn.observe(early, now=at+round((.215 if partial else .245)*FS))
    if turn._next is None:
        turn.silence(turn._own_slot()-turn.lead)
    following = turn.keyed()
    if partial:
        turn.observe(word(name, at, outcome=Registered.CONFIRMED,
            replaced=early.observation, answered=following.stream_sample,
            responds_to=target.stream_sample), now=following.stream_sample+round(.020*FS))
    return following


def check_cut(packet, level, counter, source, at):
    assert (packet.kind, packet.level, packet.status & 3, packet.payload) == (
        Kind.LONG, level, counter, source)
    assert packet.stream_sample/FS == pytest.approx(at, abs=.015)


@pytest.mark.parametrize('partial', [False, True])
def test_s2_63_to_86_trial_rejection_retains_c1_and_exact_source_prefixes(partial):
    # Tape-backed long-to-long trial: V63.382 -> T67.134 -> T70.882 ->
    # X74.632 rejects; X78.382 holds, Z82.132 lowers, X85.882 takes.
    turn, queue = machine(data='long', long_level=4, normal_long=True,
        breakin='stock', long_answer_offset=3.425)
    previous = b'P'*141  # 63.710 source is unread; no invented tape bytes.
    queue_wire(queue, previous+S2+b'next'*100)
    turn._first_data = False
    turn._heard = 'V27'
    turn._data(round(63.710*FS))
    turn.keyed()
    trial = respond(turn, 'T27', 67.1345, partial)
    check_cut(trial, 5, 1, S2, 67.460)
    assert trial.status == 0x61 and queue.tx_acked_bytes == 141
    repeated = respond(turn, 'T27', 70.8822, partial)
    check_cut(repeated, 5, 1, S2, 71.210)
    assert repeated.repeat and queue.tx_acked_bytes == 141
    reachable = p4waveforms.reachable_keys(turn)
    rejected = respond(turn, 'X27', 74.6322, partial)
    check_cut(rejected, 4, 1, S2[:141], 74.960)
    assert rejected.status == 0x61 and not rejected.repeat
    assert queue.tx_acked_bytes == 141 and turn.counter == 1
    assert turn.outbox.inflight+bytes(queue._outbuf) == S2+b'next'*100
    assert p4waveforms.cache_key(rejected.kind, level=4, payload=rejected.payload,
        status=rejected.status) in reachable
    repeated = respond(turn, 'X27', 78.382, partial)
    check_cut(repeated, 4, 1, S2[:141], 78.712)
    assert repeated.repeat and queue.tx_acked_bytes == 141
    lower = respond(turn, 'Z27', 82.132, partial)
    check_cut(lower, 3, 1, S2[:69], 82.470)
    assert lower.status == 0x61 and queue.tx_acked_bytes == 141
    next_packet = respond(turn, 'X27', 85.8817, partial)
    check_cut(next_packet, 3, 2, S2[69:138], 86.210)
    assert next_packet.status == 0x62 and queue.tx_acked_bytes == 210
    # The independent byte reference must not count X74.632 as a take either.
    from hfmodem.tests.shrike.ledger import Packet, Word, committed
    packets = [Packet.proposal(p) for p in turn._emissions.values()]
    words = [Word(r.observation.stream_sample, r.observation.word, r.responds_to)
             for r in turn.events if r.observation.kind == Kind.WORD
             and not r.observation.provisional]
    assert committed(packets, words, previous='V27')[0] == previous+S2[:69]


@cache
def flight(prefix):
    path = require_input(OPERATOR_DATA / 'captures' / RECORDS[prefix] / 'p4-probe.json')
    return json.loads(path.read_text())


def held_w27(prefix, body_at, take_at, key_at, partial):
    probe = flight(prefix)
    body = next(e for e in probe['emissions'] if abs(e['audio_start']/FS-body_at)<.001)
    fields = [e for e in probe['emissions'] if e.get('payload')
        and body['audio_start'] < e['audio_start'] <= round(key_at*FS)]
    c1 = bytes.fromhex(fields[0]['payload'])
    flown = fields[-1]
    successor = bytes.fromhex(flown['payload'])
    assert (flown['kind'], flown['level'], flown['status'] & 3) == (Kind.LONG, 4, 2)
    assert flown['audio_start'] == round(key_at*FS)
    assert len(bytes.fromhex(body['payload'])) == 31
    wire = bytes.fromhex(body['payload'])+c1+successor+b'tail'*100
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425)
    queue_wire(queue, wire)
    turn._begin_data_turn(body['audio_start'])
    turn.keyed()
    words = [h for h in probe['heard'] if h['kind'] == Kind.WORD
        and not h['provisional'] and body['audio_start'] < h['onset_sample'] <= round(take_at*FS)+1]
    assert [h['word'] for h in words] == ['W27']*4+['X27']
    for h in words[:-1]:
        rung = respond(turn, h['word'], h['onset_sample']/FS, partial)
    assert (rung.kind, rung.value, rung.header) == (Kind.SHORT, 8, 'A')
    assert rung.stream_sample == body['audio_start'] + 4*round(1.25*FS)
    return turn, queue, wire, words[-1]


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('prefix,body_at,take_at,key_at', [
    ('142452', 47.542563, 55.967771, 56.292563),
    ('183559', 33.786458, 42.211000, 42.536458),
])
def test_first_body_w27_held_through_the_cap_announces_c1_down(
        prefix, body_at, take_at, key_at, partial):
    # Rows 10/12. The recorded X27 answered a long. The v8 answer is due at +0.925 s.
    turn, queue, wire, take = held_w27(prefix, body_at, take_at, key_at, partial)
    rung = turn.last
    cut = respond(turn, take['word'], rung.stream_sample/FS+.925, partial)
    assert (cut.kind, cut.value, cut.header) == (Kind.SHORT, 59, 'A')
    assert cut.stream_sample == rung.stream_sample + round(1.25*FS)
    assert queue.tx_acked_bytes == 31
    assert turn.outbox.inflight+bytes(queue._outbuf) == wire[31:]
    sl4 = respond(turn, 'U27', cut.stream_sample/FS+.925, partial)
    assert (sl4.kind, sl4.level, sl4.status & 3, sl4.payload) == (Kind.LONG, 4, 3, wire[31:172])


def test_x27_in_the_long_answer_slot_does_not_take_v8():
    key_at = 56.292563
    turn, queue, wire, take = held_w27('142452', 47.542563, 55.967771, key_at, False)
    rung = turn.last
    at = take['onset_sample']
    turn.observe(word(take['word'], at, responds_to=rung.stream_sample), now=at+round(.245*FS))
    assert turn._next is None and turn._heard == 'W27'
    turn.silence(round(key_at*FS)-turn.lead)
    repeat = turn.keyed()
    assert (repeat.kind, repeat.value, repeat.header, repeat.stream_sample) == (
        Kind.SHORT, 8, 'B', round(key_at*FS))
    assert queue.tx_acked_bytes == 31
    assert turn.outbox.inflight+bytes(queue._outbuf) == wire[31:]


@pytest.mark.parametrize('partial', [False, True])
def test_first_body_t27_trial_refused_by_x27_announces_the_sl6_c1_down(partial):
    # Class B, row 15: VE3KPG-40 12-17 15:36Z flew c1 as an SL5 long at
    # 75.642 and the peer never read it; the body step is S1 88.680's SL6
    # short (k0003 1486.810, S2 4.362: T27 to a short draws the next short
    # form). Inference: rows 13/33 make V27 the take, so X27 refuses as at
    # S2 74.632; the refused normal goes behind v8 and v59 (row 12).
    # The X27 sits on c1's answer slot; the flight's 82.818 answered the long.
    probe = flight('153631')
    body = next(e for e in probe['emissions'] if abs(e['audio_start']/FS-74.392250) < .001)
    flown = next(e for e in probe['emissions'] if abs(e['audio_start']/FS-75.642250) < .001)
    assert (flown['kind'], flown['status']) == (Kind.LONG, 0x61)
    trial = bytes.fromhex(flown['payload'])
    wire = bytes.fromhex(body['payload'])+trial+b'tail'*100
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425)
    queue_wire(queue, wire)
    turn._begin_data_turn(body['audio_start'])
    turn.keyed()
    t27 = next(h for h in probe['heard'] if h['kind'] == Kind.WORD and not h['provisional']
               and body['audio_start'] < h['onset_sample'])
    assert t27['word'] == 'T27'
    c1 = respond(turn, 'T27', t27['onset_sample']/FS, partial)
    assert (c1.kind, c1.level, c1.status, c1.payload) == (Kind.NORMAL, 6, 1, trial[:84])
    assert c1.stream_sample == flown['audio_start']
    cut = respond(turn, 'X27', c1.stream_sample/FS+.925, partial)
    assert (cut.kind, cut.value, cut.header) == (Kind.SHORT, 8, 'A')
    assert cut.stream_sample == c1.stream_sample+round(1.25*FS)
    assert queue.tx_acked_bytes == 31
    assert turn.outbox.inflight+bytes(queue._outbuf) == wire[31:]
    assert respond(turn, 'V27', cut.stream_sample/FS+.925, partial).value == 59
    sl4 = respond(turn, 'U27', turn.last.stream_sample/FS+.925, partial)
    assert (sl4.kind, sl4.level, sl4.status, sl4.payload) == (Kind.LONG, 4, 3, trial[:141])
    assert queue.tx_acked_bytes == 31


@pytest.mark.parametrize('counter', range(4))
@pytest.mark.parametrize('plain', ['X27', 'V27'])
@pytest.mark.parametrize('step', ['T27', 'W27'])
@pytest.mark.parametrize('partial', [False, True])
def test_the_saved_plain_word_takes_after_a_step(counter, plain, step, partial):
    # T27 saved-X progress is taped at k0003 and S2 86-94. After W27 the
    # same plain word takes as any changed word does (S2 41.220).
    turn, queue = machine(data='long', long_level=3, breakin='stock')
    queue.on_host_data(b'A'*800)
    turn._first_data = False
    turn._heard = plain
    turn.counter = counter
    turn._data(10*FS)
    first = turn.keyed()
    trial = answer(turn, step, partial)
    before = queue.tx_acked_bytes
    taken = answer(turn, plain, partial)
    assert queue.tx_acked_bytes == before+len(trial.payload)
    assert taken.status & 3 == turn.counter == (counter+2) % 4
    assert queue.tx_acked_bytes == len(first.payload)+len(trial.payload)
    ordinary = answer(turn, 'V27' if plain == 'X27' else 'X27', partial)
    assert ordinary.status & 3 == turn.counter == (counter+3) % 4
    assert queue.tx_acked_bytes == len(first.payload)+len(trial.payload)+len(taken.payload)


@pytest.mark.parametrize('plain', ['X27', 'V27'])
def test_classifier_trial_has_one_credit_decision(plain):
    opposite = 'V27' if plain == 'X27' else 'X27'
    assert sender_reaction('T27', plain, plain) == 'advance'
    assert sender_reaction('T27', 'T27', plain) == 'repeat'
    assert sender_reaction('T27', opposite, plain) == 'reform'
    assert sender_reaction(opposite, plain) == 'advance'
    # Row 10, S2 37.460 -> 41.220 -> 44.960: no trial after W27.
    assert sender_reaction('W27', plain) == sender_reaction('W27', opposite) == 'advance'


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('prefix,start', [
    ('204254', 34.390563),
    ('205103', 45.691333),
    ('205802', 31.940833),
])
def test_dec16_successful_sends_keep_the_flown_bytes_counters_and_forms(prefix, start, partial):
    probe = flight(prefix)
    first = next(e for e in probe['emissions'] if abs(e['audio_start']/FS-start)<.001)
    rows = [e for e in probe['emissions'] if e.get('payload')
            and first['audio_start'] <= e['audio_start'] <= first['audio_start']+round(8*FS)][:3]
    wire = b''.join(bytes.fromhex(e['payload']) for e in rows)
    turn, queue = machine(data='long' if prefix == '204254' else 'chirp',
        breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    queue_wire(queue, wire)
    if prefix == '204254':
        turn._begin_data_turn(first['audio_start'])
    else:
        turn._first_data, turn.counter, turn._heard = False, 1, 'U27'
        turn._data(first['audio_start'])
    packet = turn.keyed()
    for i, row in enumerate(rows):
        assert (packet.kind, packet.level, packet.status, packet.payload) == (
            Kind(row['kind']), row.get('level'), row['status'], bytes.fromhex(row['payload']))
        assert packet.stream_sample/FS == pytest.approx(row['audio_start']/FS, abs=.001)
        if i < 2:
            h = next(h for h in probe['heard'] if h.get('responds_to') == row['audio_start']
                     and h['kind'] == Kind.WORD and not h['provisional'])
            packet = respond(turn, h['word'], h['onset_sample']/FS, partial)
    assert queue.tx_acked_bytes == sum(len(bytes.fromhex(e['payload'])) for e in rows[:2])
    assert turn.counter == (2 if prefix == '204254' else 3)


@pytest.mark.parametrize('partial', [False, True])
def test_k0003_x_t_x_climb_progress_keeps_the_saved_x_success_word(partial):
    # k0003 1506.488 SL3 -> 1510.238 SL4 -> 1513.988 SL4. The
    # field bytes here are synthetic; the taped X -> T -> X progress is not.
    turn, queue = machine(data='long', long_level=3, breakin='stock')
    source = b'0123456789'*80
    queue.on_host_data(source)
    turn._first_data, turn.counter, turn._heard = False, 2, 'X27'
    turn._data(round(1506.488*FS))
    first = turn.keyed()
    trial = answer(turn, 'T27', partial)
    assert (trial.level, trial.status & 3, trial.payload) == (4, 3, source[69:210])
    taken = answer(turn, 'X27', partial)
    assert (taken.level, taken.status & 3, taken.payload) == (4, 0, source[210:351])
    assert queue.tx_acked_bytes == 210 and first.payload == source[:69]


@pytest.mark.parametrize('word_name', ['X27', 'V27'])
def test_provisional_rejection_expiry_inference_cannot_credit_the_full_trial(word_name):
    # Inference: local confirmation loss is untaped. The recut owns only
    # 141 bytes, never the rejected 203, even if its own answer arrives.
    turn, queue = machine(data='long', long_level=4, normal_long=True, breakin='stock')
    source = b'A'*141+b'B'*203+b'C'*300
    queue.on_host_data(source)
    turn._first_data, turn._heard = False, 'V27'
    turn._data(10*FS)
    turn.keyed()
    trial = answer(turn, 'T27')
    at = trial.stream_sample+round(3.4*FS)
    early = word('X27', at, partial=True, responds_to=trial.stream_sample)
    turn.observe(early, now=at+round(.215*FS))
    recut = turn.keyed()
    assert recut.level == 4 and recut.payload == b'B'*141
    turn.observe(word('X27', at, outcome=Registered.EXPIRED,
        replaced=early.observation, answered=recut.stream_sample,
        responds_to=trial.stream_sample), now=recut.stream_sample+1000)
    assert queue.tx_acked_bytes == 141 and turn.counter == 1
    next_at = recut.stream_sample+round(3.4*FS)
    turn.observe(word(word_name, next_at, responds_to=recut.stream_sample), now=next_at+12000)
    assert queue.tx_acked_bytes == (282 if word_name == 'V27' else 141)
    assert turn.counter == (2 if word_name == 'V27' else 1)
    assert turn.outbox.inflight+bytes(queue._outbuf) == source[queue.tx_acked_bytes:]


@pytest.mark.parametrize('partial', [False, True])
def test_empty_w27_successor_leaves_no_trial_to_refuse_later_source(partial):
    # W27 opens no trial (S2 37.460-44.960), so the next ordinary changed
    # X27 takes newly queued source behind the empty successor.
    turn, queue = machine(data='long', breakin='stock')
    queue.on_host_data(b'A'*31)
    turn._begin_data_turn(10*FS)
    turn.keyed()
    empty = answer(turn, 'W27', partial)
    assert (empty.kind, empty.status, empty.payload) == (Kind.NORMAL, 0x41, b'')
    queue.on_host_data(b'B'*80)
    next_packet = answer(turn, 'V27')
    assert next_packet.status & 3 == 2 and next_packet.payload == b'B'*40
    assert queue.tx_acked_bytes == 31 and turn._trial_success is None
    answer(turn, 'X27', partial)
    assert queue.tx_acked_bytes == 71 and turn.counter == 3
