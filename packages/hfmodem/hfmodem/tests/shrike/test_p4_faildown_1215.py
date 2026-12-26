# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.shrike import compress, p4waveforms
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_budget_1215 as budget
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261216T150747325965Z-5a363f32-c244-4341-8c58-1556430bb81b'


@cache
def normal_recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        audio, submitted = arms.tape(capture), arms.tape(capture, 'submitted-tx.json')
    rows = [e for e in probe['emissions'] if e.get('kind') == Kind.NORMAL
            and n(132.5) < e['audio_start'] < n(168.8)]
    assert len(rows) == 30
    assert [e['audio_start'] for e in rows] == [6361627 + i*n(1.25) for i in range(30)]
    assert [e['header'] for e in rows] == ['A'] + ['B']*29
    words = []
    for row in rows:
        packet = decode(submitted, row['output_enqueue_sample'], Kind.NORMAL, previous=0)
        assert packet.frame.status.byte == row['status'] == 1
        assert packet.frame.data == bytes.fromhex(row['payload'])
        assert packet.header == row['header']
        answer = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
                      and not h['provisional'] and h.get('responds_to') == row['audio_start'])
        obs = read_word(audio, answer['onset_sample'], answer['cfo_hz'])
        assert obs.word == answer['word'] == 'V27' and obs.score > .98
        assert (obs.stream_sample-row['audio_start'])/FS == pytest.approx(.925, abs=.002)
        words.append(obs)
    return rows, words


def normal_sender():
    rows, _ = normal_recording()
    first = rows[0]
    source = bytes.fromhex(first['payload'])
    turn, queue = machine(data='body', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425)
    queue.on_host_data(source)
    assert turn.outbox.transfer(40) == source
    turn._first_data, turn.counter, turn._heard = False, 1, 'V27'
    turn._next = Proposal(Kind.NORMAL, first['audio_start'], status=1, payload=source,
                          state=State.ISS_DATA)
    turn.keyed()
    return turn, queue


CAPTURE = OPERATOR_DATA / 'captures' / 'onair-20261216T211136378498Z-2a0a1d68-c495-44f4-b5c4-1fc7bb880b7c'


@cache
def recording():
    probe = json.loads(require_input(CAPTURE / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        rx, tx = arms.tape(CAPTURE), arms.tape(CAPTURE, 'submitted-tx.json')
    rows = [e for e in probe['emissions'] if e.get('kind') == Kind.LONG]
    assert len(rows) == 11
    source = bytes.fromhex(rows[0]['payload'])
    assert len(source) == 69
    for row in rows[:3]:
        packet = decode(tx, row['output_enqueue_sample'], Kind.LONG)
        assert (packet.frame.status.byte, packet.frame.data) == (0x62, source)
    words = []
    for row in rows[:4]:
        hint = next(h for h in probe['heard'] if h.get('responds_to') == row['audio_start']
                    and h['kind'] == Kind.WORD and not h['provisional'])
        obs = read_word(rx, hint['onset_sample'], hint['cfo_hz'])
        assert obs.word == 'U27' and obs.score > .98
        assert (obs.stream_sample-row['audio_start'])/FS == pytest.approx(3.425, abs=.002)
        words.append(obs)
    return rows, source, words


def sender():
    rows, source, _ = recording()
    turn, queue = machine(data='long', long_level=3, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(compress.Supervisor().feed(source))
    turn._first_data = False
    turn.counter, turn._heard = 2, 'U27'
    turn._data(rows[0]['audio_start'])
    turn._next = replace(turn._next, status=0x62, final=False)
    turn.keyed()
    return turn, queue


def key(turn):
    due = turn._own_slot()
    turn._next = None
    turn.silence(due-turn.lead)
    proposal = turn.decide(due-turn.lead)
    assert proposal is not None and proposal.stream_sample == due
    return turn.keyed()


@pytest.mark.parametrize('partial', [False, True])
def test_k0nts_2111_unchanged_u27_twice_per_form_then_chirp_without_source_credit(partial):
    # k0029 921.869-944.400 has SL3 twice, SL2 twice, then chirps at c2.
    # Its replies are unheard. VE3KPG-40 12-20 04:37Z lowers SL3 under U27.
    # K0NTS 21:11Z supplies the 69 bytes, four U27s and the long slots.
    rows, source, words = recording()
    turn, queue = sender()
    first = turn.last
    assert (first.stream_sample, first.kind, first.level, first.status, first.payload, first.repeat) == (
        rows[0]['audio_start'], Kind.LONG, 3, 0x62, source, False)
    slots = [
        (Kind.LONG, 3, source, True),
        (Kind.LONG, 2, source[:40], False),
        (Kind.LONG, 2, source[:40], True),
        (Kind.CHIRP, None, source[:22], False),
        (Kind.CHIRP, None, source[:22], True),
        (Kind.CHIRP, None, source[:22], True),
    ]
    assert len(words) == 4
    for i, expected in enumerate(slots, 1):
        reachable = p4waveforms.reachable_keys(turn)
        packet = heard(turn, words[i-1], partial) if i <= len(words) else key(turn)
        assert packet.stream_sample == rows[i]['audio_start'] == first.stream_sample + i*n(3.75)
        assert (packet.kind, packet.level, packet.payload, packet.repeat) == expected
        assert packet.status == 0x62
        assert p4waveforms.cache_key(packet.kind, payload=packet.payload,
            status=packet.status, repeat=packet.repeat, level=packet.level,
            chirp_slot=packet.chirp_slot) in reachable
        assert queue.tx_acked_bytes == 0 and turn.counter == 2
        assert turn.outbox.inflight + bytes(queue._outbuf) == source
        assert turn.close_context is None
    assert not any(p.kind == Kind.SHORT for p in turn._emissions.values())


def test_k0nts_2111_silence_keeps_sl3_and_changed_word_advances_once():
    # Rows 7/34: silence keeps K0NTS 21:11Z's full SL3 c2 cut.
    turn, queue = sender()
    source = recording()[1]
    for _ in range(3):
        packet = key(turn)
        assert (packet.kind, packet.level, packet.status, packet.payload) == (
            Kind.LONG, 3, 0x62, source)
        assert turn.outbox.inflight == source and queue.tx_acked_bytes == 0
    # Rule 3 control: 15:07Z's decoded V27 differs from held U27.
    obs = replace(normal_recording()[1][0], stream_sample=turn.last.stream_sample+n(3.425))
    packet = heard(turn, obs, False)
    assert queue.tx_acked_bytes == 69 and turn.counter == 3
    assert (packet.kind, packet.level, packet.status, packet.payload, turn.outbox.inflight) == (
        Kind.LONG, 3, 0x43, b'', b'')
    packet = heard(turn, replace(obs, stream_sample=packet.stream_sample+n(3.425)), False)
    assert (packet.kind, packet.level, packet.status, packet.payload, queue.tx_acked_bytes) == (
        Kind.LONG, 3, 0x43, b'', 69)
    assert turn.counter == 3 and not queue._outbuf


@pytest.mark.parametrize('partial', [False, True])
def test_k0nts_prearmed_cap_still_takes_a_changed_word_before_the_recut_keys(partial):
    # k0029 921.869-929.369 puts SL2 behind two SL3 copies. The V27
    # from K4MSU 15:07Z replaces K0NTS's second U27 before SL2 keys.
    rows, source, words = recording()
    turn, queue = sender()
    fresh = bytes.fromhex(normal_recording()[0][0]['payload'])
    queue.on_host_data(fresh)
    first = turn.last
    repeat = heard(turn, words[0], False)
    for i, packet in enumerate((first, repeat)):
        assert (packet.stream_sample, packet.kind, packet.level, packet.status, packet.payload,
                packet.repeat) == (rows[i]['audio_start'], Kind.LONG, 3, 0x62, source, i == 1)
    assert turn._step_down(turn._own_slot(), defer=True)
    cut = turn._next
    assert (cut.stream_sample, cut.kind, cut.level, cut.status, cut.payload, cut.repeat) == (
        rows[2]['audio_start'], Kind.LONG, 2, 0x62, source[:40], False)
    assert turn._data_packet is first and queue.tx_acked_bytes == 0
    assert turn.outbox.inflight == source and bytes(queue._outbuf) == fresh
    obs = replace(normal_recording()[1][0], stream_sample=words[1].stream_sample)
    following = heard(turn, obs, partial)
    assert (following.stream_sample, following.kind, following.level, following.status,
            following.payload, following.repeat) == (
        rows[2]['audio_start'], Kind.LONG, 3, 0x43, fresh, False)
    assert queue.tx_acked_bytes == len(source) and turn.counter == 3
    assert turn.outbox.inflight == fresh and not queue._outbuf
    assert not any(e['event'] == 'step-down' for e in turn.link_events)


@pytest.mark.parametrize('fresh', [b'', b'fresh'])
@pytest.mark.parametrize('level', [5, 6])
@pytest.mark.parametrize('reply', [None, 'V27'])
def test_k4msu_1507_normal_holds_until_v27_then_holds_v8(fresh, level, reply):
    turn, queue = normal_sender()
    if level == 6:
        turn.normal_level = 6
        turn.last = turn._data_packet = replace(turn.last, level=6)
    source = turn.outbox.inflight
    queue.on_host_data(fresh)
    for i in range(11):
        reachable = p4waveforms.reachable_keys(turn)
        packet = key(turn) if i < 10 else heard(turn, normal_recording()[1][i], False)
        if i < 10:
            assert (packet.kind, packet.level, packet.status, packet.header, packet.payload) == (
                Kind.NORMAL, 6 if level == 6 else None, 1, 'B', source)
            assert turn.outbox.inflight == source and bytes(queue._outbuf) == fresh
        else:
            assert (packet.kind, packet.value, packet.header) == (Kind.SHORT, 8, 'A')
            assert not turn.outbox.inflight and bytes(queue._outbuf) == source+fresh
        assert p4waveforms.cache_key(packet.kind, value=packet.value, payload=packet.payload,
            status=packet.status, header=packet.header, repeat=packet.repeat,
            level=packet.level) in reachable
        assert queue.tx_acked_bytes == 0 and turn.close_context is None
    assert (key(turn).value, turn.last.header) == (8, 'B')
    # K4MSU-80 12-19 22:43Z: silence holds the short. The repeated V27
    # in the B slot lets the sender finish S1's v8 -> v59 pair.
    due = turn._own_slot()
    if reply is None:
        copy = key(turn)
        assert (copy.kind, copy.value, copy.header, copy.stream_sample) == (Kind.SHORT, 8, 'B', due)
        assert not turn.outbox.inflight and bytes(queue._outbuf) == source+fresh
        assert queue.tx_acked_bytes == 0
        return
    obs = replace(normal_recording()[1][0], stream_sample=turn.last.stream_sample+n(.925))
    assert obs.word == reply
    announce = heard(turn, obs, False)
    assert (announce.kind, announce.value, announce.header, announce.stream_sample) == (
        Kind.SHORT, 59, 'A', due)
    at = turn.last.stream_sample+n(.925)
    reachable = p4waveforms.reachable_keys(turn)
    sl4 = heard(turn, replace(normal_recording()[1][0], word='U27', stream_sample=at), False)
    assert (sl4.kind, sl4.level, sl4.status, sl4.payload) == (Kind.LONG, 4, 3, source+fresh)
    assert p4waveforms.cache_key(Kind.LONG, payload=sl4.payload, status=sl4.status,
                                 level=4) in reachable
    assert queue.tx_acked_bytes == 0


def test_k4msu_1507_source_arriving_after_the_cap_rides_in_the_announced_long():
    # Row 12 (S1 92.100-95.849): the SL4 long behind v8 and v59 carries
    # the refused bytes and the queued ones after them. Source arriving
    # once v8 is prepared changes neither v8 nor the long's prefix.
    turn, queue = normal_sender()
    source = turn.outbox.inflight
    for obs in normal_recording()[1][:2]:
        heard(turn, obs, False)
    turn._repeat()
    assert turn._next.kind == Kind.NORMAL and turn._next.payload == source
    held = normal_recording()[1][2]
    turn.observe(RegisteredObservation(held, Registered.NEW, responds_to=turn.last.stream_sample),
                 now=held.stream_sample+n(.250))
    proposal = turn._next
    assert (proposal.kind, proposal.value) == (Kind.SHORT, 8)
    queue.on_host_data(b'fresh')
    assert turn.keyed() == proposal
    assert not turn.outbox.inflight and bytes(queue._outbuf) == source+b'fresh'
    assert queue.tx_acked_bytes == 0


def test_k0nts_floor_keeps_thirty_copy_exhaustion_and_source():
    # NOWALK's thirty-copy bound belongs at the
    # floor. Rows 7/34 keep the untaken prefix; no stock count is established.
    turn, queue = sender()
    # Rows 7/34 hold the long. Row 11 (S2 78.712) lowers on Z27.
    source = recording()[1]
    for level, size in ((3, 69), (2, 40)):
        for _ in range(2):
            packet = key(turn)
            assert (packet.kind, packet.level, packet.status, packet.payload) == (
                Kind.LONG, level, 0x62, source[:size])
            assert turn.outbox.inflight + bytes(queue._outbuf) == source
            assert queue.tx_acked_bytes == 0
        refusal = replace(recording()[2][0], word='Z27',
                          stream_sample=turn.last.stream_sample+n(3.425))
        heard(turn, refusal, False)
    assert turn.last.kind == Kind.CHIRP and turn.retry_budget() == (0, 30)
    assert (turn.last.status, turn.last.payload) == (0x62, source[:22])
    for _ in range(29):
        turn.peer_emitted(turn.last.stream_sample+n(3.425))
        key(turn)
    assert turn.retry_budget() == (29, 30) and turn.exhausted_hold is not None
    assert turn.outbox.inflight + bytes(queue._outbuf) == source
    assert queue.tx_acked_bytes == 0 and turn.close_context is None


@pytest.mark.parametrize('path', ['decide', 'silence'])
def test_k4msu_1507_empty_normal_offer_announces_its_recut_without_borrowing_new_source(path):
    # Rows 11/12/23: the 15:07Z normal slots
    # bound an empty-offer control; no stock tape shows this combination.
    # Its descent goes behind v8 like any normal short's (row 12).
    turn, queue = machine(data='body', breakin='stock', answer_offset=.925)
    turn.counter, turn._heard = 1, 'V27'
    turn._idle(normal_recording()[0][0]['audio_start'], offer=True)
    turn.keyed()
    queue.on_host_data(b'fresh')
    for i, obs in enumerate(normal_recording()[1][:3]):
        reachable = p4waveforms.reachable_keys(turn)
        due = turn._own_slot()
        now = obs.stream_sample + n(.250)
        turn.observe(RegisteredObservation(obs, Registered.NEW,
                     responds_to=turn.last.stream_sample), now=now)
        if path == 'silence':
            turn.silence(now)
        proposal = turn.decide(now)
        assert proposal is not None and proposal.stream_sample == due
        packet = turn.keyed()
        if i < 2:
            assert (packet.kind, packet.status, packet.payload, packet.purpose) == (
                Kind.NORMAL, 0x41, b'', 'fill')
        else:
            assert (packet.kind, packet.value, packet.header) == (Kind.SHORT, 8, 'A')
        assert p4waveforms.cache_key(packet.kind, value=packet.value, payload=b'',
            status=packet.status, header=packet.header, repeat=packet.repeat,
            level=packet.level) in reachable
        assert not turn.outbox.inflight and bytes(queue._outbuf) == b'fresh'
        assert queue.tx_acked_bytes == 0 and turn.close_context is None


def test_k4msu_1507_taking_empty_offer_starts_a_fresh_data_copy_budget():
    # Rule 3 / rows 1/23: 15:07Z's V27 takes a held X27 offer once.
    # Empty-offer continuation is policy; no stock tape has this combination.
    rows, words = normal_recording()
    source = bytes.fromhex(rows[0]['payload'])
    turn, queue = machine(data='body', breakin='stock', answer_offset=.925)
    turn._first_data = False
    turn.counter, turn._heard = 1, 'X27'
    turn._idle(rows[0]['audio_start'], offer=True)
    turn.keyed()
    queue.on_host_data(source)
    for i, obs in enumerate(words[:3]):
        packet = heard(turn, obs, False)
        assert (packet.kind, packet.status, packet.payload, packet.stream_sample) == (
            Kind.NORMAL, 0x42, source, rows[i+1]['audio_start'])
        assert turn.data_repeats == i and turn.counter == 2
        assert turn.outbox.inflight == source and not queue._outbuf
        assert queue.tx_acked_bytes == 0 and turn.close_context is None


@pytest.mark.parametrize('empty', [False, True])
@pytest.mark.parametrize('partial', [False, True])
def test_k4msu_1549_held_t27_keeps_data_in_its_form_and_empty_offers_spend_the_cap(empty, partial):
    # Rows 2/7, S2 67.460-71.210: held T27 keys a data long again in its
    # form; the X27 after it lowered S2's NL c1. ZEMPTY: empty offers spend
    # three copies, our choice rather than a stock count. K4MSU 15:49Z
    # supplies the checked T27.
    turn, queue = budget.sender(budget.K1549, 70.689625, 'T27')
    source = turn.outbox.inflight
    if empty:
        turn._requeue()
        turn._data_packet = None
        turn._next = turn._fill_long_class(turn.last.stream_sample, Kind.LONG, 0, 2)
        turn.keyed()
    obs = budget.words(budget.K1549, 74., 75.)[0]
    for i in range(4):
        answer = replace(obs, stream_sample=turn.last.stream_sample+n(3.425))
        packet = heard(turn, answer, True) if partial else budget.answer(turn, answer)
        if empty:
            assert packet.kind == (Kind.CHIRP if i >= 2 else Kind.LONG)
            assert (packet.status, packet.payload) == (0x40, b'')
        else:
            assert (packet.kind, packet.status, packet.payload) == (Kind.LONG, 0x40, source)
        assert queue.tx_acked_bytes == 0 and turn.close_context is None


@cache
def s2_fields():
    from scipy.io import wavfile
    from hfmodem.core import wav
    from hfmodem.shrike import p4oracle, p4robustrx, p4rx, p4sf8rx
    path = require_input(Path('data/evidence/17f5ad691880a1e4cd46b1700a0f635c2ca22663663af667706c7b55268b97dc/receive-l7278-20261128T0452Z-s00000000000000000000.flac'))
    with path.open('rb') as source, wav.decoded(source) as decoded:
        rate, pcm = wavfile.read(decoded)
    assert rate == FS
    audio = pcm.astype('float32') / 32768.
    result = {}
    for at, level in ((37.460, 4), (41.220, 3), (78.7118, 4), (82.470, 3)):
        origin = n(at-.1)
        x = audio[origin:origin+n(3.6)]
        if level == 4:
            recovered = p4rx.recover_robust(p4rx.audio_to_baseband(x, FS), reference_start=8000,
                spread_factor=8, data_symbols=696, timing_offsets=range(-64, 65), cfo_hz=(490.,))
            decoded = p4sf8rx.decode_symbols(recovered.symbols)
        else:
            _, symbols, _ = p4oracle.placed_despread(x, FS, .1, 490., count=373)
            decoded = p4robustrx.decode_symbols(symbols)
        assert decoded is not None and decoded.frame is not None
        result[at] = decoded.frame
    return result



@pytest.mark.parametrize('word', ['Z27', 'W27'])
@pytest.mark.parametrize('partial', [False, True])
def test_s2_row11_recuts_but_row10_takes_and_lowers_next_bytes(word, partial):
    # Rows 10/11: S2 37.460 -> 41.220 W27 takes; 78.712 ->
    # 82.470 Z27 retains bytes/c1.
    from hfmodem.shrike.p4observation import Observation
    from hfmodem.tests.shrike import test_p4_reference_twins_1208 as stock
    at, after = (78.7118, 82.470) if word == 'Z27' else (37.460, 41.220)
    first = s2_fields()[at].data
    rest = s2_fields()[after].data
    wire = first+rest+stock.field('s2-1128', 44.96) if word == 'W27' else stock.field('s2-1128', 67.46)
    assert wire.startswith(first)
    turn, queue = machine(data='long', long_level=4, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(compress.Supervisor().feed(wire))
    turn._first_data = False
    turn.counter, turn._heard = 1, 'X27'
    turn._data(n(at))
    packet = turn.keyed()
    assert (packet.status, packet.payload) == (s2_fields()[at].status.byte, first)
    if word == 'Z27':
        # 78.712 is the second SF8 copy; 74.960 drew X27
        turn.data_repeats, turn._data_packet = 1, replace(
            turn._data_packet, stream_sample=turn._data_packet.stream_sample - n(3.75))
    taped = next(r for r in stock.tape('s2-1128') if r.get('word') == word and r['t'] > (78 if word == 'Z27' else 37))
    obs = Observation(Kind.WORD, FS, 0, 0, n(taped['t']), .244, 0, 1., word=taped['word'])
    from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
    reachable = p4waveforms.reachable_keys(turn)
    following = heard(turn, obs, partial)
    assert following.kind == Kind.LONG and following.level == 3
    assert following.status == s2_fields()[after].status.byte
    assert following.payload == rest
    assert following.stream_sample/FS == pytest.approx(after, abs=.015)
    assert queue.tx_acked_bytes == (0 if word == 'Z27' else len(first))
    assert p4waveforms.cache_key(following.kind, payload=following.payload,
        status=following.status, level=following.level) in reachable



@pytest.mark.parametrize('partial', [False, True])
def test_row11_empty_refusal_keeps_the_cut_without_a_zero_capacity_loan(partial):
    # Row 11 / rule 4: S2 78.712 -> 82.470 supplies the Z27 and
    # long slots; K4MSU 15:49Z supplies the checked empty c1 cut.
    # No single tape shows this combination. The empty-cut decision
    # must preserve queued source on both full and provisional refusal.
    from hfmodem.shrike.p4observation import Observation
    from hfmodem.tests.shrike import test_p4_reference_twins_1208 as stock
    probe, _, submitted, _ = budget.recording(budget.K1549)
    first = next(e for e in probe['emissions'] if n(78) < e['audio_start'] < n(79))
    frame, _ = budget.long_field(submitted, first['output_enqueue_sample'])
    assert (frame.status.byte, frame.data) == (0x41, b'\x1e'*40)
    turn, queue = machine(data='long', long_level=4, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    turn._first_data = False
    turn.counter, turn._heard = 1, 'X27'
    turn._next = turn._fill_long_class(n(78.7118), Kind.LONG, 1, 4)
    turn.keyed()
    queue.on_host_data(b'fresh')
    row = next(r for r in stock.tape('s2-1128') if r['t'] == 82.1316)
    obs = Observation(Kind.WORD, FS, 0, 0, n(row['t']), .244, 0, 1., word=row['word'])
    assert obs.word == 'Z27'
    reachable = p4waveforms.reachable_keys(turn)
    from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
    packet = heard(turn, obs, partial)
    assert (packet.kind, packet.level, packet.status, packet.payload, packet.purpose) == (
        Kind.LONG, 3, 0x41, b'', 'fill')
    assert packet.stream_sample == n(78.7118)+n(3.75)
    assert p4waveforms.cache_key(Kind.LONG, payload=b'', status=0x41, level=3) in reachable
    assert turn._data_packet == packet and queue.tx_acked_bytes == 0
    assert not turn.outbox.inflight and bytes(queue._outbuf) == b'fresh'

