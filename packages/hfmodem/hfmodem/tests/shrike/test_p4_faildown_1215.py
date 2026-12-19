# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.shrike import compress, p4waveforms
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_budget_1215 as budget
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261216T150747325965Z-5a363f32-c244-4341-8c58-1556430bb81b'
SCRATCH = FLIGHT_RECORDS / 'flights-1456'


@cache
def normal_recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not capture.exists():
        capture = Path(os.environ.get('HFMODEM_1456_RECORDS', SCRATCH)) / RECORD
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


CAPTURE = FLIGHT_RECORDS / 'flights-1216g/onair-20261216T211136378498Z-2a0a1d68-c495-44f4-b5c4-1fc7bb880b7c'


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
def test_k0nts_2111_unchanged_u27_three_per_form_then_chirp_without_source_credit(partial):
    # FAILDOWN, rows 7/11 and rule 4:
    # k0029 descends SL3 -> SL2 -> chirp at c2; three is our untaped choice.
    # K0NTS 21:11Z supplies the actual 69-byte cut and unchanged U27s.
    rows, source, words = recording()
    turn, queue = sender()
    for i, obs in enumerate(words[:3]):
        reachable = p4waveforms.reachable_keys(turn)
        packet = heard(turn, obs, partial)
        assert (packet.kind, packet.level, packet.status, packet.payload) == (
            Kind.LONG, 3 if i < 2 else 2, 0x62, source if i < 2 else source[:40])
        assert packet.stream_sample == rows[i+1]['audio_start']
        assert p4waveforms.cache_key(packet.kind, payload=packet.payload,
            status=packet.status, repeat=packet.repeat, level=packet.level) in reachable
        assert queue.tx_acked_bytes == 0 and turn.counter == 2
        assert turn.outbox.inflight + bytes(queue._outbuf) == source
    for i in range(3):
        packet = key(turn)
        assert (packet.kind, packet.level, packet.status, packet.payload) == (
            (Kind.LONG, 2, 0x62, source[:40]) if i < 2 else (Kind.CHIRP, None, 0x62, source[:22]))
        assert turn.outbox.inflight + bytes(queue._outbuf) == source
        assert queue.tx_acked_bytes == 0 and turn.close_context is None
    assert not any(p.kind == Kind.SHORT for p in turn._emissions.values())


def test_k0nts_2111_silence_uses_three_copies_and_changed_word_still_advances_once():
    # Rows 6/11 / rule 4: K0NTS's silent tail
    # cannot spend twelve SL3 slots; k0029 supports same-prefix descent.
    turn, queue = sender()
    source = recording()[1]
    assert [key(turn).level for _ in range(3)] == [3, 3, 2]
    # Rule 3 control: 15:07Z's decoded V27 differs from held U27.
    obs = replace(normal_recording()[1][0], stream_sample=turn.last.stream_sample+n(3.425))
    packet = heard(turn, obs, False)
    assert queue.tx_acked_bytes == 40 and turn.counter == 3
    assert (packet.status, packet.payload, turn.outbox.inflight) == (0x43, source[40:], source[40:])
    packet = heard(turn, replace(obs, stream_sample=packet.stream_sample+n(3.425)), False)
    assert (packet.status, packet.payload, queue.tx_acked_bytes) == (0x43, source[40:], 40)


@pytest.mark.parametrize('partial', [False, True])
def test_k0nts_prearmed_cap_still_takes_a_changed_word_before_the_recut_keys(partial):
    # Rows 6/9, rule 3: preparing a lower cut cannot consume the old
    # answer. K0NTS supplies the c2 cut; 15:07Z supplies the V27 control.
    # No single stock tape covers this late-decoder combination.
    turn, queue = sender()
    source = recording()[1]
    fresh = bytes.fromhex(normal_recording()[0][0]['payload'])
    queue.on_host_data(fresh)
    for obs in recording()[2][:2]:
        heard(turn, obs, False)
    turn._repeat()
    assert (turn._next.level, turn._next.payload) == (2, source[:40])
    assert turn._data_packet.kind == Kind.LONG and turn._data_packet.level == 3
    assert turn.outbox.inflight == source and bytes(queue._outbuf) == fresh
    obs = replace(normal_recording()[1][0], stream_sample=turn.last.stream_sample+n(3.425))
    following = heard(turn, obs, partial)
    assert (following.kind, following.level, following.status, following.payload) == (
        Kind.LONG, 3, 0x43, fresh)
    assert queue.tx_acked_bytes == len(source) and turn.counter == 3
    assert turn.outbox.inflight == fresh and not queue._outbuf
    assert not any(e['event'] == 'step-down' for e in turn.link_events)


@pytest.mark.parametrize('fresh', [b'', b'fresh'])
@pytest.mark.parametrize('level', [5, 6])
def test_k4msu_1507_silent_normal_cap_announces_its_sl4_recut(fresh, level):
    # FAILDOWN: three copies spend the form.
    # Row 12 lowers a normal short behind v8 and v59 (S1 93.350-95.849);
    # no tape lowers SL6 to SL5, and VE3KPG answered unannounced SL4
    # longs Z27 (12-19 05:19Z 53.792, 06:08Z 81.238). K4MSU's c1 source
    # survives the cap into the announced long.
    turn, queue = normal_sender()
    if level == 6:
        turn.normal_level = 6
        turn.last = turn._data_packet = replace(turn.last, level=6)
    source = turn.outbox.inflight
    queue.on_host_data(fresh)
    for i in range(3):
        reachable = p4waveforms.reachable_keys(turn)
        packet = key(turn)
        if i < 2:
            assert (packet.kind, packet.level, packet.status, packet.payload) == (
                Kind.NORMAL, 6 if level == 6 else None, 1, source)
            assert bytes(queue._outbuf) == fresh
        else:
            assert (packet.kind, packet.value, packet.header) == (Kind.SHORT, 8, 'A')
            assert not turn.outbox.inflight and bytes(queue._outbuf) == source+fresh
        assert p4waveforms.cache_key(packet.kind, value=packet.value, payload=packet.payload,
            status=packet.status, header=packet.header, repeat=packet.repeat,
            level=packet.level) in reachable
        assert queue.tx_acked_bytes == 0 and turn.close_context is None
    assert (key(turn).value, turn.last.header) == (8, 'B')
    assert (key(turn).value, turn.last.header) == (59, 'A')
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
    for _ in range(6):
        key(turn)
    source = recording()[1]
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
def test_k4msu_1549_held_t27_lowers_data_after_two_copies_and_empty_offers_at_the_cap(empty, partial):
    # Row 7 / S2 67.460-74.960: held T27 keys data twice, then its prefix
    # goes a form down at the counter. ZEMPTY: empty
    # offers spend three copies, our choice rather than a stock count. K4MSU
    # 15:49Z supplies the checked T27.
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
            assert (packet.kind, packet.status, packet.payload) == (
                (Kind.LONG, 0x40, source) if i == 0 else (Kind.CHIRP, 0x00, source[:22]))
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

