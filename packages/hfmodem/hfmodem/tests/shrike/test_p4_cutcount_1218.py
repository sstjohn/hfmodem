# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Tape separates announced normal recuts from same-counter long recuts."""
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.shrike import p4rx, p4sf8rx, p4waveforms
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_budget_1215 import chirp_field
from hfmodem.tests.shrike.test_p4_late_answer_1215 import read_word
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire, respond
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORDS = {
    '20261217T153631': 'onair-20261217T153631074387Z-ec50a611-4d8d-4d2b-aa92-fef65bad49cb',
    '20261217T183559': 'onair-20261217T183559234837Z-3d7c2525-9298-4a19-bb74-f7f675f033a5',
    '20261218T021047': 'onair-20261218T021047381555Z-05f8868a-f582-4f93-931d-6878faf227b5',
    '20261218T025547': 'onair-20261218T025547770579Z-7bed8843-c12a-4ac8-b607-e733b63882ec',
    '20261218T055522': 'onair-20261218T055522443997Z-a9667f81-a700-4f15-8c51-3031b703d119',
    '20261218T055926': 'onair-20261218T055926521959Z-8115406b-f45f-49e6-97c9-80d32bd8bfff',
    '20261218T060814': 'onair-20261218T060814481266Z-5878c5d2-7eed-4f91-b50d-3746bd518e19',
    '20261218T154602': 'onair-20261218T154602508336Z-2b048a5b-532c-4dae-92a8-89d576f4218c',
    '20261218T162406': 'onair-20261218T162406180762Z-fbb83511-6f9c-474d-b97e-e9c4516e7eb8',
    '20261218T164206': 'onair-20261218T164206474257Z-3dab53f2-24c2-441a-86cf-2e7fd7cbb989',
    '20261218T164550': 'onair-20261218T164550819202Z-a9c8baed-d290-4b93-9dd0-4c9334a893c2',
}


@cache
def recording(prefix):
    path = require_input(OPERATOR_DATA / 'captures' / RECORDS[prefix] / 'p4-probe.json')
    return path.parent, json.loads(path.read_text())


def row_at(prefix, seconds):
    return next(e for e in recording(prefix)[1]['emissions']
                if abs(e['audio_start']/FS-seconds) < .001)


def seed(row, *, tail=b'new bytes after the refused cut'*8):
    turn, queue = machine(data='long', long_level=min(row.get('level') or 4, 4),
        normal_long=True, breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    if row.get('level'):
        turn.long_level = row['level']
    source = bytes.fromhex(row['payload'])
    queue_wire(queue, source)
    assert turn.outbox.transfer(len(source)) == source
    turn._first_data, turn.counter, turn._heard = False, row['status'] & 3, 'V27'
    turn._next = Proposal(Kind(row['kind']), row['audio_start'], status=row['status'],
        payload=source, level=row.get('level'), state=State.ISS_DATA,
        final=row['status'] & 0x60 == 0x40)
    turn.keyed()
    queue_wire(queue, tail)
    return turn, queue, source, tail


def answer(turn, name, partial=False):
    delay = 3.425 if turn.last.kind in (Kind.LONG, Kind.CHIRP) else .925
    return respond(turn, name, turn.last.stream_sample/FS+delay, partial)


def reachable(turn, packet, keys):
    assert p4waveforms.cache_key(packet.kind, word=packet.word, value=packet.value, payload=packet.payload,
        status=packet.status, level=packet.level, header=packet.header,
        repeat=packet.repeat, chirp_slot=packet.chirp_slot) in keys


@pytest.mark.parametrize('prefix,at,cuts', [
    ('20261217T183559', 42.536458, ((3, 0x42), (2, 0x42), (None, 0x02))),
    # VE3KPG-80 12-18 05:55:22Z flew this refusal with an 0x62 chirp, still
    # refused: the shortened prefix clears the offer bit (camp: 0x42 -> 0x02).
    ('20261218T055522', 41.290687, ((3, 0x42), (2, 0x42), (None, 0x02))),
    # WS8EOC-80 12-18 06:08:14Z: the final 469-byte c2 flew 0x62 cuts after
    # Z27, all refused; a cut that leaves bytes outstanding is plain 0x02.
    ('20261218T060814', 133.036208, ((5, 0x02), (4, 0x02), (3, 0x02), (2, 0x02), (None, 0x02))),
    ('20261217T153631', 83.142250, ((4, 0x62), (3, 0x62), (2, 0x62), (None, 0x62))),
])
@pytest.mark.parametrize('partial', [False, True])
def test_recorded_long_refusals_keep_counter_class_and_exact_prefix(prefix, at, cuts, partial):
    # S2 row 11 / TRIAL27: a refusal owns the same packet, not its successor.
    # These two flights supply the actual outstanding 0x42 / 0x62 fields.
    first = row_at(prefix, at)
    turn, queue, source, tail = seed(first)
    for level, status in cuts:
        # The first Z27 lowers the refused long; each lower form goes twice.
        if turn._heard == 'Z27':
            assert answer(turn, 'Z27', partial).repeat
        keys = p4waveforms.reachable_keys(turn)
        packet = answer(turn, 'Z27', partial)
        size = {5: 203, 4: 141, 3: 69, 2: 40, None: 22}[level]
        assert (packet.kind, packet.level, packet.status, packet.payload) == (
            Kind.CHIRP if level is None else Kind.LONG, level,
            status, source[:size])
        assert packet.final == (status == 0x42)
        assert turn.counter == first['status'] & 3 and queue.tx_acked_bytes == 0
        assert turn.outbox.inflight+bytes(queue._outbuf) == source+tail
        reachable(turn, packet, keys)
    floor = answer(turn, 'Z27', partial)
    assert (floor.status, floor.payload) == (cuts[-1][1], source[:22])
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('prefix,normal_at,chirp_at,old_status', [
    ('20261218T021047', 113.638604, 124.893646, 0x63),
    ('20261218T025547', 103.740521, 122.490521, 0x62),
    ('20261217T183559', 42.536458, 53.786458, 0x62),
    ('20261217T153631', 83.142250, 98.142250, 0x62),
])
def test_fault_records_have_crc_checked_source_and_chirp_prefix(prefix, normal_at, chirp_at, old_status):
    capture, probe = recording(prefix)
    with patch.object(arms, '_lane_tape', lane):
        tx = arms.tape(capture, 'submitted-tx.json')
        rx = arms.tape(capture)
    first, chirp = row_at(prefix, normal_at), row_at(prefix, chirp_at)
    if first.get('level') == 4:
        at = first['output_enqueue_sample']
        audio = tx[at-round(.1*FS):at+round(3.4*FS)]
        recovered = p4rx.recover_robust(p4rx.audio_to_baseband(audio, FS),
            reference_start=8000, spread_factor=8, data_symbols=696,
            timing_offsets=range(-64, 65), cfo_hz=(0.,))
        assert recovered.coherence > .99
        decoded = p4sf8rx.decode_symbols(recovered.symbols)
        assert decoded is not None and decoded.frame is not None
    else:
        decoded = decode(tx, first['output_enqueue_sample'], Kind(first['kind']),
                         previous=(first['status']-1) % 4)
    assert (decoded.frame.status.byte, source_payload(decoded.frame.status, decoded.frame.data)) == (
        first['status'], bytes.fromhex(first['payload']))
    cut = chirp_field(tx, chirp['output_enqueue_sample'])
    cut_payload = bytes.fromhex(chirp['payload'])
    # 02:55Z stops at the escaped-byte boundary (21 source bytes),
    # then fills the exact 22-byte physical field with IDLE.
    assert (cut.frame.status.byte, cut.frame.data) == (old_status, cut_payload.ljust(22, b'\x1e'))
    assert bytes.fromhex(first['payload']).startswith(cut_payload)
    word = next(h for h in probe['heard'] if h.get('responds_to') == first['audio_start']
                and h['kind'] == Kind.WORD and not h['provisional'])
    checked = read_word(rx, word['onset_sample'], word['cfo_hz'])
    assert checked.word == word['word'] and not checked.weak
    assert abs(checked.stream_sample-word['onset_sample']) < round(.002*FS)


@pytest.mark.parametrize('counter', range(4))
@pytest.mark.parametrize('status_class,prefix_class', [(0, 0), (0x40, 0), (0x60, 0x60)])
@pytest.mark.parametrize('partial', [False, True])
def test_refusal_preserves_status_but_a_subsequent_take_advances_once(counter, status_class, prefix_class, partial):
    row = dict(kind='long', level=2, status=status_class|counter,
               audio_start=10*FS, payload=b'0123456789abcdefghijklmnopqrstuvwxyzABCD'.hex())
    turn, queue, source, tail = seed(row)
    packet = answer(turn, 'Z27', partial)
    assert (packet.kind, packet.status, packet.payload) == (Kind.CHIRP, prefix_class|counter, source[:22])
    assert not packet.final
    taken = answer(turn, 'X27', partial)
    assert taken.status & 3 == turn.counter == (counter+1) % 4
    assert queue.tx_acked_bytes == 22
    assert taken.payload == (source[22:]+tail)[:22]
    duplicate = answer(turn, 'X27', partial)
    assert (duplicate.status, duplicate.payload) == (taken.status, taken.payload)
    assert queue.tx_acked_bytes == 22


@pytest.mark.parametrize('prefix,at', [
    ('20261218T021047', 114.888604),
    ('20261218T025547', 106.240521),
])
@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_normal_refusals_follow_the_s1_announced_sl4_sequence(prefix, at, partial):
    # S1 row 12: refused c1 -> v8/c2 -> v59/c3 -> protocol-0 SF8/c3.
    # Applying the taped control encoding to these flown c2 fields gives
    # v11/c3 -> v58/c0 -> SF8/c0, never unannounced c2 long or c3 chirp.
    first = row_at(prefix, at)
    turn, queue, source, tail = seed(first)
    turn.data_repeats = 2
    prepared = p4waveforms.reachable_keys(turn)
    entry = answer(turn, 'Z27', partial)
    assert (entry.kind, entry.value, entry.header) == (Kind.SHORT, 11, 'A')
    reachable(turn, entry, prepared)
    assert queue.tx_acked_bytes == 0
    assert not turn.outbox.inflight and bytes(queue._outbuf) == source+tail
    prepared = p4waveforms.reachable_keys(turn)
    announce = answer(turn, 'X27', partial)
    assert (announce.kind, announce.value, announce.header) == (Kind.SHORT, 58, 'A')
    reachable(turn, announce, prepared)
    prepared = p4waveforms.reachable_keys(turn)
    cut = answer(turn, 'U27', partial)
    assert (cut.kind, cut.level, cut.status, cut.payload) == (Kind.LONG, 4, 0, (source+tail)[:141])
    assert cut.stream_sample-entry.stream_sample == round(2.5*FS)
    reachable(turn, cut, prepared)
    assert queue.tx_acked_bytes == 0 and turn.counter == 0
    assert turn.outbox.inflight+bytes(queue._outbuf) == source+tail
    following = answer(turn, 'X27', partial)
    assert following.status & 3 == turn.counter == 1
    assert queue.tx_acked_bytes == 141 and following.payload == (source+tail)[141:282]


@pytest.mark.parametrize('prefix,at', [
    ('20261218T021047', 116.138604),
    ('20261218T025547', 106.240521),
])
def test_recorded_provisional_z_replaces_the_prepared_normal_repeat(prefix, at):
    first = row_at(prefix, at)
    turn, queue, source, tail = seed(first)
    turn.data_repeats = 2
    turn._retry_data(turn._own_slot())
    assert (turn._next.kind, turn._next.status, turn._next.header, turn._next.payload) == (
        Kind.NORMAL, first['status'], 'B', source)
    assert turn.outbox.inflight == source
    h = next(h for h in recording(prefix)[1]['heard'] if h['provisional']
             and h['word'] == 'Z27' and h.get('responds_to') == first['audio_start'])
    from hfmodem.tests.shrike.test_p4turn import word
    turn.observe(word('Z27', h['onset_sample'], partial=True,
        responds_to=first['audio_start']), now=h['received_at_sample'])
    cut = turn.keyed()
    assert (cut.kind, cut.value, cut.stream_sample) == (Kind.SHORT, 11, first['audio_start']+60000)
    assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == source+tail
    assert turn.outbox.inflight == b''


@pytest.mark.parametrize('whole', ['V27', 'X27'])
def test_refuted_provisional_normal_z_cannot_requeue_or_take_source_before_key(whole):
    from hfmodem.shrike.p4observation import Registered
    from hfmodem.tests.shrike.test_p4turn import word
    first = row_at('20261218T025547', 106.240521)
    turn, queue, source, tail = seed(first)
    turn.data_kind = Kind.BODY
    at = first['audio_start']+round(.925*FS)
    early = word('Z27', at, partial=True, responds_to=first['audio_start'])
    turn.observe(early, now=at+round(.215*FS))
    assert (turn._next.kind, turn._next.value) == (Kind.SHORT, 11)
    assert turn.outbox.inflight == source and queue.tx_acked_bytes == 0
    turn.observe(word(whole, at, outcome=Registered.CONFIRMED,
        replaced=early.observation, responds_to=first['audio_start']), now=at+round(.245*FS))
    if turn._next is None:
        turn.silence(turn._own_slot()-turn.lead)
    packet = turn.keyed()
    assert packet.kind == Kind.NORMAL
    if whole == 'V27':
        assert (packet.status, packet.payload, queue.tx_acked_bytes) == (2, source, 0)
        assert turn.outbox.inflight+bytes(queue._outbuf) == source+tail
    else:
        assert (packet.status, packet.payload, queue.tx_acked_bytes) == (3, tail[:40], len(source))
        assert turn.outbox.inflight+bytes(queue._outbuf) == tail
    assert turn._ladder_recut is None


def test_s1_stock_normal_refusal_twin_keeps_the_taped_status_and_expands_source():
    path = Path('data/evidence/8f8ee5ed3d2e810d430f31fb0498a8f7f9b46c3b083a318e80f299fc445ad93d/tl-s1002.jsonl')
    rows = [json.loads(line) for line in require_input(path).read_text().splitlines()]
    normals = [r for r in rows if r.get('t') in (90.85, 92.1)]
    sf8 = next(r for r in rows if r.get('t') == 95.85)
    assert all(r['crc_ok'] and r['status'] == '0x01' for r in normals)
    assert normals[0]['payload_hex'] == normals[1]['payload_hex']
    assert sf8['crc_ok'] and sf8['status'] == '0x03'
    source = bytes.fromhex(sf8['payload_hex'])
    refused = bytes.fromhex(normals[0]['payload_hex'])
    assert source.startswith(refused) and len(source) > len(refused)
    row = dict(kind='normal', status=1, audio_start=round(92.1*FS), payload=refused.hex())
    turn, queue, _, _ = seed(row, tail=source[len(refused):])
    first = answer(turn, 'Z27')
    assert (first.value, first.header, first.stream_sample) == (8, 'A', round(93.35*FS))
    assert answer(turn, 'X27').value == 59
    prepared = p4waveforms.reachable_keys(turn)
    cut = answer(turn, 'U27')
    assert (cut.kind, cut.level, cut.status, cut.payload) == (Kind.LONG, 4, 0x03, source)
    assert cut.stream_sample == round(95.85*FS)
    reachable(turn, cut, prepared)
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == source


def test_s1_reference_twin_drives_the_whole_announced_normal_recut():
    from hfmodem.tests.shrike import test_p4_reference_twins_1208 as twins
    keys = twins.play('ve3kpg', 'body-data')
    for at, kind, value in [(93.350, 'short', 8), (94.600, 'short', 59)]:
        packet = twins.slot(keys, at)
        assert (packet.kind, packet.value, packet.header) == (kind, value, 'A')
    packet = twins.slot(keys, 95.849)
    taped = twins.on_tape('ve3kpg', 95.849)
    assert (packet.kind, packet.form, packet.status, packet.text) == (
        'long', 4, 0x03, taped.text)


@pytest.mark.parametrize('counter', range(4))
def test_normal_entry_spends_ab_then_uses_its_planned_sl4_announcement(counter):
    # S1 fixes the planned pair. No tape shows a Z-held first control;
    # this extends the existing A/B budget without inventing another counter.
    first = dict(row_at('20261218T021047', 116.138604), status=counter)
    turn, queue, source, tail = seed(first)
    entry = answer(turn, 'Z27')
    repeat = answer(turn, 'Z27')
    assert (repeat.value, repeat.header) == (entry.value, 'B')
    prepared = p4waveforms.reachable_keys(turn)
    announce = answer(turn, 'Z27')
    assert announce.value == 56+(-counter) % 4
    reachable(turn, announce, prepared)
    cut = answer(turn, 'U27')
    assert (cut.kind, cut.level, cut.status, cut.payload) == (
        Kind.LONG, 4, (counter+2) % 4, (source+tail)[:141])
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight+bytes(queue._outbuf) == source+tail


def test_normal_refusal_walk_includes_sl4_before_sl3_sl2_and_chirp():
    # S1 supplies the normal pair; S3/S4 supply lower-announcement A/B
    # descent. Their combination under uninterrupted Z is inferred, not a
    # claimed stock trace of refused v11. Each lower control keeps c+2.
    first = row_at('20261218T021047', 116.138604)
    turn, queue, source, tail = seed(first)
    packet = answer(turn, 'Z27')
    expected = [(v, header) for v in (11, 58, 62, 50, 54) for header in ('A', 'B')]
    for value, header in expected:
        assert (packet.kind, packet.value, packet.header) == (Kind.SHORT, value, header)
        prepared = p4waveforms.reachable_keys(turn)
        packet = answer(turn, 'Z27')
        reachable(turn, packet, prepared)
        assert queue.tx_acked_bytes == 0
        assert turn.outbox.inflight+bytes(queue._outbuf) == source+tail
    assert (packet.kind, packet.status, packet.payload) == (Kind.CHIRP, 0, source[:22])
    assert turn.counter == 0


def test_untaken_empty_normal_refusal_never_borrows_later_source():
    # Empty control for row 12's data path; no stock empty refusal tape.
    turn, queue = machine(data='body', breakin='stock', answer_offset=.925)
    turn._first_data, turn.counter, turn._heard = False, 2, 'V27'
    turn._idle(row_at('20261218T021047', 116.138604)['audio_start'], offer=True)
    turn.keyed()
    queue_wire(queue, b'fresh bytes remain queued')
    assert answer(turn, 'Z27').value == 11
    assert answer(turn, 'X27').value == 58
    prepared = p4waveforms.reachable_keys(turn)
    cut = answer(turn, 'U27')
    assert (cut.kind, cut.level, cut.status, cut.payload, cut.purpose) == (Kind.LONG, 4, 0x40, b'', 'fill')
    reachable(turn, cut, prepared)
    assert cut.final and turn.counter == 0
    assert not turn.outbox.inflight and bytes(queue._outbuf) == b'fresh bytes remain queued'
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('partial', [False, True])
def test_rejected_normal_trial_announces_its_recut_on_full_and_provisional_paths(partial):
    # TRIAL27's saved plain word supplies the rejection decision; the
    # normal field is from VE3KPG. This combination is an inferred control.
    first = row_at('20261218T021047', 116.138604)
    turn, queue, source, tail = seed(first)
    turn._heard, turn._trial_success = 'T27', 'X27'
    # The rejected c2 goes behind v11 (row 12), never as an unannounced long.
    prepared = p4waveforms.reachable_keys(turn)
    packet = answer(turn, 'V27', partial)
    assert (packet.kind, packet.value, packet.header) == (Kind.SHORT, 11, 'A')
    reachable(turn, packet, prepared)
    assert queue.tx_acked_bytes == 0
    assert turn.outbox.inflight+bytes(queue._outbuf) == source+tail


@pytest.mark.parametrize('status', [0x02, 0x42, 0x62])
@pytest.mark.parametrize('repeat', [False, True])
def test_recut_chirp_status_survives_render_and_crc_decode(status, repeat):
    import numpy as np
    source = bytes.fromhex(row_at('20261218T021047', 113.638604)['payload'])[:22]
    key = p4waveforms.cache_key(Kind.CHIRP, payload=source, status=status, repeat=repeat)
    wave = p4waveforms.render(p4waveforms.Waveforms('stock'), key, FS)
    origin = round(.1*FS)
    audio = np.r_[np.zeros(origin), wave, np.zeros(origin)]
    decoded = chirp_field(audio, origin)
    assert (decoded.frame.status.byte, decoded.frame.data) == (status, source)
