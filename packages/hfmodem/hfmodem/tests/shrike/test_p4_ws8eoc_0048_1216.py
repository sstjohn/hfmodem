# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4waveforms
from hfmodem.shrike.p4host import prefix, source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import machine

RECORD = 'onair-20261216T004807995134Z-ff447d40-b496-464b-9a77-caa82b513855'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        audio, submitted = arms.tape(capture), arms.tape(capture, 'submitted-tx.json')
    return probe, audio, submitted


@cache
def packets():
    probe, audio, submitted = recording()
    result = []
    for row in probe['emissions']:
        if row.get('kind') != Kind.LONG or not n(146) < row['audio_start'] < n(195):
            continue
        previous = (row['status'] - 1) % 4
        sent = decode(submitted, row['output_enqueue_sample'], Kind.LONG, previous=previous)
        received = decode(audio, row['audio_start'] - n(.028), Kind.LONG, previous=previous)
        assert sent.frame == received.frame
        assert (sent.frame.status.byte, source_payload(sent.frame.status, sent.frame.data),
                int(sent.speedlevel)) == (row['status'], bytes.fromhex(row['payload']), row['level'])
        answer = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
                      and not h['provisional'] and h.get('responds_to') == row['audio_start'])
        word = read_word(audio, answer['onset_sample'], answer['cfo_hz'])
        assert word.word == answer['word']
        result.append((row, sent, received, word))
    assert len(result) == 13
    return result


def source():
    rows = packets()
    fields = [bytes.fromhex(rows[i][0]['payload']) for i in (0, 2, 5, 6, 8)]
    wire = b''.join(fields)
    raw = compress.Supervisor().feed(wire)
    assert compress.transparent(raw) == wire
    return raw


def test_rule1_submitted_and_receive_longs_keep_the_3750_ms_raster():
    # Rule 1 / WS8EOC-80 00:48Z: lane latency is constant across the
    # SL2 -> SL3 change; the local loopback is not an RF timing witness.
    rows = packets()
    nominal = [r['audio_start'] for r, *_ in rows]
    assert np.diff(nominal).tolist() == [n(3.75)] * 12
    for coordinate in (1, 2):
        measured = [entry[coordinate].stream_sample for entry in rows]
        np.testing.assert_allclose(np.diff(measured), n(3.75), atol=2, rtol=0)
    for row, sent, own, word in rows:
        assert abs(sent.stream_sample - (row['output_enqueue_sample'] - 46)) <= 1
        assert abs(own.stream_sample - sent.stream_sample - 1193) <= 1
        assert abs(word.stream_sample - row['audio_start'] - n(3.425)) < n(.002)
    assert [(hex(row['status']), row['level'], word.word) for row, _, _, word in rows[5:10]] == [
        ('0x63', 2, 'T27'), ('0x60', 3, 'T27'), ('0x60', 3, 'X27'),
        ('0x61', 3, 'X27'), ('0x61', 3, 'Z27')]


@pytest.mark.parametrize('partial', [False, True])
def test_rule4_changed_t27_steps_c3_to_sl3_c0_and_row7_keeps_unchanged_t27(partial):
    # Rows 6,7,9 / rule 4: 169.058 takes c3/SL2, not c0. The
    # 172.808 T27 repeats that word; stepping c1 then would spend untaken bytes.
    rows = packets()
    turn, queue = machine(data='long', long_level=2, normal_long=True, speed_ladder=True,
                          breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(source())
    turn._first_data = False
    turn.counter = 1
    turn._heard = 'U27'
    turn._data(rows[0][0]['audio_start'])
    packet = turn.keyed()
    committed = 0
    previous_word = 'U27'
    for i, (row, _, _, word) in enumerate(rows[:7]):
        assert (packet.stream_sample, packet.level, packet.status, packet.payload) == (
            row['audio_start'], row['level'], row['status'], bytes.fromhex(row['payload']))
        reachable = p4waveforms.reachable_keys(turn)
        target = packet
        changed = word.word != previous_word
        if i == 5:
            assert turn.step_up(target) == 3
        if partial:
            turn._repeat()
        packet = heard(turn, word, partial)
        if changed:
            committed += len(target.payload)
        assert queue.tx_acked_bytes == committed
        assert packet.stream_sample == target.stream_sample + n(3.75)
        following = rows[i + 1][0]
        assert (packet.kind, packet.level, packet.status, packet.payload, packet.repeat) == (
            Kind.LONG, following['level'], following['status'], bytes.fromhex(following['payload']),
            not changed)
        if word.word == 'T27':
            assert packet.level == target.level + (1 if changed else 0)
        assert p4waveforms.cache_key(packet.kind, payload=packet.payload, status=packet.status,
                                    level=packet.level, repeat=packet.repeat) in reachable
        previous_word = word.word
    assert committed == 120
    assert (packet.status, packet.level, packet.repeat) == (0x60, 3, True)


@pytest.mark.parametrize('delivery', ['timely', 'flown'])
def test_rule11_z27_keeps_the_c1_bytes_and_counter_for_the_lower_form(delivery):
    # Rows 7,11,42 / rule 4: 180.307 repeats X27, then 184.057 refuses
    # c1; neither word takes its bytes. Z27 does not identify a PHY cause.
    row, _, _, repeated = packets()[8]
    refused = packets()[9][3]
    payload = bytes.fromhex(row['payload'])
    turn, queue = machine(data='long', long_level=3, normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(compress.Supervisor().feed(payload))
    assert turn.outbox.transfer(69) == payload
    turn.counter, turn._first_data, turn._heard = 1, False, 'X27'
    turn._next = Proposal(Kind.LONG, row['audio_start'], payload=payload, status=0x61,
                          state=State.ISS_DATA, level=3)
    turn.keyed()
    again = heard(turn, repeated, False)
    assert (again.level, again.status, again.payload, again.repeat) == (3, 0x61, payload, True)
    if delivery == 'flown':
        probe, _, _ = recording()
        copies = [h for h in probe['heard'] if h['kind'] == Kind.WORD
                  and h.get('responds_to') == again.stream_sample]
        head_row = next(h for h in copies if h['provisional'])
        whole_row = next(h for h in copies if not h['provisional'])
        head = replace(refused, provisional=True, stream_sample=head_row['onset_sample'])
        turn._repeat()
        turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=again.stream_sample),
                     now=head_row['received_at_sample'])
        # Class B, row 11 / rule 3, S2 78.712->82.470 and WS8EOC
        # 05:24Z: the old delayed-form pin had no stock timing authority.
        old = turn.keyed()
        assert (old.stream_sample, old.level, old.status, old.payload, old.repeat) == (
            packets()[10][0]['audio_start'], 2, 0x61, prefix(payload, 40), False)
        turn.observe(RegisteredObservation(refused, Registered.CONFIRMED, replaced=head,
                     answered=old.stream_sample, responds_to=again.stream_sample),
                     now=whole_row['received_at_sample'])
        lower = turn.last
        assert lower is old
        assert lower.stream_sample == packets()[10][0]['audio_start']
    else:
        lower = heard(turn, refused, False)
        assert lower.stream_sample == again.stream_sample + n(3.75)
    assert (lower.kind, lower.level, lower.status, lower.payload) == (
        Kind.LONG, 2, 0x61, bytes.fromhex(packets()[11][0]['payload']))
    assert queue.tx_acked_bytes == 0
    if delivery == 'flown':
        # Row 11 / rule 4, S2 78.712->82.470, approved 12-16:
        # WS8EOC-80 00:48Z's refused SL2 must keep this same long grid.
        # No stock refused-SL2 tape covers the extension to chirp.
        refused = packets()[10][3]
        copies = [h for h in probe['heard'] if h['kind'] == Kind.WORD
                  and h.get('responds_to') == lower.stream_sample]
        head_row = next(h for h in copies if h['provisional'])
        whole_row = next(h for h in copies if not h['provisional'])
        head = replace(refused, provisional=True, stream_sample=head_row['onset_sample'])
        turn._repeat()
        # the Z27 a form gives way to answers its second copy (S2 78.712)
        turn.data_repeats, turn._data_packet = 1, replace(
            turn._data_packet, stream_sample=turn._data_packet.stream_sample - n(3.75))
        turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=lower.stream_sample),
                     now=head_row['received_at_sample'])
        old = turn.keyed()
        assert (old.stream_sample, old.kind, old.level, old.status, old.payload, old.repeat) == (
            packets()[11][0]['audio_start'], Kind.CHIRP, None, 0x61, payload[:22], False)
        reachable = p4waveforms.reachable_keys(turn)
        turn.observe(RegisteredObservation(refused, Registered.CONFIRMED, replaced=head,
                     answered=old.stream_sample, responds_to=lower.stream_sample),
                     now=whole_row['received_at_sample'])
        chirp = turn.last
        assert chirp is old
        assert (chirp.stream_sample, chirp.kind, chirp.status, chirp.payload, chirp.repeat) == (
            packets()[11][0]['audio_start'], Kind.CHIRP, 0x61, payload[:22], False)
        assert chirp.stream_sample == lower.stream_sample + n(3.75)
        assert (chirp.stream_sample - row['audio_start']) % n(3.75) == 0
        assert p4waveforms.cache_key(chirp.kind, payload=chirp.payload, status=chirp.status,
                                    repeat=chirp.repeat, chirp_slot=chirp.chirp_slot) in reachable
        assert all(p.kind in (Kind.LONG, Kind.CHIRP) for p in turn._emissions.values())
        assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == chirp.payload


def test_driver_keys_the_taking_t27_step_and_the_unchanged_t27_repeat():
    # Rows 6,7,9 / rule 1: the actual V27 -> T27 -> T27 suffix owns
    # three consecutive long slots; no old-form new data follows the changed T27.
    probe, audio, _ = recording()
    rows = packets()
    entry = rows[4][0]
    at, end = entry['audio_start'], rows[7][0]['audio_start'] + n(.3)
    raw = compress.Supervisor().feed(b''.join(bytes.fromhex(rows[i][0]['payload'])
                                             for i in (4, 5, 6, 8)))
    run, init = onair._run_p4_link, P4Turn.__init__
    turns = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
                        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:end]
        stream.pos = stream.wall = at + n(3.282)
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        receiver = tx.sessrx.p4
        receiver.new_call()
        receiver.cfo_hz = rows[4][3].cfo_hz

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'data': 'long', 'long_level': 2,
                               'normal_long': True, 'speed_ladder': True})
            turns.append(turn)
            turn.outbox.arq.on_host_data(raw)
            turn._first_data = False
            turn.counter, turn._heard = 2, 'X27'
            turn._data(at)
            packet = turn.keyed()
            assert (packet.level, packet.payload) == (2, bytes.fromhex(entry['payload']))
            receiver.note_emission(Emission(Kind.LONG, Role.ISS, at, 3.282))
            receiver.clock = Clock(Expect.WORD, at + n(3.425), 3.425, 3.75,
                                   rows[4][3].cfo_hz)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    def own_spans(*args):
        return [(e['audio_start'] - 2532, e['audio_end']) for e in probe['emissions']]

    with patch.dict(flights.CAPTURES, {'ws0048': RECORD}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', own_spans), \
            patch.object(onair, '_run_p4_link', suffix):
        replayed = flights.replay('ws0048', queue=(), p4_breakin='stock', p4_data='long',
            p4_long_level=2, p4_normal_long=True, p4_speed_ladder=True,
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replayed.link_events if e['event'] == 'Keyed' and at < e['at'] < end]
    assert [(e['at'], e['level'], e['status'], e['payload']) for e in keys] == [
        (row['audio_start'], row['level'], row['status'], row['payload'])
        for row, *_ in rows[5:8]]
    assert turns[0].outbox.arq.tx_acked_bytes == 80
    assert not [e for e in replayed.link_events if e['event'] == 'slot-fault']
