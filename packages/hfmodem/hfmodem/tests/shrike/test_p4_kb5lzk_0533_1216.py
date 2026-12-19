# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role, NO_DECODE_REASON
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_late_answer_1215 import FS, n, read_word
from hfmodem.tests.shrike.test_p4turn import machine

RECORD = 'onair-20261216T053312489999Z-bdb8dcd0-a2a3-4f18-b381-a776d06ec3a6'
COPIED = FLIGHT_RECORDS / 'flights-0525'
CAPTURE = OPERATOR_DATA / 'captures' / RECORD
if not CAPTURE.exists():
    CAPTURE = COPIED / RECORD


@cache
def recording():
    probe = json.loads(require_input(CAPTURE / 'p4-probe.json').read_text())
    return probe, tape(CAPTURE), tape(CAPTURE, 'submitted-tx.json')


@cache
def packets():
    probe, audio, _ = recording()
    result = []
    for row in probe['heard']:
        if not row.get('crc_ok'):
            continue
        at = row['onset_sample']
        rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=row['cfo_hz'])
        rx.enable_hold()
        rx.acked_counter = 0
        rx.note_emission(Emission(Kind.WORD, Role.IRS, at-n(.325), .244, word='X27'))
        rx.clock = Clock(Expect.PACKET, at, .925, 1.25, row['cfo_hz'])
        records = rx.read_window(audio[at-n(.15):at+n(1.04)], at-n(.15),
                                 whole=True, reacquire=True)
        packet = next(r for r in records if r.observation.frame is not None)
        obs = packet.observation
        assert abs(obs.stream_sample-at) < n(.003)
        assert obs.frame.status.byte == row['status']
        assert obs.frame.data == bytes.fromhex(row['data'])
        result.append((replace(packet, observation=replace(obs, stream_sample=at),
                               responds_to=row['responds_to']), row['received_at_sample']))
    assert [r.observation.frame.status.counter for r, _ in result] == [0, 0, 0, 0, 1, 1, 1]
    return result


def receiving():
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    probe, _, _ = recording()
    turn.seed_opening(probe['emissions'][:14], [], values=(7, 38))
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    return turn, queue, delivered


@pytest.mark.parametrize('path', ['timely', 'flown', 'held', 'rolled'])
def test_rule3_c0_and_c1_copies_keep_their_taken_word_across_late_and_bootstrap_paths(path):
    turn, queue, delivered = receiving()
    probe, _, submitted = recording()
    sent = [e for e in probe['emissions'] if e.get('kind') == Kind.WORD][:8]
    assert [read_word(submitted, e['output_enqueue_sample'], 0.).word for e in sent] == [
        'X27', 'X27', 'V27', 'X27', 'V27', 'V27', 'X27', 'V27']
    for i, (packet, available) in enumerate(packets()):
        obs = packet.observation
        due = obs.stream_sample+n(.925)
        now = due-turn.lead-1 if path == 'timely' else available
        if now >= due:
            # Rows 33/34: the late c1 still owes one changed word; the
            # already-keyed c0 word stands until that read can be answered.
            bootstrap = turn.hold_slot(due)
            assert bootstrap.word == 'X27'
            turn._next = bootstrap
            turn.keyed()
            due += n(1.25)
        turn.observe(packet, now=now)
        if path != 'timely' and available >= obs.stream_sample+n(.925):
            # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
            # the recorded next c1 copy is decoded before this later key.
            # Observe that slot's verified repeat instead of blindly carrying
            # the first c1's deferred V27 into it.
            current, current_read = packets()[i+1]
            assert current.observation.stream_sample+n(.925) == due
            assert current_read <= due-turn.lead
            assert (current.observation.frame.status.byte, current.observation.frame.data) == (
                obs.frame.status.byte, obs.frame.data)
            turn.observe(current, now=current_read)
            obs = current.observation
            now = current_read
        if path == 'held' and i:
            answer = turn._held_proposal(due, obs)
        elif path == 'rolled' and i:
            answer = turn.hold_slot(due)
        else:
            answer = turn.decide(max(now, due-turn.lead))
            if answer is None:
                answer = turn.held_answer(due)
        assert answer is not None
        # Rule 3 / rows 1-2, KB5LZK 05:33Z: each c0 copy keeps X27;
        # the distinct c1 takes V27 once, and its B copies keep V27.
        assert answer.word == ('X27' if i < 4 else 'V27')
        assert answer.stream_sample == due
        turn._next = answer
        turn.keyed()
        assert not turn._read_unacknowledged()
        assert turn.hold_slot(due+n(1.25)).word == answer.word
    assert delivered == [b'RMS Trimode 1.4.4.0 KB5LZK at t',
                         b'he Arkansas Division of Emergency Manage']
    assert turn.acked_counter == 1 and queue.tx_acked_bytes == 0


@pytest.mark.parametrize('read_cost', [.004, .035])
def test_rows34_46_driver_reads_the_recorded_v27_run_and_starts_the_sender(read_cost):
    probe, audio, _ = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 1892012)
    run = onair._run_p4_link
    turns = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        # Rows 26/46: stop at our first changed response; later taped words
        # answer the flown V27s, rather than a counterfactual request.
        stream.audio = stream.audio[:n(44.05)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        receiver = tx.sessrx.p4
        receiver.new_call()
        receiver.cfo_hz = packets()[-1][0].observation.cfo_hz
        init = P4Turn.__init__

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **kwargs)
            turns.append(turn)
            turn._open_receive_epoch(packets()[0][0].observation.stream_sample)
            turn._next = Proposal(Kind.WORD, 1832012, word='X27', state=State.IRS_ANSWER)
            turn.keyed()
            incoming = packets()[-1][0]
            turn.observe(incoming, now=entry['audio_start']-turn.lead-1)
            turn.decide(entry['audio_start']-turn.lead)
            assert turn._next.word == 'V27'
            packet = turn.keyed()
            receiver.note_emission(Emission(Kind.WORD, Role.IRS, packet.stream_sample, .244,
                                           word='V27'))
            receiver.clock = Clock(Expect.PACKET, packet.stream_sample+n(.325),
                                   .325, 1.25, receiver.cfo_hz)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'kb5lzk-0533': str(CAPTURE)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: [
                (e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('kb5lzk-0533', queue=(), read_window=read_cost,
                                p4_breakin='stock', p4_answer_offset=.925,
                                p4_long_answer_offset=3.425, tx_timing_plan=plan)
    words = [h for h in replay.heard if h['kind'] == Kind.WORD
             and h['word'] == 'V27' and not h['provisional']]
    assert len(words) >= 2
    assert words[0]['onset_sample']/FS == pytest.approx(40.3414, abs=.003)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed']
    # Class B, row 46 / W05 05:24Z and KB5LZK's recorded V27 run:
    # the old empty-request assertion had no stock authority.
    first = next(e for e in keys if e['kind'] == Kind.SHORT)
    assert (first['value'], first['header'], first['state']) == (13, 'A', State.ISS_LADDER)
    assert first['at']/FS == pytest.approx(43.1669, abs=.01)
    assert not [e for e in keys if e['kind'] == Kind.BODY]
    assert replay.reason != NO_DECODE_REASON and turns[0].outbox.arq.tx_acked_bytes == 0


def test_row34_empty_packet_slots_do_not_end_the_receiver_after_sixteen_misses():
    turn, _, _ = receiving()
    turn.state = State.IRS_ANSWER
    receiver = SimpleNamespace(live_onsets=[], live_events=[])
    # The recorded decoded V27 run remains live. Empty packet slots,
    # however, spend the stock no-decode limit in the receiver role too.
    assert not onair._p4_peer_silent(turn, receiver, 15, n(59.))
    assert onair._p4_peer_silent(turn, receiver, 16, n(59.))
    turn.state = State.ISS_LADDER
    assert onair._p4_peer_silent(turn, receiver, 16, n(59.))


def test_rows26_46_late_standing_run_starts_the_sender_in_the_next_owned_slot():
    turn, queue, _ = receiving()
    _, audio, _ = recording()
    for packet, _ in (packets()[0], packets()[4]):
        due = packet.observation.stream_sample+n(.925)
        turn.observe(packet, now=due-turn.lead-1)
        turn.decide(due-turn.lead)
        turn.keyed()
    turn._next = turn.hold_slot(1892012)
    turn.keyed()
    for at in (1936388, 1996393):
        obs = read_word(audio, at, packets()[-1][0].observation.cfo_hz)
        assert obs.word == 'V27'
        now = obs.stream_sample+n(.270)
        due = turn.last.stream_sample+n(1.25)
        turn.observe(RegisteredObservation(obs, Registered.NEW,
                     responds_to=turn.last.stream_sample), now=now)
        turn.silence(now, answer_due=due)
        assert turn._next.word == 'V27'
        turn.keyed()
    # Class B, row 46 / W05 05:24Z: KB5LZK's 40.341/41.591
    # V27s establish reception. The old request was unbacked policy;
    # no stock late-decoder tape sets this recovery deadline.
    assert turn._standing_ask == 1936388
    due = turn.last.stream_sample+n(1.25)
    turn.silence(due-turn.lead, answer_due=due)
    first = turn.decide(due-turn.lead)
    assert (first.kind, first.value, first.header, first.state) == (
        Kind.SHORT, 13, 'A', State.ISS_LADDER)
    assert first.stream_sample == 2072012
    assert queue.tx_acked_bytes == 0


def test_rule3_flown_registration_order_keys_one_taking_word_per_counter():
    turn, queue, delivered = receiving()
    probe, _, _ = recording()
    emissions = [e for e in probe['emissions'] if e.get('kind') == Kind.WORD][:8]
    events = [(available, 'rx', packet) for packet, available in packets()]
    events += [(e['audio_start'], 'tx', e) for e in emissions]
    latest_read, words = 0, []
    for at, side, entry in sorted(events, key=lambda e: e[0]):
        if side == 'rx':
            latest_read = at
            turn.observe(entry, now=at)
            continue
        due = entry['proposed_at']
        answer = turn.decide(max(latest_read, due-turn.lead))
        if answer is None:
            answer = turn.held_answer(due)
        assert answer.stream_sample == due
        words.append(answer.word)
        turn._next = answer
        turn.keyed(at=at)
    # Rule 3 / rows 1-2: KB5LZK's late c1 CRC follows its unread
    # slot, but precedes the checked B copy and that copy's taking V27.
    assert words == ['X27'] * 6 + ['V27'] * 2
    assert delivered == [b'RMS Trimode 1.4.4.0 KB5LZK at t',
                         b'he Arkansas Division of Emergency Manage']
    assert turn.acked_counter == 1 and queue.tx_acked_bytes == 0
