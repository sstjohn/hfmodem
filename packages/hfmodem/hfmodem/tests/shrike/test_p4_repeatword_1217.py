# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Role
from hfmodem.shrike.p4turn import P4Turn, sender_reaction
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_firstbody_1215 as firstbody
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack

RECORD = 'onair-20261217T141447592261Z-6434edbb-acf5-49c9-b250-5155dcb9fda5'
COPIED = FLIGHT_RECORDS / 'flights-1217b'
VE3KPG = 'onair-20261212T195657252771Z-671a2b71-404f-41a7-9885-13bbd031b73f'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not (capture / 'p4-probe.json').exists():
        capture = COPIED / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', firstbody.complete_pending):
        return capture, probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


@pytest.mark.parametrize('start,end,counter,word', [
    (130., 142., 2, 'V27'), (142., 149., 3, 'T27'), (149., 194., 0, 'T27'),
])
def test_recorded_taken_long_repeats_keep_the_flown_taking_word(start, end, counter, word):
    # Rule 3 / row 35b, WS8EOC-80 12-17 14:14:47Z: a sender
    # repeating c2/c3/c0 still needs the V27/T27 that took it.
    capture, probe, audio, submitted = recording()
    rows = [h for h in probe['heard'] if h.get('crc_ok') and not h['provisional']
            and n(start) < h['onset_sample'] < n(end)]
    assert len(rows) == {2: 3, 3: 2, 0: 12}[counter]
    assert all((h['kind'], h['counter'], h['status'], h['data']) ==
               (Kind.LONG, counter, rows[0]['status'], rows[0]['data']) for h in rows)
    first = rows[0]
    taken = firstbody.decode(audio, first['onset_sample'], Kind.LONG, first['cfo_hz'],
                             previous=(counter - 1) % 4)
    assert (taken.frame.status.byte, taken.frame.data) == (
        first['status'], bytes.fromhex(first['data']))
    taken = replace(taken, stream_sample=first['onset_sample'], late_decode=False)
    following = next(h for h in probe['heard'] if h.get('crc_ok')
                     and not h['provisional'] and h['onset_sample'] > rows[-1]['onset_sample'])
    entry = next(e for e in probe['emissions']
                 if e.get('proposed_at') == first['onset_sample'] + n(3.425))
    assert entry['word'] == read_word(submitted, entry['output_enqueue_sample'], 0.).word == word
    run = onair._run_p4_link
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
                       False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:following['onset_sample'] + n(3.72)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = first['cfo_hz']
        init = P4Turn.__init__

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            due = first['onset_sample'] + n(3.425)
            turn.observe(RegisteredObservation(taken, Registered.NEW), now=due - turn.lead - 1)
            answer = turn.decide(due - turn.lead)
            turn._next = replace(answer, word=word, stream_sample=entry['audio_start'])
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244, word=word))
            rx.acked_counter = counter
            rx.clock = Clock(Expect.PACKET, rows[1]['onset_sample'], .33, 3.75, rx.cfo_hz)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'repeatword': str(capture)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args:
                [(e['audio_start'] - 2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('repeatword', queue=(), p4_breakin='stock',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed'
            and e['at'] > entry['audio_start']]
    for row in rows[1:]:
        answer, = [e for e in keys if abs(e['at'] - row['onset_sample'] - n(3.425)) < n(.004)]
        assert (answer['kind'], answer['word']) == (Kind.WORD, word)
    next_answer, = [e for e in keys
                   if abs(e['at'] - following['onset_sample'] - n(3.425)) < n(.004)]
    assert next_answer['word'] != word
    decoded = [h for h in replay.heard if h.get('crc_ok') and not h['provisional']]
    assert [(h['status'], h['data']) for h in decoded] == [
        (h['status'], h['data']) for h in [*rows[1:], following]]


def test_kb5lzk_0533_body_and_normal_copies_keep_their_taking_words():
    # Row 35b / KB5LZK-80 12-16 05:33Z: c0 x4 retains X27;
    # new c1 changes to V27 and its three copies retain V27.
    frames = [*firstbody.packets('kb5lzk', 29., 35.),
              *firstbody.packets('kb5lzk', 35., 39.)]
    assert len(frames) == 7
    turn, _, delivered, _ = firstbody.seeded('kb5lzk', frames[0][0])
    _, audio, _ = firstbody.recording('kb5lzk')
    for obs, row in frames:
        due = obs.stream_sample + n(.925)
        if obs.kind == Kind.BODY:
            head = replace(read_word(audio, obs.stream_sample, obs.cfo_hz),
                           stream_sample=obs.stream_sample)
            responds_to = turn.last.stream_sample
            turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=responds_to),
                         now=obs.stream_sample + n(.26))
            reg = RegisteredObservation(obs, Registered.ENRICHED, replaced=head,
                                        responds_to=responds_to)
        else:
            reg = RegisteredObservation(obs, Registered.NEW)
        turn.observe(reg, now=due - turn.lead - 1)
        assert turn.decide(due - turn.lead).word == ('X27' if row['counter'] == 0 else 'V27')
        turn.keyed()
    assert len(delivered) == 2


def test_ve3kpg_1956_63464_is_a_sender_ack_to_a_repeated_normal_short():
    # VE3KPG-40 12-12 19:56Z: 63.464 V27 follows X27 to our
    # empty normal c3. Rule 3 advances our sender on that changed word.
    capture = OPERATOR_DATA / 'captures' / VE3KPG
    with patch.object(arms, '_lane_tape', firstbody.complete_pending):
        audio = arms.tape(capture)
        submitted = arms.tape(capture, 'submitted-tx.json')
    log_dir = OPERATOR_DATA / 'working' / VE3KPG
    log = require_input(log_dir / f'pactor-p4-bench-ve3kpg-40-force-20261212T195657Z-p4-mail-replica--{VE3KPG.split("Z-", 1)[1]}.log').read_text()
    events = [json.loads(line.removeprefix('tx_event ')) for line in log.splitlines()
              if line.startswith('tx_event ')]
    normals = [e for e in events if 61.2 < e['audio_start_sample'] / FS < 62.6]
    assert len(normals) == 2
    packets = [firstbody.decode(submitted, e['output_enqueue_sample'], Kind.NORMAL, previous=2)
               for e in normals]
    assert packets[0].frame == packets[1].frame
    assert packets[0].frame.status.byte == 3
    assert read_word(audio, n(62.214), 3.65).word == 'X27'
    assert read_word(audio, n(63.464), -1.37).word == 'V27'
    assert sender_reaction('X27', 'V27') == 'advance'
    assert "Keyed normal status=0x00 payload=b'' at 63.789" in log


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP, Kind.NORMAL, Kind.BODY])
@pytest.mark.parametrize('word', ['X27', 'V27', 'T27', 'W27', 'U27'])
@pytest.mark.parametrize('change', ['counter', 'bytes'])
def test_taken_identity_retains_its_keyed_word_until_a_new_packet(kind, word, change):
    # Rule 3 / row 35b, WS8EOC-80 12-17 14:14:47Z: repeated c2/c3/c0
    # still need their taking V27/T27; KB5LZK 05:33Z has the same short rule.
    turn, _ = machine(role='irs', breakin='stock')
    first = ack_frame(10 * FS, b'packet', 0, kind)
    answer = propose_ack(turn, first)
    turn._next = replace(answer, word=word)
    turn.keyed()
    cycle = round((3.75 if kind in (Kind.LONG, Kind.CHIRP) else 1.25) * FS)
    for i in range(1, 7):
        copy = ack_frame(10 * FS + i * cycle, b'packet', 0, kind, header='B')
        assert propose_ack(turn, copy).word == word
        turn.keyed()
        assert turn.hold_slot(turn.last.stream_sample + cycle).word == word
    new = ack_frame(10 * FS + 7 * cycle,
                    b'new packet' if change == 'bytes' else b'packet',
                    1 if change == 'counter' else 0, kind)
    # TRIAL27 / VE3KPG-80 12-18 07:11Z 224.670: the long after a T27 that
    # left V27 is its up-trial, which V27 takes; X27 would refuse it.
    trial = word == 'T27' and kind == Kind.LONG and change == 'counter'
    # The second distinct chirp asks up, as WS8EOC 12-17 05:26Z did at 121.612.
    climbs = word != 'T27' and kind == Kind.CHIRP
    assert propose_ack(turn, new).word == (
        'T27' if climbs else 'V27' if word == 'X27' or trial else 'X27')
