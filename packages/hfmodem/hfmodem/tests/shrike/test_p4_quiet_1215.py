# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p1rx, p4oracle, pactor1, rxfront, spec
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_fq_close_1215 import lane_tape
from hfmodem.tests.shrike.test_p4turn import FS, machine
from hfmodem.tests.shrike.test_p1qrt import _Wire

RECORDS = {
    'n5tw-2117': 'onair-20261216T211706377419Z-b8e71d22-0ee5-4b6f-951a-36600483d811',
    'n5tw-2120': 'onair-20261216T212039401229Z-33b7741d-4f0a-4361-8024-62f78993ef6d',
    'k4msu-2054': 'onair-20261216T205416818507Z-b7414eb0-098b-454e-b3ef-fa16122be43d',
    'kb5lzk-2056': 'onair-20261216T205611497925Z-1fcb8696-9131-45dd-9654-af237be498ec',
    'ky4ry-2146': 'onair-20261216T214612035993Z-f3819996-f8d4-4159-9cf5-4eb223fa899a',
    'n5uxt-2153': 'onair-20261216T215335435939Z-8908b38c-21ad-4dab-b2bf-6d098077018c',
    'kl7edk-2309': 'onair-20261216T230923083830Z-8b281f7a-8259-43d0-9e8f-7c3a6570802c',
    'kl7aa-2314': 'onair-20261216T231448061000Z-87f89b2e-9a03-447a-aa2d-c4092c868247',
}


@cache
def recording(name):
    record = RECORDS[name]
    capture = OPERATOR_DATA / 'captures' / record
    log = require_one_input(OPERATOR_DATA / 'arms', f'pactor-*{record}*/arm.log').read_text()
    with patch.object(arms, '_lane_tape', lane_tape):
        audio, submitted = arms.tape(capture), arms.tape(capture, 'submitted-tx.json')
    probe = json.loads((capture / 'p4-probe.json').read_text()) if (capture / 'p4-probe.json').exists() else {}
    return log, probe, audio, submitted


def controls(name):
    log, _, audio, submitted = recording(name)
    assert len(audio) == len(submitted) and np.any(submitted)
    result = []
    for h, due in re.findall(r'hold (\d+) slot \d+, CS due @ (\d+);', log):
        # The log prints the next answer after the current cycle's key.
        at = int(due) - round(1.25 * FS)
        got = p1rx.cs_anchored(audio, at / FS, FS)
        result.append((int(h), at, got))
    return result


def p1_link():
    wire = _Wire()
    host = PtcHost(peer=wire, mycall='W9SSJ')
    host.stay_in_pactor1 = True
    host.arq.on_host_connect('W9SSJ', 'N5TW')
    host.on_rx_event(rxfront.Event(0, 'cs', '', protocol='PACTOR-1', cs=pactor1.CS_ACK_A))
    return host, wire


@pytest.mark.parametrize('name,expected', [
    ('n5tw-2117', [0] * 10), ('n5tw-2120', [0, 0, 0] + [3] * 7),
    ('k4msu-2054', [3] * 10), ('kb5lzk-2056', [3] * 10),
    ('ky4ry-2146', [3, 3, 3, 3, None, None, 3, 5, 5, 5]),
    ('n5uxt-2153', [None, 3, 3, 3, 5, 5, 5, 5, 5, 5]),
    ('kl7edk-2309', [None] * 10), ('kl7aa-2314', [3] * 10),
])
def test_recorded_hold_controls_keep_p1_up(name, expected):
    # Standing rule / stock reference facts (12-12) §7: these 12-16 controls
    # interrupt MAXErr; a repeated CS is still a decoded peer answer.
    rows = controls(name)
    assert [None if got is None else got.index for _, _, got in rows[:10]] == expected
    assert all(got.errors == 0 for _, _, got in rows[:10] if got is not None)
    host, wire = p1_link()
    budget = onair._HoldBudget(13)
    for h, at, got in rows:
        if got is not None:
            host.on_rx_event(rxfront.Event(at / FS,
                'unassigned' if got.unassigned else 'cs', '', protocol='PACTOR-1',
                cs=None if got.unassigned else got.index,
                spare=got.index if got.unassigned else None))
        host.arq.on_cycle()
        if got is not None:
            assert host.arq._p1_silent_cycles == 0
        assert host.arq.state == arq.State.CONNECTED and not host.arq._qrt_pending
        assert not onair._hold_close_due(host, budget, h)
    assert not any(qrt for _, qrt in wire.packets)
    host.arq.on_host_disconnect()
    host.arq.on_cycle()
    assert host.arq._qrt_pending or host.arq.said_goodbye
    budget.close(len(rows))
    assert onair._hold_close_due(host, budget, len(rows) + 1)


def test_p1_only_seventy_undecoded_cycles_authorize_link_loss():
    # stock reference facts (12-12) §7 MAXErr 70; standing rule excludes local
    # retry/seam counts. No stock P1 timeout tape is supplied with this flight.
    host, _ = p1_link()
    host.arq.on_cycle()
    assert host.arq._p1_silent_cycles == 1
    for _ in range(68):
        host.arq.note_peer_heard()
        host.arq.on_cycle()
        assert not host.arq._qrt_pending and host.arq.state == arq.State.CONNECTED
    host.arq.on_cycle()
    assert host.arq.p1_link_lost and host.arq._qrt_pending


@cache
def n5tw_words():
    _, probe, audio, _ = recording('n5tw-2117')
    result = []
    for row in probe['heard']:
        if row['kind'] != Kind.WORD or row['provisional']:
            continue
        at = row['onset_sample']
        obs = p4oracle.word_at(audio[at - 3840:at + 40800], FS, at - 3840, .08,
            cfo_hz=row['cfo_hz'], slack_s=.035, whole=True, reacquire=True)
        assert obs is not None and obs.word == row['word'] and obs.score > .90
        result.append((row, replace(obs, stream_sample=at)))
    assert [obs.word for _, obs in result] == ['T27', 'Z27', 'Z27', 'Z27']
    return result


def test_n5tw_failed_p1_does_not_close_the_p4_opening():
    # Standing rule / rows 9,39 and rule 4: N5TW 21:17Z's T27 to
    # v38 is live peer evidence. No stock short-opening T27 tape is supplied;
    # it cannot authorize row 47's close body or row 49's v37.
    _, probe, _, _ = recording('n5tw-2117')
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925,
                           managed_application=True)
    opening = probe['emissions'][:2]
    assert [e['value'] for e in opening] == [7, 38]
    turn.seed_opening(opening, [], values=(7, 38))
    turn.finish_application(round(26.3 * FS), failure='P1 link ended; transfer unconfirmed')
    assert not turn.app_done and turn.close_context is None
    row, obs = n5tw_words()[0]
    turn.observe(RegisteredObservation(obs, Registered.NEW,
        responds_to=turn.last.stream_sample), now=obs.stream_sample + round(.245 * FS))
    next_key = turn.decide(obs.stream_sample + round(.245 * FS))
    assert (next_key.kind, next_key.value, next_key.header) == (Kind.SHORT, 38, 'B')
    turn.keyed()
    assert turn._opening_wait and turn.close_context is None
    for row, obs in n5tw_words()[1:]:
        turn.observe(RegisteredObservation(obs, Registered.NEW,
            responds_to=turn.last.stream_sample), now=obs.stream_sample + round(.245 * FS))
        turn._next = None
        turn._repeat(obs.stream_sample + round(.245 * FS), heard=obs.word)
        next_key = turn.keyed()
        assert next_key is not None and next_key.kind == Kind.SHORT and next_key.value != 37
        assert turn.close_context is None and turn.state != State.DOWN
        assert queue.tx_acked_bytes == 0
    turn.repeats = 30
    turn._repeat(turn.last.stream_sample + FS)
    assert turn.state != State.DOWN and turn.close_context is None


def test_n5tw_driver_keeps_the_recorded_t27_and_z27_opening_live():
    # Standing rule / rows 9,39: N5TW 21:17Z's T27 and three Z27s
    # are peer activity; neither the inherited P1 failure nor tries close it.
    _, probe, audio, submitted = recording('n5tw-2117')
    name = RECORDS['n5tw-2117']
    capture = OPERATOR_DATA / 'captures' / name
    opening = probe['emissions'][:2]
    run = onair._run_p4_link

    def after_probes(tx, stream, raster):
        stream.pos = stream.wall = opening[-1]['audio_end']
        tx.p4_probe.emissions = [e.copy() for e in opening]
        return run(tx, stream, raster)

    intervals = [(int(a), int(b)) for a, b in arms.own_transmissions(capture, probe)]
    assert all(np.any(submitted[a:b]) for a, b in intervals)
    with patch.dict(flights.CAPTURES, {'quiet-n5tw': str(capture)}), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: intervals), \
            patch.object(onair, '_run_p4_link', after_probes):
        replay = flights.replay('quiet-n5tw', queue=(), fail_at=26.3,
                                p4_breakin='stock', p4_data='long', p4_normal_long=True,
                                p4_long_level=3, p4_probe_t27_normal_short=True)
    heard = [r['word'] for r in replay.heard if r['kind'] == Kind.WORD
             and not r['provisional']]
    assert heard == ['T27'] * 5 + ['X27'] + ['Z27'] * 5
    keys = [e for e in replay.link_events if e['event'] == 'Keyed']
    assert keys and not any(e.get('value') == 37 or e.get('status') == 0x20 for e in keys)
    assert (keys[0]['kind'], keys[0]['value'], keys[0]['header']) == (Kind.SHORT, 38, 'B')
    assert replay.reason in ('capture ended', 'session ceiling')


def test_failed_p1_mail_does_not_spend_the_hold_but_fq_completion_does():
    # Standing rule: the N5TW P1 failure is not a mail-session end.
    host = SimpleNamespace(protocol=spec.Protocol.PACTOR1, _txbuf=0)
    mail = SimpleNamespace(done=True, session=SimpleNamespace(failure='P1 link ended'))
    budget = onair._HoldBudget(13)
    assert onair._mail_close(host, mail, budget, 14) is None and not budget.closed
    mail.session.failure = None
    assert onair._mail_close(host, mail, budget, 14) == 'the mail exchange completed'
    assert budget.closed


def test_a_broken_receive_ends_the_p1_hold():
    cleared = []
    host = SimpleNamespace(protocol=spec.Protocol.PACTOR1, _txbuf=0,
                           arq=SimpleNamespace(clear_unconfirmed=lambda: cleared.append(True)))
    mail = SimpleNamespace(done=True, session=SimpleNamespace(
        failure='expected STX or EOT, got byte 0x7c', receive_failed=True))
    budget = onair._HoldBudget(13)
    assert onair._mail_close(host, mail, budget, 14).startswith('the mail exchange failed')
    assert budget.closed and cleared


def test_n5tw_opening_cannot_be_closed_by_id_or_application_clocks():
    # Standing rule / rows 9,39: N5TW 21:17Z's live opening has
    # no row-47 close authorization from an ID or local session deadline.
    _, probe, _, _ = recording('n5tw-2117')
    turn, _ = machine(data='long', managed_application=True, session_end=1)
    turn.seed_opening(probe['emissions'][:2], [], values=(7, 38))
    at = turn.last.stream_sample + FS
    turn.close_for_identification(at)
    assert turn.state == State.ISS_LADDER and not turn.app_done
    assert turn.close_context is None and not turn._application_limits(at)


def test_n5tw_decoded_control_survives_an_internal_output_fault():
    # Standing rule / stock reference facts (12-12) §7: N5TW 21:17Z's CS1
    # is live peer traffic; no stock tape authorizes a local-output abort.
    host, _ = p1_link()
    _, at, got = controls('n5tw-2117')[1]
    host.on_rx_event(rxfront.Event(at / FS, 'cs', '', protocol='PACTOR-1', cs=got.index))
    host._host_output_abort_pending = True
    host.service_host_output()
    assert host.arq.state == arq.State.CONNECTED and not host.arq._qrt_pending
    host.arq.on_host_abort()
    assert host.arq.state == arq.State.DISCONNECTED


def test_n5tw_entry_refusal_keeps_the_live_p1_hold():
    # Standing rule / stock reference facts (12-12) §7: N5TW 21:20Z's CS4 is
    # decoded peer activity. No stock tape authorizes an unkeyed-probe close.
    host, _ = p1_link()
    _, at, got = controls('n5tw-2120')[8]
    host.on_rx_event(rxfront.Event(at / FS, 'cs', '', protocol='PACTOR-1', cs=got.index))
    probe = SimpleNamespace(emissions=[])
    assert onair._p4_unkeyed_probe_keeps_p1(host, probe)
    probe.emissions = [recording('n5tw-2117')[1]['emissions'][0]]
    assert not onair._p4_unkeyed_probe_keeps_p1(host, probe)
    probe.emissions = []
    host.arq._p1_silent_cycles = 70
    assert not onair._p4_unkeyed_probe_keeps_p1(host, probe)
    host.arq.on_host_abort()
    assert not onair._p4_unkeyed_probe_keeps_p1(host, probe)


def test_n5tw_short_fragment_does_not_claim_a_receiver_level(capsys, tmp_path):
    # Standing rule: the 21:17Z warning measured hold 11's 2 ms
    # fragment, not the control-bearing receive window or preflight level.
    log, _, audio, _ = recording('n5tw-2117')
    assert 'captured 0.002 s' in log and 'RX level 0.0001 RMS' in log
    evidence = onair._CycleEvidence(SimpleNamespace(), SimpleNamespace(record_audio=False), None, tmp_path)
    with patch.object(evidence, 'input_loss', return_value=False), \
            patch.object(onair, '_peer_bursts', return_value=[]), \
            patch.object(onair, '_report_collision'):
        evidence.record('fragment', audio[1129376:1129472], 1129376)
        assert 'DEAF' not in capsys.readouterr().out
        evidence.record('full', np.full(round(.12 * FS), .0001, np.float32), 0)
        assert 'DEAF' in capsys.readouterr().out


@pytest.mark.parametrize('held_on_purpose', [False, True])
def test_a_p1_peer_that_only_answers_is_held_for_the_ceiling(held_on_purpose):
    """Ten minutes with no byte moved end the hold, as at the other levels. A host
    that holds the link, such as a chat or a board, ends it itself."""
    host, _ = p1_link()
    budget = onair._HoldBudget(96, unbounded=held_on_purpose)
    due = None
    for h in range(1, onair.HOLD_MAX_CYCLES + 3):
        host.arq._p1_silent_cycles = 0
        budget.spend(1)
        if onair._hold_close_due(host, budget, h):
            due = h
            break
    assert due == (None if held_on_purpose else onair.HOLD_MAX_CYCLES)
    if due:
        assert 'ceiling' in budget.ran_out
