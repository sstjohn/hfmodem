# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4oracle
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_k4msu_0053_1216 as k00
from hfmodem.tests.shrike import test_p4_ws8eoc_0524_1216 as w05
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import FS, n, read_word
from hfmodem.tests.shrike.test_p4_slot_api_1216 import ledger
from hfmodem.tests.shrike.test_p4turn import machine


def timing(recorded):
    plan = recorded['config']['timing_plan']
    return replace(TxTimingPlan(**{f.name: plan[f.name] for f in fields(TxTimingPlan)
                                  if f.name in plan}), p4_audio_input='', p4_audio_output='')


def monitor_spans(recorded):
    # Rule 1: these flights' submitted monitor starts at enqueue + 756 +
    # TX latency; retain the gate's 8 ms/25 ms capture-edge guards.
    latency = recorded['config']['timing_plan']['latency_samples']
    spans = []
    for e in recorded['emissions']:
        start = e.get('output_enqueue_sample', e['audio_start']-2532)+756+latency
        if e['audio_end'] > e['audio_start']:
            spans.append((max(0, start-n(.008)), start+e['audio_end']-e['audio_start']+n(.025)))
    return spans


def test_k00_request_keys_in_its_own_slot_and_the_first_recorded_v27_grants_it():
    # Rows 26/30/46 and rule 1, K4MSU 12-16 00:53Z: refused in flight, the
    # request keys at 2910382 here and the V27 behind it grants the turn.
    recorded, audio, submitted = k00.recording()
    rows = [e for e in recorded['emissions'] if e.get('payload')][:4]
    source = b''.join(bytes.fromhex(e['payload']) for e in rows)
    assert source.startswith(b';FW: W9SSJ\r') and source.endswith(b'F> 9E\r')
    request = next(e for e in recorded['emissions'] if e['audio_start'] == 2850382)
    sent = decode(submitted, request['output_enqueue_sample'], Kind.BODY)
    assert sent.frame.status.byte == 0x40 and sent.frame.data == b'\x1e'*31
    grants = [read_word(audio, at, 2.) for at in (2954855, 3014858)]
    assert [o.word for o in grants] == ['V27', 'V27']
    run, init = onair._run_p4_link, P4Turn.__init__
    turns, delivered = [], []

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:n(72.)]
        stream.key_notice, stream.tx_latency_n = 1476, timing(recorded).latency_samples
        tx.p4_link_host.deliver = delivered.append

        def initialized(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'managed_application': True,
                                'wall_clock': lambda: stream.sample_now()/FS})
            turns.append(turn)

        with patch.object(P4Turn, '__init__', initialized):
            return run(tx, stream, raster)

    options = {k: tuple(v) if isinstance(v, list) else v
               for k, v in recorded['config'].items() if k.startswith('p4_')}
    with patch.dict(flights.CAPTURES, {'slotrc2-k00': k00.CAPTURE}), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: monitor_spans(recorded)), \
            patch.object(onair, '_run_p4_link', suffix):
        probe = flights.replay('slotrc2-k00', read_window=0., read_partial=0.,
            queue=((2623698/FS, compress.Supervisor().feed(source)),),
            **{**options, 'tx_timing_plan': timing(recorded)})
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    before = [e for e in keys if 2760000 < e['at'] < 2910381]
    # Our body answers the gateway's counters at 56.610 and 58.458 (row 28).
    assert [(e['at'], e['kind'], e['status']) for e in before] == [
        (2761670, Kind.BODY, 0), (2850382, Kind.BODY, 0)]
    assert before[0]['payload'] == before[1]['payload'] == source[:31].hex()
    # We ask again in our own slot, not at V27+.925.
    again, = [e for e in keys if 2910380 <= e['at'] < 2970382]
    assert (again['at'], again['status'], again['payload']) == (2910382, 0x40, '')
    ladder = [e for e in keys if 2970382 <= e['at'] < 3330624]
    assert [(e['at'], e['kind'], e['value'], e['header']) for e in ladder] == [
        (2970382+k*60000, Kind.SHORT, value, header)
        for k, (value, header) in enumerate(((13, 'A'), (13, 'B'), (49, 'A'),
                                            (49, 'B'), (53, 'A'), (53, 'B')))]
    assert turns[0].outbox.arq.tx_acked_bytes == 0
    assert len(b''.join(delivered)) == 226
    assert not [e for e in probe.link_events if e['event'] == 'slot-fault']


def w05_body(at):
    return replace(decode(w05.recording()[1], at, Kind.BODY, -2.02), stream_sample=at)


@pytest.mark.parametrize('path', ['ordinary', 'slot'])
def test_w05_taken_v45_b_keeps_v27_and_the_new_v12_changes_it(path):
    # Row 35b, WS8EOC 12-16 05:24Z, v45/B at 7095093/7155083:
    # both copies keep V27; row 38's distinct v12 at 7215105 takes X27.
    audio = w05.recording()[1]
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    turn._open_receive_epoch(6795085)
    turn._next = Proposal(Kind.WORD, 6750722, word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    bodies = [w05_body(at) for at in (6795085, 6975113)]
    assert bodies[0].frame == bodies[1].frame
    for body in bodies:
        due = body.stream_sample+n(.925)
        turn.observe(RegisteredObservation(body, Registered.NEW), now=due-turn.lead-1)
        answer = turn.decide(due-turn.lead)
        assert answer.word == 'X27' and answer.stream_sample == due
        turn.keyed()
    for at, value, header, word in ((7095093, 45, 'B', 'V27'),
                                    (7155083, 45, 'B', 'V27'),
                                    (7215105, 12, 'A', 'X27')):
        origin = at-n(.1)
        decoded = p4oracle.robust_at(audio[origin:at+n(.85)], FS, .1, -1.87)
        assert (decoded['p4_value'], decoded['p4_hdr']) == (value, header)
        obs = Observation(Kind.SHORT, FS, origin, decoded['first_chip'], at, .76,
            -1.87, decoded['coherence'], header=header, value=value,
            walsh_peak=decoded['p4_walsh_peak'], placed=True)
        reg = RegisteredObservation(obs, Registered.NEW)
        due, completed = at+n(.925), at+n(.842)
        if path == 'slot':
            turn.arm(due)
            before = ledger(turn, queue)
            answer = turn.replace(due, [(reg, completed)], now=completed, publishable=lambda: True)
            assert ledger(turn, queue) == before
        else:
            turn.observe(reg, now=completed)
            answer = turn.decide(due-turn.lead)
        assert (answer.stream_sample, answer.word, answer.current_slot) == (due, word, at)
        assert turn.keyed() == answer
    assert delivered == [] and queue.tx_acked_bytes == 0


@pytest.mark.parametrize('role', [Role.IRS, Role.ISS])
def test_w05_late_body_rephases_only_its_receiver_answer_across_the_scoped_read(role):
    # Rules 1/34, WS8EOC 12-16 05:24Z: CRC completes at 6851991,
    # after held V27 6839482. A sender still owns its WORD clock (row 2).
    body = w05_body(6795085)
    assert body.frame.status.byte == 0 and body.frame.data == b'\x1e'*31
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    rx.note_emission(Emission(Kind.WORD, role, 6839482, .244, word='V27'))
    primary = rx.clock = Clock(Expect.PACKET, 6886322, .330, 1.25, -2.02)
    old = Clock(Expect.WORD, 6795085, .325, 1.25, -2.02)
    head = replace(read_word(w05.recording()[1], 6795085, -2.02), extent_s=.796)
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925)
    turn._next = Proposal(Kind.WORD, 6839482, word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    reg = RegisteredObservation(body, Registered.ENRICHED)
    turn.observe(reg, now=6851991)
    with rx.scoped_clock(old):
        rx._emit(head, [])
        rx._emit(body, [])
        onair._p4_late_body_clock(turn, rx, reg)
    if role == Role.IRS:
        assert rx.clock is not primary
        assert (rx.clock.expects, rx.clock.next_due, rx.clock.cycle_s) == (
            Expect.PACKET, 6855085, 1.25)
    else:
        assert rx.clock is primary and primary.next_due == 6886322


def test_w05_delayed_take_keys_on_the_recovered_body_slot_and_keeps_its_repeat_word():
    # Rules 1/34/35b, WS8EOC 12-16 05:24Z: the late 6795085 fill
    # cannot take the old 6930722 slot inside the body's 6915072 onset.
    recorded, audio, _ = w05.recording()
    body = w05_body(6795085)
    run, init = onair._run_p4_link, P4Turn.__init__
    turns = []

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:n(146.5)]
        stream.pos = stream.wall = 6851991
        stream.key_notice, stream.tx_latency_n = 1476, timing(recorded).latency_samples
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = -2.02
        head = replace(read_word(audio, 6795085, -2.02), extent_s=.796)
        rx.note_emission(Emission(Kind.WORD, Role.IRS, 6839482, .244, word='V27'))
        rx.clock = Clock(Expect.PACKET, 6886322, .330, 1.25, -2.02)
        with rx.scoped_clock(Clock(Expect.WORD, 6795085, .325, 1.25, -2.02)):
            rx._emit(head, [])
            rx._emit(body, [])

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **kwargs)
            turns.append(turn)
            turn._open_receive_epoch(6795085)
            turn._next = Proposal(Kind.WORD, 6839482, word='V27', state=State.IRS_ANSWER)
            turn.keyed()
            reg = RegisteredObservation(body, Registered.ENRICHED)
            turn.observe(reg, now=6851991)
            onair._p4_late_body_clock(turn, rx, reg)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    capture = OPERATOR_DATA/'captures'/w05.RECORD
    if not capture.exists():
        capture = w05.COPIED/w05.RECORD
    with patch.dict(flights.CAPTURES, {'slotrc2-w05': str(capture)}), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: monitor_spans(recorded)), \
            patch.object(onair, '_run_p4_link', suffix):
        probe = flights.replay('slotrc2-w05', queue=(), read_window=.004, read_partial=.003,
            p4_data='long', p4_breakin='stock', p4_answer_offset=.925,
            p4_long_answer_offset=3.425, tx_timing_plan=timing(recorded))
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert not [e for e in keys if 6915072 <= e['at'] < 6915072+n(.796)]
    current, = [e for e in keys if abs(e['at']-6959472) < n(.003)]
    assert (current['word'], current['current_slot']) == ('X27', 6915072)
    repeat, = [e for e in keys if abs(e['at']-7019513) < n(.003)]
    assert repeat['word'] == current['word']
    assert turns[0].outbox.arq.tx_acked_bytes == 0
    assert not [e for e in probe.link_events if e['event'] == 'slot-fault']
