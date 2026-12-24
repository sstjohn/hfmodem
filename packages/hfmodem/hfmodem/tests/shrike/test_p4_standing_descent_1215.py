# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import fields, replace
from unittest.mock import patch

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4host, p4longnative, p4oracle
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import P4Turn
from hfmodem.tests.shrike import test_p4_ws8eoc_0524_1216 as w05
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4_shared_turns_1215 import key_answer, packet, receive, receiver


def tape():
    probe, raw, submitted = w05.recording()
    audio, spans = raw.copy(), []
    for entry in probe['emissions']:
        start = entry.get('output_enqueue_sample', entry['audio_start']-n(.05275))
        length = entry['audio_end'] - entry['audio_start']
        assert submitted[start:start+length].any()
        # Rule 1 / W05 05:24Z: the flown monitor follows enqueue by
        # 756 ADC/DAC + 336 latency samples; it is not gateway input.
        left = start + 756 + 336
        spans.append((left-n(.008), left+length+n(.025)))
    for left, right in spans:
        audio[max(0, left):right] = 0
    return probe, audio, spans


def test_w05_full_prefix_receiver_recovery_keys_v13_and_offers_the_turn():
    # Rows 2/3/35b/46 / W05 05:24Z: the login-only prefix leaves an
    # empty sender; the later fixed V27s are receiver words, not new takes.
    probe, audio, spans = tape()
    opening = probe['emissions'][0]
    stream = Stream(audio)
    stream.pos = stream.wall = opening['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1476, 128, 336
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now()+stream.key_notice-at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [opening.copy()]
    tx.p4_probe.values = probe.get('values') or (7, 38)
    for name, value in probe['config'].items():
        if name.startswith('p4_'):
            setattr(tx.p4_link_options, name, value)
    plan = probe['config']['timing_plan']
    tx.p4_link_options.tx_timing_plan = replace(TxTimingPlan(**{
        field.name: plan[field.name] for field in fields(TxTimingPlan) if field.name in plan}),
        p4_audio_input='', p4_audio_output='')
    tx.p4_link_options.p4_link_timeout = (len(audio)-stream.pos)/FS
    rows = [e for e in probe['emissions'] if e.get('payload') and e['audio_start'] < 2641917]
    login = b''.join(bytes.fromhex(e['payload']) for e in rows)
    assert len(login) == 106 and login.startswith(b';FW: W9SSJ\r') and login.endswith(b'F> 92\r')
    take, queued, rx = stream.take_until, False, tx.sessrx.p4
    def feed(end):
        nonlocal queued
        if not queued and end >= 1363980:
            tx.p4_link_host.arq.on_host_data(compress.Supervisor().feed(login))
            queued = True
        start = stream.pos
        part = take(max(start, end))
        stream.wall = stream.pos
        for left, right in spans:
            if start < right and stream.pos > left:
                rx.note_gap(max(start, left), min(stream.pos, right))
        return part
    stream.take_until = feed
    emit = tx._tx
    def key(wave, what):
        emit(wave, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = stream.pos
    tx._tx = key
    recoveries = []
    standing, adapter, native = P4Turn._standing_turn, p4host.P4Host, p4longnative.backend
    assert native is not None
    def recover(turn, due, *args):
        recoveries.append((due, turn.data_kind, turn.long_level, turn.outbox.arq.tx_acked_bytes))
        return standing(turn, due, *args)
    def advance(job, deadline):
        budget = job.component_budget
        try:
            while not job.done and (deadline is None or stream.sample_now()/FS < deadline):
                before = job.tier, job.member_index, job.calls
                step = 0 if job.tier == 0 else 1 if job.tier <= 2 else 2
                limit = job.calls+step
                job.component_budget = min(budget, limit) if budget is not None else limit
                native(job, None)
                if before == (job.tier, job.member_index, job.calls):
                    break
        finally:
            job.component_budget = budget
    with ExitStack() as stack:
        declared(stack, stream)
        stack.enter_context(patch.object(p4longnative, 'backend', advance))
        stack.enter_context(patch.object(P4Turn, '_standing_turn', recover))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda h, **kw: adapter(h, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(opening['audio_start'] % n(1.25),
            n(1.25), 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    assert [(due, kind, level) for due, kind, level, _ in recoveries] == [(7379505, Kind.LONG, 3)]
    committed = recoveries[0][3]
    assert committed > 0
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    assert [(e['at'], e['word']) for e in keys if 7095093 < e['at'] < 7303863] == [
        (7139493, 'V27'), (7199483, 'V27'), (7259505, 'X27')]
    assert [(e['at'], e['kind'], e['value'], e['header']) for e in keys if e['at'] >= 7379505] == [
        (7379505+i*n(1.25), kind, value, header)
        for i, (kind, value, header) in enumerate((
            *((Kind.SHORT, 13, header) for header in 'ABA'),
            *((Kind.NORMAL, None, header) for header in 'ABBB')))]
    # An empty turn keys v13 three times unanswered (row 3, S4 76.29), then
    # offers the turn in a normal on the short raster (row 18, k0003 1488.061).
    assert (keys[-1]['status'], keys[-1]['state'], keys[-1]['purpose']) == (0x41, 'ISS_HOLD', 'fill')
    assert all(e['payload'] == '' for e in tx.p4_probe.emissions if e['audio_start'] >= 7379505)
    assert tx.p4_link_host.arq.tx_acked_bytes == committed
    assert not [e for e in tx.p4_probe.link_events if e['event'] == 'slot-fault']


def test_w05_receiver_recovery_after_normal_continuation_restores_the_payload_form():
    # Row 13's normal continuation retains BODY mode; the sender restored
    # behind W05 05:24Z's receiver V27s holds nothing and offers the turn.
    # This prior-normal local state has no stock late-recovery tape.
    turn, queue, delivered = receiver()
    turn.data_kind, turn.long_level, turn.ladder = Kind.BODY, 2, ()
    control = packet('w05', 7215105, Kind.SHORT)
    receive(turn, control)
    last = key_answer(turn, control)
    for index, at in enumerate((7303863, 7363877)):
        if index:
            turn._next = turn._held_proposal(last.stream_sample+n(1.25))
            turn.keyed()
        word = read_word(w05.recording()[1], at, control.cfo_hz)
        assert word.word == 'V27'
        turn.observe(RegisteredObservation(word, Registered.NEW), now=at+n(.245))
    keys = [turn.keyed()]
    restored = turn.data_kind, turn.long_level
    _, audio, _ = tape()
    heard = []
    for at in (7423888, 7483875, 7543902, 7603905, 7663905, 7723905):
        origin = at-n(.1)
        obs = p4oracle.word_at(audio[origin:at+n(.245)], FS, origin, .1,
            cfo_hz=control.cfo_hz, whole=True, reacquire=True,
            expected_words=('X27', 'V27', 'T27', 'U27', 'Y27', 'Z27', 'W27'))
        heard.append(obs.word if obs is not None else None)
        if obs is not None:
            turn.observe(RegisteredObservation(obs, Registered.NEW,
                responds_to=keys[-1].stream_sample), now=at+n(.245))
        if turn._next is None:
            turn.silence(turn._own_slot()-turn.lead)
            turn.decide(turn._own_slot()-turn.lead)
        keys.append(turn.keyed())
    assert heard == ['V27', 'V27', 'V27', None, None, None]
    assert [(p.stream_sample, p.kind, p.value, p.header) for p in keys] == [
        (7379505+i*n(1.25), kind, value, header)
        for i, (kind, value, header) in enumerate((
            (Kind.SHORT, 13, 'A'), (Kind.SHORT, 13, 'B'), (Kind.SHORT, 13, 'A'),
            (Kind.NORMAL, None, 'A')) + ((Kind.NORMAL, None, 'B'),)*3)]
    # Rows 18/26, k0003 1488.061: the empty turn offers a normal short.
    assert (keys[-1].status, keys[-1].payload, keys[-1].purpose) == (0x41, b'', 'fill')
    assert restored == (Kind.LONG, 3)
    assert (turn.data_kind, turn.long_level) == restored
    assert queue.tx_acked_bytes == 0 and not delivered and turn.close_context is None
