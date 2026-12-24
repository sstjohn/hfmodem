# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import fields, replace
from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, tape
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261216T222723946066Z-8d19100e-aad7-4ab8-a20f-0b4983e08a31'
COPIED = FLIGHT_RECORDS / 'flights-1216i'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not capture.exists():
        capture = COPIED / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    return probe, tape(capture), tape(capture, 'submitted-tx.json')


def emission(at):
    return next(e for e in recording()[0]['emissions'] if e['audio_start'] == at)


def bootstrap():
    turn, queue = machine(role='irs', data='long', long_level=3, breakin='stock',
        managed_application=True, answer_offset=.925, long_answer_offset=3.425,
        prekey_lead=.079, wall_clock=lambda: 0.)
    turn.allow_breakin = False
    turn._open_receive_epoch(1682473)
    turn._next = Proposal(Kind.WORD, 1682473, word='V27', state=State.IRS_ANSWER,
                          purpose='peer-grant', current_slot=1638073)
    turn.keyed()
    for at in (1742520, 1802500, 1862473):
        assert emission(at)['word'] == 'V27'
        turn._next = Proposal(Kind.WORD, at, word='V27', state=State.IRS_ANSWER,
                              purpose='repeat-request', repeat=True)
        turn.keyed()
    assert turn._held_answer is None and not turn._bytes_waiting()
    return turn, queue


@cache
def receiver_words():
    probe, audio, _ = recording()
    rows = [h for h in probe['heard'] if h['kind'] == Kind.WORD
            and not h['provisional'] and h['outcome'] in ('extended', 'confirmed')
            and h['onset_sample'] >= 1846887]
    return [(row, read_word(audio, row['onset_sample'], row['cfo_hz'])) for row in rows]


def test_k5rav_crossing_and_both_receiver_word_lanes():
    # Rows 22/26/34/46 / K5RAV-20m 22:27Z: our V27 grants the
    # 34.127 greeting body; the later bare V27 run is the peer receiving.
    probe, audio, submitted = recording()
    body = decode(audio, 1638073, Kind.BODY, 3.316)
    assert body.frame.status.byte == 0
    assert body.frame.data == b'RMS Trimode 1.4.4.9\r\nW9SSJ has '
    assert body.stream_sample/FS == pytest.approx(34.126521, abs=3/FS)
    for at, value in ((1533674, 13), (1593674, 12)):
        start = emission(at)['output_enqueue_sample']
        short = p4oracle.robust_at(submitted[start-n(.1):start+n(.85)], FS, .1, 0.)
        assert (short['p4_value'], short['p4_hdr'], short['p4_walsh_peak']) == (value, 'A', 64)
    words = receiver_words()
    assert len(words) == 18
    assert [obs.word for _, obs in words] == ['V27']*18
    for row in probe['emissions']:
        if row['audio_start'] >= 1682473:
            assert row['kind'] == Kind.WORD and row['word'] == 'V27'
            obs = read_word(submitted, row['output_enqueue_sample'], 0.)
            assert obs.word == 'V27'


@pytest.mark.parametrize('bad', [None, 'weak', 'unexpected', 'provisional', 'phase'])
def test_row46_k5rav_bootstrap_words_do_not_require_a_previously_decoded_packet(bad):
    # Row 46 / mon 4000.717-4008.223, K5RAV-20m 22:27Z:
    # an unread greeting does not make two qualified receiver V27s ours
    # to answer again. No stock tape covers this late-read crossing.
    turn, queue = bootstrap()
    words = receiver_words()
    first_row, first = words[0]
    turn.observe(RegisteredObservation(first, Registered.NEW), now=first_row['received_at_sample'])
    assert turn.state == State.IRS_ANSWER and turn._next is None
    turn._next = turn.held_answer(1922473)
    assert turn.keyed().word == 'V27'
    row, obs = words[1]
    if bad in ('weak', 'unexpected', 'provisional'):
        obs = replace(obs, **{bad: True})
    elif bad == 'phase':
        obs = replace(obs, stream_sample=obs.stream_sample+n(.15))
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=row['received_at_sample'])
    due = 1982473
    if bad is not None:
        assert turn.state == State.IRS_ANSWER
        assert turn.held_answer(due).word == 'V27'
        assert queue.tx_acked_bytes == 0 and turn.close_context is None
        return
    proposal = turn.decide(due-turn.lead)
    assert proposal is not None
    assert (proposal.stream_sample, proposal.kind, proposal.value, proposal.header) == (
        due, Kind.SHORT, 13, 'A')
    assert proposal.control_run is not None and turn.can_key(proposal)
    assert not turn._bytes_waiting() and queue.tx_acked_bytes == 0
    assert (turn.data_kind, turn.long_level) == (Kind.LONG, 3)
    keys = [turn.keyed()]
    # Rows 2/18/46, k0003 1488.061: unchanged V27 takes no v13, and after
    # three copies the empty turn offers a normal short.
    for row, obs in words[3:9]:
        turn.observe(RegisteredObservation(obs, Registered.NEW,
                     responds_to=turn.last.stream_sample), now=obs.stream_sample+n(.245))
        at = turn.last.stream_sample+n(1.25)
        if turn._next is None:
            turn.silence(at-turn.lead, answer_due=at)
            turn.decide(at-turn.lead)
        keys.append(turn.keyed())
    assert [(p.stream_sample, p.kind, p.value, p.header) for p in keys] == [
        (due+i*n(1.25), kind, value, header)
        for i, (kind, value, header) in enumerate((
            (Kind.SHORT, 13, 'A'), (Kind.SHORT, 13, 'B'), (Kind.SHORT, 13, 'A'),
            (Kind.NORMAL, None, 'A')) + ((Kind.NORMAL, None, 'B'),)*3)]
    assert keys[-1].status == 0x41
    assert all(p.payload == b'' for p in keys)
    assert queue.tx_acked_bytes == 0 and turn.close_context is None


def test_k5rav_driver_restores_the_sender_after_the_unread_greeting():
    # Row 46 / K5RAV-20m 22:27Z: stop at our first corrected key;
    # the later taped V27s answer the flown bootstrap words.
    probe, raw, submitted = recording()
    audio, spans = raw.copy(), []
    for entry in probe['emissions']:
        start = entry.get('output_enqueue_sample', entry['audio_start']-1092)
        length = entry['audio_end']-entry['audio_start']
        assert submitted[start:start+length].any()
        # Rule 1 / K5RAV 22:27Z: the monitor's ADC/DAC and latency
        # displacement is 756+336 samples from the submitted lane.
        left = start+756+336
        spans.append((left-n(.008), left+length+n(.025)))
    for left, right in spans:
        audio[max(0, left):right] = 0
    audio = audio[:n(41.7)]
    opening = probe['emissions'][0]
    first = emission(1802500)
    stream = Stream(audio)
    stream.pos = stream.wall = first['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1476, 128, 336
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now()+stream.key_notice-at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [first.copy()]
    tx.p4_probe.received = []
    tx.p4_probe.handoff_audio = None
    tx.p4_probe.peer_breakin = True
    tx.p4_probe.values = (7, 38)
    for name, value in probe['config'].items():
        if name.startswith('p4_'):
            setattr(tx.p4_link_options, name, value)
    plan = probe['config']['timing_plan']
    tx.p4_link_options.tx_timing_plan = replace(TxTimingPlan(**{
        field.name: plan[field.name] for field in fields(TxTimingPlan) if field.name in plan}),
        p4_audio_input='', p4_audio_output='')
    tx.p4_link_options.p4_link_timeout = (len(audio)-stream.pos)/FS
    rx = tx.sessrx.p4
    take, emit, init = stream.take_until, tx._tx, P4Turn.__init__
    turns = []
    def seeded(turn, *args, **kwargs):
        init(turn, *args, **kwargs)
        turn.allow_breakin = False
        turn._open_receive_epoch(1682473)
        for at in (1682473, 1742520, 1802500):
            turn._next = Proposal(Kind.WORD, at, word='V27', state=State.IRS_ANSWER,
                purpose='peer-grant' if at == 1682473 else 'repeat-request', repeat=at != 1682473)
            turn.keyed()
        rx.cfo_hz = 2.8438617221702054
        rx.note_emission(Emission(Kind.WORD, Role.IRS, first['audio_start'], .244, word='V27'))
        rx.clock = Clock(Expect.PACKET, first['audio_start']+n(.325), .325, 1.25, rx.cfo_hz)
        turns.append(turn)
    def feed(end):
        start = stream.pos
        part = take(max(start, end))
        stream.wall = stream.pos
        for left, right in spans:
            if start < right and stream.pos > left:
                rx.note_gap(max(start, left), min(stream.pos, right))
        return part
    def key(wave, what):
        emit(wave, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = stream.pos
    stream.take_until, tx._tx = feed, key
    with ExitStack() as stack:
        declared(stack, stream)
        init = P4Turn.__init__
        stack.enter_context(patch.object(P4Turn, '__init__', seeded))
        onair._run_p4_link(tx, stream, onair._MasterGrid(opening['audio_start'] % n(1.25),
            n(1.25), 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    recovery = next(e for e in keys if e['at'] > first['audio_start'] and e['kind'] == Kind.SHORT)
    assert (recovery['value'], recovery['header']) == (13, 'A')
    # Rule 1: the seeded 37.552083 word owns its 1.250-second raster.
    assert recovery['at'] == 1802500+3*n(1.25)
    assert not [e for e in keys if e['at'] >= recovery['at'] and e['kind'] == Kind.WORD]
    assert turns[0].outbox.arq.tx_acked_bytes == 0
    assert turns[0].close_context is None
