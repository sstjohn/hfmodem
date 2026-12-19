# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4host
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.shrike.ledger import Packet, Word, committed
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, preset
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_k4msu_0053_1216 import (
    recording, replay as message_replay, taken,
)
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4turn import machine

FIRST = 7971815


def requests():
    return [e for e in recording()[0]['emissions']
            if e.get('kind') == Kind.BODY and n(153) < e['audio_start'] < FIRST]


@cache
def packets():
    probe, audio, submitted = recording()
    result = []
    for row in probe['heard']:
        if not row.get('crc_ok') or not n(152) < row['onset_sample'] < n(163):
            continue
        obs = decode(audio, row['onset_sample'], Kind(row['kind']), row['cfo_hz'],
                     previous=(row['status'] - 1) & 3)
        assert (obs.frame.status.byte, obs.frame.data) == (
            row['status'], bytes.fromhex(row['data']))
        result.append((row, replace(obs, stream_sample=row['onset_sample'])))
    for row in requests():
        obs = decode(submitted, row['output_enqueue_sample'], Kind.BODY, previous=3)
        assert obs.frame.status.byte == 0x40 and obs.frame.data == b'\x1e' * 31
    return result


def seed(turn, rx=None):
    turn._opening = False
    turn.state = State.IRS_ANSWER
    events = [(row['received_at_sample'], 'rx', row, obs) for row, obs in packets()]
    events += [(row['audio_start'], 'tx', row, None) for row in requests()]
    for at, side, row, obs in sorted(events, key=lambda e: e[0]):
        if side == 'rx':
            turn.observe(RegisteredObservation(obs, Registered.ENRICHED,
                responds_to=row['responds_to']), now=at)
        else:
            turn._body(at, 0x40, State.IRS_BREAKIN)
            turn.keyed()
            if rx is not None:
                rx.note_emission(Emission(Kind.BODY, Role.ISS, at,
                    (row['audio_end'] - at) / FS, packet_reply=True))
    turn._recover_peer_turn()
    turn._held_answer = turn._accepted_proposal = turn._deferred = None
    turn._next = Proposal(Kind.WORD, FIRST, word='X27', state=State.IRS_ANSWER,
                          purpose='repeat-request', current_slot_accepted=False)
    first = turn.keyed()
    assert turn._request_standing(answers=True).stream_sample == requests()[-1]['audio_start']
    assert not turn._bytes_waiting() and not turn.app_done
    if rx is not None:
        rx.observations.extend(obs for _, obs in packets())
        rx.peer_onset, rx.cfo_hz = packets()[-1][1].stream_sample, packets()[-1][1].cfo_hz
        rx.note_emission(Emission(Kind.WORD, Role.IRS, FIRST, 11621 / FS, word='X27'))
        rx.clock = Clock(Expect.WORD, FIRST + n(.925), .925, 1.25, rx.cfo_hz)
    return first


@cache
def words():
    probe, audio, _ = recording()
    rows = [h for h in probe['heard'] if h.get('word') == 'V27' and not h['provisional']
            and n(167) < h['onset_sample'] < n(169)]
    assert len(rows) == 2
    result = []
    for row in rows:
        obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
        assert obs.word == 'V27' and obs.score > .98
        assert row['responds_to'] is None
        result.append((row, replace(obs, stream_sample=row['onset_sample'],
                                   extent_s=row['extent_s'])))
    return result


@pytest.mark.parametrize('bad', [None, 'phase', 'weak', 'carrier', 'unasked'])
def test_empty_standing_request_takes_the_late_v27_run_without_source_credit(bad):
    turn, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079, managed_application=True)
    seed(turn)
    if bad == 'unasked':
        turn._emissions = {FIRST: turn.last}
    for index, (row, obs) in enumerate(words(), 1):
        if bad == 'phase':
            obs = replace(obs, stream_sample=obs.stream_sample + n(.15))
        elif bad == 'weak':
            obs = replace(obs, weak=True)
        elif bad == 'carrier':
            obs = replace(obs, cfo_hz=113.)
        due = FIRST + index * n(1.25)
        turn._next = replace(turn.last, stream_sample=due, repeat=True)
        turn.keyed()
        turn.observe(RegisteredObservation(obs, Registered.CONFIRMED),
                     now=row['received_at_sample'])
    # Class B / row 46, mon 4000.717-4008.223 and K5RAV-20m
    # 12-16 22:27Z: a qualified receiver run restores our sender even
    # without a prior request; requiring one had no stock authority.
    if bad not in (None, 'unasked'):
        assert turn.state == State.IRS_ANSWER
        assert turn._next is None or turn._next.kind == Kind.WORD
    else:
        p = turn._next
        assert (p.kind, p.value, p.header) == (Kind.SHORT, 13, 'A')
        assert p.stream_sample == FIRST + n(3 * 1.25)
        assert turn.can_key(p)
        assert turn._held_answer is None and turn._deferred is None
        assert turn.close_context is None and not turn.app_done
    assert queue.tx_acked_bytes == 0 and not queue._outbuf and not turn.outbox.inflight


def test_tail_turn_does_not_change_the_earlier_delivered_message_bytes():
    # Class B / CUTCOUNT: only the prefix uses K4MSU's recorded answers.
    # The completed exchange uses S1's taken v8/v59/SF8 continuation;
    # the old restart's tape words cannot answer these changed emissions.
    turn, queue, keys, message, answers = message_replay.__wrapped__()
    before = queue.tx_acked_bytes
    assert before == len(message) == 492
    assert taken(keys, answers) == message
    packets = [Packet.proposal(p) for p in keys.values()]
    ledger_words = [Word(o.stream_sample, o.word, r['responds_to']) for r, o in answers]
    assert committed(packets, ledger_words, previous='Y27')[0] == message
    seed(turn)
    for row, obs in words():
        turn.observe(RegisteredObservation(obs, Registered.CONFIRMED),
                     now=row['received_at_sample'])
    assert turn._next.kind == Kind.SHORT and turn._next.value == 13
    assert taken(keys, answers) == message
    assert committed(packets, ledger_words, previous='Y27')[0] == message
    assert queue.tx_acked_bytes == before
    assert not queue._outbuf and not turn.outbox.inflight


def test_driver_empty_request_leaves_x27_for_the_granted_idle_ladder():
    recorded, raw, _ = recording()
    audio = raw[:n(173)].copy()
    spans = [(e['audio_start'], e['audio_end']) for e in recorded['emissions']]
    for left, right in spans:
        audio[left:right] = 0
    first = next(e for e in recorded['emissions'] if e['audio_start'] == FIRST)
    stream = Stream(audio)
    stream.pos = stream.wall = first['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1476, 128, 336
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [first.copy()]
    tx.p4_probe.values = (7, 38)
    for key, value in preset().items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio) - stream.pos) / FS
    tx.p4_link_options.tx_timing_plan = TxTimingPlan(
        'ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)
    rx = tx.sessrx.p4
    take = stream.take_until

    def feed(end):
        start = stream.pos
        part = take(end)
        for left, right in spans:
            if start < right and stream.pos > left:
                rx.note_gap(max(left, start), min(right, stream.pos))
        return part

    stream.take_until = feed
    for method, cost in (('read_partial', .003), ('read_window', .004)):
        reader = getattr(rx, method)

        def timed(*args, _reader=reader, _cost=cost, **kwargs):
            result = _reader(*args, **kwargs)
            stream.wall = stream.sample_now() + n(_cost)
            return result

        setattr(rx, method, timed)
    transmit = tx._tx

    def emit(audio, what):
        transmit(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)

    tx._tx = emit
    machines = []

    def opening(turn, *args, **kwargs):
        seed(turn, rx)
        machines.append(turn)

    adapter = p4host.P4Host
    with ExitStack() as stack:
        declared(stack, stream)
        stack.enter_context(patch.object(P4Turn, 'seed_opening', opening))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(FIRST % n(1.25), n(1.25), 0,
            packet_n=36000, cs_n=12000, d_max_n=4800))
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    short = next(e for e in keys if e['kind'] == Kind.SHORT)
    assert (short['value'], short['header']) == (13, 'A')
    assert FIRST < short['at'] <= FIRST + n(4 * 1.25)
    assert (short['at'] - FIRST) % n(1.25) == 0
    assert sum(e['kind'] == Kind.WORD for e in keys if e['at'] < short['at']) <= 2
    assert not [e for e in tx.p4_probe.link_events if e['event'] == 'Refused'
                and e['reason'] == 'peer protected span']
    assert machines[0].outbox.arq.tx_acked_bytes == 0
    assert not machines[0].outbox.arq._outbuf and machines[0].close_context is None
