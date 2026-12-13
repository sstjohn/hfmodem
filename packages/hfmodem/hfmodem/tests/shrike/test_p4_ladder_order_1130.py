# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The normal-short ladder spends a slow host's allowance where success is likeliest.

Recorded arms replay under the declared sample clock with every normal-short
turbo iteration charged at a multiple of its idle cost on the Mac. A 2-core
i5-6267U decodes about three times slower.
"""
from hfmodem.tests.evidence import optional_path
from contextlib import ExitStack
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair, p4decode, p4host, p4short, session
from hfmodem.shrike.p4hold import BreakinHold
from hfmodem.tests.evidence import CAPTURES, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arm_replay
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4_normal_budget_0929 import fields
from hfmodem.tests.shrike.test_p4turn import LINK_1125

# Idle medians per iteration by systematic length (SL5, SL7, SL8, SL9/10 short).
ITERATION_S = {352: .003, 704: .003, 1056: .004, 1408: .006}


def charged_replay(capture, factor):
    recorded = json.loads(require_input(capture/'p4-probe.json').read_text())
    if (capture/'stream.flac').exists():
        audio = session.load_wav(str(capture/'stream.flac'), FS).astype(np.float32)
    else:
        audio = arm_replay.tape(capture)
    intervals = arm_replay.own_transmissions(capture, recorded)
    for start, end in intervals:
        audio[start:end] = 0
    opening = recorded['emissions'][0]
    stream = Stream(audio)
    stream.pos = stream.wall = opening['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1796, 128, 144
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [opening.copy()]
    tx.p4_probe.values = recorded.get('values') or (7, 38)
    for key, value in {**arm_replay.preset(), **LINK_1125}.items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio) - stream.pos) / FS
    schedule, seen = [], set()
    for emission in recorded['emissions']:
        payload = emission.get('payload')
        if payload and payload not in seen:
            seen.add(payload)
            schedule.append([emission['audio_start'] - round(1.3*FS), bytes.fromhex(payload)])
    take = stream.take_until
    rx = tx.sessrx.p4

    def feed(end):
        for row in schedule:
            if row[1] is not None and end >= row[0]:
                tx.p4_link_host.arq.on_host_data(row[1])
                row[1] = None
        start = stream.pos
        part = take(end)
        for left, right in intervals:
            if start < right and stream.pos > left:
                rx.note_gap(max(left, start), min(right, stream.pos))
        return part
    stream.take_until = feed
    for method, cost in (('read_partial', .003), ('read_window', .004)):
        read = getattr(rx, method)

        def timed(*args, _read=read, _cost=cost, **kwargs):
            result = _read(*args, **kwargs)
            stream.wall = stream.sample_now() + round(factor*_cost*FS)
            return result
        setattr(rx, method, timed)
    late = []
    key = tx._tx

    def emit(wave, what):
        if stream.sample_now() > tx.raster.boundary(tx.slot) - stream.key_notice:
            late.append(tx.raster.boundary(tx.slot))
        key(wave, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)
    tx._tx = emit
    iterate = p4decode.turbo_iterations

    def turbo(systematic, *args, **kwargs):
        cost = round(factor*ITERATION_S.get(len(systematic), 0.)*FS)
        for result in iterate(systematic, *args, **kwargs):
            stream.wall = stream.sample_now() + cost
            yield result
    adapter = p4host.P4Host
    with ExitStack() as stack:
        arm_replay.declared(stack, stream)
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        stack.enter_context(patch.object(p4decode, 'turbo_iterations', turbo))
        onair._run_p4_link(tx, stream, onair._MasterGrid(opening['audio_start'] % 60000,
            60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    assert not late
    return tx


def needless_repeats(tx):
    """Repeat requests keyed over a packet this same run later read CRC-valid."""
    events = tx.p4_probe.link_events
    decisions = [e for e in events if e['event'] == 'Decision']
    found = []
    for keyed in (e for e in events if e['event'] == 'Keyed' and e.get('purpose') == 'repeat-request'):
        decision = min(decisions, key=lambda e: abs(e['scheduled_at']-keyed['at']))
        if any('status' in h and h.get('data') is not None and not h.get('provisional')
               and abs(h['onset_sample']-decision['at']) < .05*FS for h in tx.p4_probe.heard):
            found.append(keyed['at'])
    return found


def frames(tx):
    return sorted({(h['status'], h['data']) for h in tx.p4_probe.heard
                   if 'status' in h and h.get('data')})


def keyed(tx):
    return [(e['at'], e.get('word'), e.get('purpose')) for e in tx.p4_probe.link_events
            if e['event'] == 'Keyed']


def test_0210_slow_host_answers_each_decodable_normal_in_its_own_cycle():
    """At 3x, 14.744 and 22.244 lost their allowance to SL8/SL7 iterations
    after the whole SL5 decode did not fit; each drew a repeat request that
    the refine then read. SL5 iterations that fit read both in time."""
    capture = CAPTURES/'onair-0930-0210'
    fast, slow = (charged_replay(capture, factor) for factor in (1, 3))
    assert needless_repeats(slow) == []
    # Each read draws the word not keyed in the slot before (B2 28:36.567-28:39.067).
    def answers(tx):
        keys = keyed(tx)
        return [(k[1] != before[1], k[2]) for before, k in zip(keys, keys[1:])
                if any(abs(k[0]-t*FS) < .005*FS for t in (15.664, 23.164))]
    assert answers(slow) == answers(fast) == [(True, None)] * 2
    assert frames(slow) == frames(fast)
    partial = [e for e in slow.sessrx.p4.hold.events
               if e.get('stage') == 'partial' and e['reason'] == 'accepted']
    assert {707701, 1067708} <= {e['at'] for e in partial}


# Needless repeat requests per arm: (1x before and after, 3x before, 3x after).
ARMS = {
    CAPTURES/'onair-0929-1235': (0, 13, 0),
    optional_path(OPERATOR_DATA/'data/evidence/35a3ee0ef83dc286cc2a747f088bcbe0e4dfb11838f75aaf10303ece62296ed9'): (1, 6, 1),
    optional_path(OPERATOR_DATA/'data/evidence/9528dbba083b50751bf558a88841d4d92776dd1f03fcb5e845220a2c88b9da96'): (1, 5, 2),
    optional_path(OPERATOR_DATA/'data/evidence/f9c7b92c2c61318b8dfb4bcb9b898986b6e1cdd76d748a5f902e7153af6a2b87'): (3, 9, 4),
}


@pytest.mark.parametrize('capture', ARMS, ids=lambda c: c.name[:24])
def test_slow_host_repeats_fewer_decodable_packets(capture):
    _, before, after = ARMS[capture]
    assert len(needless_repeats(charged_replay(capture, 3))) <= after < before


@pytest.mark.parametrize('capture', ARMS, ids=lambda c: c.name[:24])
def test_fast_host_ladder_is_unchanged(capture):
    tx = charged_replay(capture, 1)
    assert not any(e.get('stage') == 'partial' for e in tx.sessrx.p4.hold.events)
    assert len(needless_repeats(tx)) <= ARMS[capture][0]


def converging_hold(monkeypatch, frame, *, per_iteration, converges_at):
    hold = BreakinHold(FS)
    clock, calls = [0.], []
    hold.now = lambda: clock[0]

    def decode(scores, *, iterations=8):
        calls.append(iterations)
        clock[0] += iterations*per_iteration
        return (frame, 1) if iterations >= converges_at else (None, None)
    monkeypatch.setattr(p4short, 'decode_scores', decode)
    return hold, clock, calls


def test_iterations_that_fit_run_when_the_whole_decode_does_not(monkeypatch):
    frame, scores = fields()
    hold, clock, calls = converging_hold(monkeypatch, frame, per_iteration=.009, converges_at=3)
    hold.decode_times = [.072]
    assert hold.normal(FS, 0, 0., .7, scores, None, deadline=.0536) is None
    assert calls == [1]
    assert hold.partial(.0536) == frame
    assert calls == [1, 4] and clock[0] <= .0536
    event = next(e for e in hold.events if e.get('stage') == 'partial')
    assert (event['iterations'], event['reason']) == (4, 'accepted')


def test_partial_yields_to_a_whole_decode_and_to_a_spent_allowance(monkeypatch):
    frame, scores = fields()
    hold, clock, calls = converging_hold(monkeypatch, frame, per_iteration=.003, converges_at=9)
    assert hold.normal(FS, 0, 0., .7, scores, None, deadline=.100) is None
    assert calls == [1, 8]
    assert hold.partial(.100) is None and calls == [1, 8]
    hold.reset('our key')
    hold.decode_times = [.072]
    deadline = clock[0]+.020
    assert hold.normal(FS+60000, 0, 0., .7, scores, None, deadline=deadline) is None
    assert hold.partial(deadline) is None
    assert calls == [1, 8, 1]
