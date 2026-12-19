# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from hfhost.recordings import extents
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4host
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Expect, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_roles_1215 as roles
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine

COPIED = FLIGHT_RECORDS / 'flights-1456'
RECORDS = {
    'k4msu': 'onair-20261216T150747325965Z-5a363f32-c244-4341-8c58-1556430bb81b',
    'ws8eoc': 'onair-20261216T145638861942Z-3b2dd9a0-5ab0-4fb7-9496-4cdf30a0414f',
}


def retained_tape(capture, metadata):
    if not all((capture / f'{Path(name).stem}.extents').exists() for name in metadata['segments']):
        return pending_tape(capture, metadata)
    parts = []
    for name in metadata['segments']:
        stem = Path(name).stem
        held = require_input(capture / f'.{stem}.pending.wav')
        journal = extents(require_input(capture / f'{stem}.extents'), held)
        assert journal.rate == FS
        raw = held.read_bytes()
        parts += [(first, np.frombuffer(raw, '<i2', count=count, offset=journal.payload + 2*offset))
                  for first, count, offset in journal.runs]
    audio = np.zeros(max(first + len(pcm) for first, pcm in parts), np.float32)
    for first, pcm in parts:
        audio[first:first + len(pcm)] = pcm / 32768.
    return audio


@cache
def recording(name):
    capture = OPERATOR_DATA / 'captures' / RECORDS[name]
    if not capture.exists():
        capture = COPIED / RECORDS[name]
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', retained_tape):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


def emission(name, at):
    row = min(recording(name)[0]['emissions'], key=lambda e: abs(e['audio_start'] - n(at)))
    assert abs(row['audio_start'] - n(at)) < n(.003)
    return row


@cache
def answer(name, at):
    probe, audio, _ = recording(name)
    row = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
               and not h['provisional'] and abs(h['onset_sample'] - n(at)) < n(.003))
    obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
    assert obs.word == row['word']
    return row, replace(obs, stream_sample=row['onset_sample'])


def climbed():
    # Rows 3/9/46: K4MSU-40 15:07Z walked v13/49/53 down to chirp,
    # then T27 at 91.610 took chirp c3 and returned the bytes to a long.
    chirp, long = emission('k4msu', 88.191), emission('k4msu', 91.941)
    source = bytes.fromhex(chirp['payload'] + long['payload'])
    turn, queue = machine(data='long', long_level=3, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    queue.on_host_data(source)
    turn._opening = turn._first_data = False
    turn._take_form(Kind.CHIRP)
    turn._heard, turn.counter = 'V27', chirp['status'] & 3
    turn._data(chirp['audio_start'])
    first = turn.keyed()
    assert (first.kind, first.status, first.payload) == (
        Kind.CHIRP, chirp['status'], bytes.fromhex(chirp['payload']))
    _, obs = answer('k4msu', 91.610)
    packet = heard(turn, obs, False)
    assert (packet.kind, packet.level, packet.status, packet.payload) == (
        Kind.LONG, 2, long['status'], bytes.fromhex(long['payload']))
    assert packet.stream_sample == long['audio_start']
    assert queue.tx_acked_bytes == len(first.payload)
    assert turn.data_kind == Kind.LONG and not turn.ladder
    return turn


def requested(name, *, inherited):
    turn, queue = machine(role='irs', data='long', long_level=3, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    turn._opening = False
    if inherited:
        prior = climbed()
        turn.data_kind, turn.ladder, turn.long_level = prior.data_kind, prior.ladder, prior.long_level
    at = 132.210 if name == 'k4msu' else 143.357
    row, obs = answer(name, at)
    requests = [e for e in recording(name)[0]['emissions']
                if row['responds_to'] - n(7.5) <= e['audio_start'] <= row['responds_to']
                and (e['kind'] == Kind.BODY and e['status'] == 0x40
                     or e['kind'] == Kind.WORD and e['word'] == 'Y27')]
    assert len(requests) == 3
    if name == 'k4msu':
        first = emission(name, 132.534)
        packet = decode(recording(name)[2], first['output_enqueue_sample'], Kind.NORMAL, previous=0)
        assert packet.frame.status.byte == 1
        source = bytes.fromhex(first['payload'])
        assert packet.frame.data == source
    else:
        first = emission(name, 148.033)
        packet = decode(recording(name)[2], first['output_enqueue_sample'], Kind.BODY, previous=3)
        source = b'FQ\r'
        assert packet.frame.data == source.ljust(31, b'\x1e')
    queue.on_host_data(source)
    for request in requests:
        if request['kind'] == Kind.BODY:
            packet = decode(recording(name)[2], request['output_enqueue_sample'], Kind.BODY)
            assert packet.frame.status.byte == 0x40 and packet.frame.data == b'\x1e' * 31
            turn._body(request['audio_start'], 0x40, State.IRS_BREAKIN)
        else:
            turn._next = Proposal(Kind.WORD, request['audio_start'], word='Y27', state=State.IRS_BREAKIN)
        turn.keyed()
    return turn, queue, source, row, obs


@pytest.mark.parametrize('partial', [False, True])
def test_row26_grant_starts_v13_a_before_any_data(partial):
    # Row 26 / rule 6, k0003 1461.861: a granted empty request owes v13/A
    # at V27 +0.325, even after K4MSU-40 15:07Z's earlier chirp-to-long turn.
    turn, queue, source, row, whole = requested('k4msu', inherited=True)
    obs = replace(whole, provisional=True) if partial else whole
    receipt = next(h['received_at_sample'] for h in recording('k4msu')[0]['heard']
                   if h['kind'] == Kind.WORD and h['provisional'] == partial
                   and h.get('responds_to') == row['responds_to']
                   and abs(h['onset_sample'] - row['onset_sample']) < n(.003))
    # Rule 1: a whole word available before admission owns the same slot;
    # the flight's whole confirmation was published behind the first key.
    now = receipt if partial else whole.stream_sample + n(.244)
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=row['responds_to']), now=now)
    p = turn._next
    assert (p.kind, p.value, p.header, p.state) == (Kind.SHORT, 13, 'A', State.ISS_LADDER)
    assert p.stream_sample == row['responds_to'] + n(1.25)
    assert p.stream_sample / FS == pytest.approx(whole.stream_sample / FS + .325, abs=.003)
    assert turn.can_key(p)
    assert queue.tx_acked_bytes == 0 and not turn.outbox.inflight
    assert bytes(queue._outbuf) == source
    first = turn.keyed()
    if partial:
        turn.observe(RegisteredObservation(whole, Registered.CONFIRMED, replaced=obs,
            answered=first.stream_sample, responds_to=row['responds_to']),
            now=first.stream_sample + n(.84))
        assert queue.tx_acked_bytes == 0 and turn.last is first


def test_rows3_46_granted_k4msu_keeps_unread_bytes_and_walks_down():
    # Rows 3/46: K4MSU's V27s after 132.210 read nothing. The later tape
    # answers the flown normal; this suffix pins our owed A/B descent only.
    turn, queue, source, row, obs = requested('k4msu', inherited=True)
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=row['responds_to']),
                 now=obs.stream_sample + n(.250))
    p = turn.keyed()
    assert (p.kind, p.value, p.header) == (Kind.SHORT, 13, 'A')
    keys = [p]
    for at in (133.458, 134.708, 135.958):
        _, obs = answer('k4msu', at)
        keys.append(heard(turn, obs, False))
    assert [(p.kind, p.value, p.header) for p in keys] == [
        (Kind.SHORT, 13, 'A'), (Kind.SHORT, 13, 'B'),
        (Kind.SHORT, 49, 'A'), (Kind.SHORT, 49, 'B')]
    assert [p.stream_sample for p in keys] == [keys[0].stream_sample + k*n(1.25) for k in range(4)]
    assert queue.tx_acked_bytes == 0 and not turn.outbox.inflight
    assert bytes(queue._outbuf) == source and turn.close_context is None


def test_ws8eoc_1456_grant_keeps_v13_then_v60():
    # Row 26, WS8EOC-80 14:56Z: its late-read grant still starts v13/A,
    # then X27 takes v13 into v60. The flight already missed the first slot.
    turn, queue, source, row, whole = requested('ws8eoc', inherited=False)
    partial = replace(whole, provisional=True)
    receipt = next(h['received_at_sample'] for h in recording('ws8eoc')[0]['heard']
                   if h.get('word') == 'V27' and h['provisional']
                   and h['responds_to'] == row['responds_to'])
    turn.observe(RegisteredObservation(partial, Registered.NEW, responds_to=row['responds_to']),
                 now=receipt)
    p = turn.keyed()
    assert (p.kind, p.value, p.header, p.stream_sample) == (
        Kind.SHORT, 13, 'A', emission('ws8eoc', 144.932)['audio_start'])
    _, obs = answer('ws8eoc', 145.857)
    turn.observe(RegisteredObservation(replace(obs, provisional=True), Registered.NEW,
                 responds_to=p.stream_sample), now=7012489)
    p = turn.keyed()
    assert (p.kind, p.value, p.header, p.stream_sample) == (
        Kind.SHORT, 60, 'A', emission('ws8eoc', 146.182)['audio_start'])
    assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == source


def test_row28_counter_still_draws_the_data_body_at_0925():
    # Row 28, WS8EOC-40 12-15 15:29Z 19.110: its counter owes the login
    # body at +0.925, including after a prior chirp-to-long turn.
    turn, queue = machine(role='irs', data='long', long_level=3, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    prior = climbed()
    turn.data_kind, turn.ladder = prior.data_kind, prior.ladder
    turn._opening = False
    queue.on_host_data(roles.LOGIN0)
    request = roles.emission('1529', 18.185833)
    turn._body(request['audio_start'], 0x40, State.IRS_BREAKIN)
    sent = turn.keyed()
    _, records = roles.read('1529', 19.110250, Expect.PACKET)
    obs = next(r.observation for r in records if r.observation.frame is not None)
    turn.observe(RegisteredObservation(obs, Registered.ENRICHED, responds_to=sent.stream_sample),
                 now=obs.stream_sample + n(.83))
    due = obs.stream_sample + n(.925)
    p = turn.decide(due-turn.lead)
    assert (p.kind, p.status, p.payload) == (Kind.BODY, 0, roles.LOGIN0)
    assert p.stream_sample == due
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == roles.LOGIN0


def test_driver_k4msu_1507_keys_v13_in_the_grants_first_slot():
    # Row 26: K4MSU-40 15:07Z's 132.210 grant owns v13/A at 132.534;
    # the submitted c1 subject at that slot is an unread form under V27.
    probe, raw, _ = recording('k4msu')
    first = emission('k4msu', 131.284)
    prior = climbed()
    source = bytes.fromhex(emission('k4msu', 132.534)['payload'])
    audio = raw[:n(133.4)].copy()
    spans = [(e['audio_start'], e['audio_end']) for e in probe['emissions']]
    for left, right in spans:
        audio[left:right] = 0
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
    for key, value in arms.preset().items():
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
    turns = []

    def seed(turn, *args, **kwargs):
        turn.outbox.arq.on_host_data(source)
        turn._opening = False
        turn.data_kind, turn.ladder = prior.data_kind, prior.ladder
        turn.long_level = prior.long_level
        turn._body(first['audio_start'], 0x40, State.IRS_BREAKIN)
        turn.keyed()
        rx.emissions.clear()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, first['audio_start'],
            (first['audio_end'] - first['audio_start']) / FS, packet_reply=True))
        turns.append(turn)

    adapter = p4host.P4Host
    with ExitStack() as stack:
        arms.declared(stack, stream)
        stack.enter_context(patch.object(P4Turn, 'seed_opening', seed))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(first['audio_start'] % n(1.25),
            n(1.25), 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    p = next(e for e in keys if e['at'] > first['audio_start'])
    assert (p['kind'], p['value'], p['header'], p['state'], p['at']) == (
        Kind.SHORT, 13, 'A', State.ISS_LADDER, first['audio_start'] + n(1.25))
    assert not [e for e in keys if e['at'] > first['audio_start']
                and e['kind'] in (Kind.NORMAL, Kind.BODY, Kind.LONG)]
    assert turns[0].outbox.arq.tx_acked_bytes == 0
    assert not turns[0].outbox.inflight
