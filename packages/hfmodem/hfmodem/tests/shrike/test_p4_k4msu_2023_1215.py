# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4host
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, preset, tape
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4turn import machine

RECORD = 'onair-20261215T202339876805Z-feffb283-173b-4249-9920-0d691eb5ffa7'
LOGIN = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 07345136\r'
         b'; K4MSU DE W9SSJ (EN63BC)\rFC EM YUQTL6N11KW6 178 160 0\rF> 74\r')


def n(seconds):
    return round(seconds * FS)


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    return probe, tape(capture), tape(capture, 'submitted-tx.json')


def requests():
    return [e for e in recording()[0]['emissions']
            if e.get('kind') == Kind.BODY and n(66) < e['audio_start'] < n(69)]


def seed(m, rx):
    recorded, audio, submitted = recording()
    m._opening = False
    m.state = State.IRS_ANSWER
    host = compress.Supervisor().feed(LOGIN)
    assert compress.transparent(host) == LOGIN
    m.outbox.arq.on_host_data(host)
    peer = next(h for h in recorded['heard'] if h.get('crc_ok')
                and n(66) < h['onset_sample'] < n(66.1))
    at = peer['onset_sample']
    reader = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=peer['cfo_hz'])
    reader.enable_hold()
    reader.acked_counter = (peer['status']-1) & 3
    reader.peer_onset = at
    previous = next(e for e in reversed(recorded['emissions'])
                    if e.get('kind') == Kind.WORD and e['audio_end'] < at)
    reader.note_emission(Emission(Kind.WORD, Role.IRS, previous['audio_start'],
        (previous['audio_end']-previous['audio_start'])/FS, word=previous['word']))
    reader.clock = Clock(Expect.PACKET, at, .330, 1.25, peer['cfo_hz'])
    rows = reader.read_window(audio[at-n(.1):at+n(.90)], at-n(.1),
                              whole=True, reacquire=False)
    packet = next((r for r in rows if r.observation.frame is not None), None)
    assert packet is not None, (rows, reader.live_events)
    assert packet.observation.frame.status.byte == peer['status']
    assert packet.observation.frame.data == bytes.fromhex(peer['data'])
    m.observe(packet, now=peer['received_at_sample'])
    rx.observations.append(packet.observation)
    rx.peer_onset, rx.cfo_hz = packet.observation.stream_sample, packet.observation.cfo_hz
    rx.acked_counter = peer['status'] & 3
    rx.emissions.clear()
    for e in requests():
        at = e['audio_start']
        submitted_at = e.get('output_enqueue_sample', at-2532)
        origin = submitted_at - n(.1)
        check = P4Receiver(FS, admitted=True, breakin=True)
        check.clock = Clock(Expect.PACKET, submitted_at, .330, 1.25, 0.)
        sent = check.read_window(submitted[origin:submitted_at+n(.9)], origin,
                                 whole=True, reacquire=False)
        body = next(r.observation for r in sent if r.observation.frame is not None)
        assert body.frame.status.byte == 0x40 and body.frame.data == b'\x1e'*31
        m._body(at, 0x40, State.IRS_BREAKIN)
        m.keyed()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, at,
            (e['audio_end']-at)/FS, packet_reply=True))
    return packet


def replay(end=74., *, skipped=False):
    recorded, raw, submitted = recording()
    first = requests()[-1]
    audio = raw[:n(end)].copy()
    spans = [(e['audio_start'], e['audio_end']) for e in recorded['emissions']]
    nonzero = np.flatnonzero(submitted)
    for run in np.split(nonzero, np.flatnonzero(np.diff(nonzero) > FS//100)+1):
        if (not run.size or run[0] < requests()[0]['audio_start']-2532
                or run[0] >= n(end)):
            continue
        nearest = min(spans, key=lambda span: abs(span[0]-run[0]))
        lag = nearest[0]-int(run[0])
        assert lag == 2532, (run[0], nearest, lag)
        spans.append((int(run[0])+lag, int(run[-1])+1+lag))
    for start, stop in spans:
        audio[start:stop] = 0
    stream = Stream(audio)
    stream.pos = stream.wall = first['audio_end']
    if skipped:
        stream.pos = stream.wall = n(71.3)
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1476, 128, 336
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now()+stream.key_notice-at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [e.copy() for e in requests()]
    tx.p4_probe.values = (7, 38)
    for key, value in preset().items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio)-stream.pos)/FS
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
            stream.wall = stream.sample_now()+n(_cost)
            return result

        setattr(rx, method, timed)
    transmit = tx._tx

    def emit(audio, what):
        transmit(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)

    tx._tx = emit
    machines = []

    def opening(m, *args, **kwargs):
        seed(m, rx)
        if skipped:
            rx.clock.next_due += n(2*1.25)
        machines.append(m)

    adapter = p4host.P4Host
    with ExitStack() as stack:
        declared(stack, stream)
        stack.enter_context(patch.object(P4Turn, 'seed_opening', opening))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(first['audio_start'] % 60000,
            60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    return tx.p4_probe, machines[0]


@pytest.mark.parametrize('bad', [None, 'phase', 'weak', 'carrier'])
def test_k4msu_standing_body_request_takes_its_v27_run_across_unkeyed_slots(bad):
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425, prekey_lead=.079)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    seed(m, rx)
    recorded, audio, _ = recording()
    for seconds in (71.612, 72.862):
        row = next(h for h in recorded['heard'] if h.get('word') == 'V27'
                   and not h['provisional'] and abs(h['onset_sample']-n(seconds)) < n(.005))
        at = row['onset_sample']
        rx.clock = Clock(Expect.WORD, at, .925, 1.25, row['cfo_hz'])
        rows = rx.read_window(audio[at-n(.1):at+n(.5)], at-n(.1),
                              whole=True, reacquire=False)
        reg = next(r for r in rows if r.observation.word == 'V27' and not r.observation.provisional)
        assert reg.responds_to is None
        if bad == 'phase':
            reg = replace(reg, observation=replace(reg.observation, stream_sample=at+n(.15)))
        elif bad == 'weak':
            reg = replace(reg, observation=replace(reg.observation, weak=True))
        elif bad == 'carrier':
            reg = replace(reg, observation=replace(reg.observation, cfo_hz=113.))
        m.observe(reg, now=row['received_at_sample'])
    if bad is not None:
        assert m.state == State.IRS_BREAKIN
        assert m._next is None or m._next.kind in (Kind.WORD, Kind.BODY)
    else:
        p = m._next
        assert p is not None
        assert (p.kind, p.value, p.header) == (Kind.SHORT, 13, 'A')
        assert (p.stream_sample-requests()[-1]['audio_start']) % n(1.25) == 0
        assert p.stream_sample == requests()[-1]['audio_start']+n(5*1.25)
        assert m.peer_watch is None and m.peer_phase is None
        assert m._held_answer is None and m._deferred is None
        assert bytes(queue._outbuf) == LOGIN and not m.outbox.inflight
    assert queue.tx_acked_bytes == 0


def test_k4msu_unheard_onset_cannot_borrow_the_greetings_located_span():
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    packet = seed(m, rx)
    rx.sync_peer_watch(m.peer_watch)
    watch = rx.peer_watch
    at = packet.observation.stream_sample
    rx._locate_peer_packet(watch, at, n(1.25))
    for e in requests():
        rx.note_gap(e['audio_start'], e['audio_end'])
    audio = recording()[1]
    rx.hear_peer_extent(watch, audio[n(65):n(68.2)], n(65), at+n(1.25))
    assert watch.located_raster == (at, n(1.25))
    assert watch.heard_on is None and not watch.burst
    assert watch.acquired_raster == (at, n(1.25))
    proposal = replace(m.last, stream_sample=at+n(.1))
    assert not m.peer_packet_fits(proposal, n(.798))
    assert queue.tx_acked_bytes == 0


def test_k4msu_driver_grants_the_standing_request_and_keeps_queued_bytes():
    probe, m = replay(83., skipped=True)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    short = next(e for e in keys if e['kind'] == Kind.SHORT)
    assert (short['value'], short['header']) == (13, 'A')
    assert (short['at']-requests()[-1]['audio_start']) % n(1.25) == 0
    assert short['at'] == requests()[-1]['audio_start']+n(4*1.25)
    assert not [e for e in probe.link_events if e['event'] == 'Refused'
                and e['reason'] == 'peer protected span']
    data = next(e for e in keys if e.get('payload'))
    assert data['kind'] == Kind.CHIRP and bytes.fromhex(data['payload']) == LOGIN[:22]
    assert data['at'] == short['at']+n(6*1.25)+242
    assert data['status'] & 3 == 1
    assert m.outbox.arq.tx_acked_bytes == 0
    assert bytes(m.outbox.arq._outbuf) == LOGIN
