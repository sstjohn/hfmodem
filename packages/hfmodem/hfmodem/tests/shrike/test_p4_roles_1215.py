# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import compress, onair, p4host, p4oracle
from hfmodem.shrike.p4observation import Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, PeerPacketWatch, Role
from hfmodem.shrike.p4turn import Kind, P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, preset, tape
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4turn import machine

RECORDS = {
    '1529': 'onair-20261215T152958042248Z-ac782725-2e54-4b6c-9ce3-efc8e7642693',
    '1532': 'onair-20261215T153209283667Z-5e2a9cc8-c307-4973-b950-d30a9edd133c',
    '1541': 'onair-20261215T154112077146Z-cca933c5-4972-4bce-b0e1-37b78283fa3f',
    '1543': 'onair-20261215T154305418715Z-1123f668-13bd-4172-ba8e-ef4810119975',
}
LOGIN0 = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'


def n(seconds):
    return round(seconds * FS)


@cache
def recording(name):
    capture = OPERATOR_DATA / 'captures' / RECORDS[name]
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    return probe, tape(capture), tape(capture, 'submitted-tx.json')


def emission(name, at):
    result = min(recording(name)[0]['emissions'], key=lambda e: abs(e['audio_start'] - n(at)))
    assert abs(result['audio_start'] - n(at)) < n(.003)
    return result


def source(name):
    if name == '1543':
        return LOGIN0 + b'PR:'
    fields = [bytes.fromhex(e['payload']) for e in recording(name)[0]['emissions'] if e.get('payload')]
    return b''.join(p for i, p in enumerate(fields) if not i or p != fields[i-1])


def read(name, at, expect=Expect.WORD, *, acked=None):
    audio = recording(name)[1]
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True)
    rx.enable_hold()
    rx.acked_counter = acked
    previous = next((e for e in reversed(recording(name)[0]['emissions'])
                     if e['kind'] == Kind.WORD and e['audio_end'] < n(at)), None)
    if previous is not None:
        rx.note_emission(Emission(Kind.WORD, Role.IRS, previous['audio_start'],
                                 (previous['audio_end'] - previous['audio_start'])/FS))
    rx.clock = Clock(expect, n(at), .330 if expect == Expect.PACKET else .925, 1.25, 0.)
    origin = n(at - .1)
    records = rx.read_window(audio[origin:n(at + .92)], origin, whole=True, reacquire=False)
    return rx, records


def seeded(name, at, heard=None, *, data=None):
    first = emission(name, at)
    m, queue = machine(data='long', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425, prekey_lead=.079)
    data = source(name) if data is None else data
    prefix = bytes.fromhex(first['payload'])
    offset = data.index(prefix)
    queue.on_host_data(data[offset:])
    m._opening = False
    m._heard = heard
    m._data(first['audio_start'], State.ISS_DATA_ACK, Kind.BODY)
    packet = m.keyed()
    assert packet.payload == prefix
    return m, queue, packet


def suffix(name, at, end, *, heard=None, normal=False):
    recorded, raw, sent = recording(name)
    first = emission(name, at)
    audio = raw[:n(end)].copy()
    spans = [(e['audio_start'], e['audio_end']) for e in recorded['emissions']]
    nz = np.flatnonzero(sent)
    for run in np.split(nz, np.flatnonzero(np.diff(nz) > FS//100) + 1):
        if run.size:
            start, stop = int(run[0]), int(run[-1]) + 1
            if start < first['audio_start'] - 2532 or start >= n(end):
                continue
            nearest = min(spans, key=lambda span: abs(span[0] - start))
            lag = nearest[0] - start
            assert lag in (1092, 2532)
            spans.append((start + lag, stop + lag))
    for start, stop in spans:
        audio[start:stop] = 0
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

    def seed(m, *args, **kwargs):
        data = source(name)
        prefix = bytes.fromhex(first['payload'])
        wire = data[data.index(prefix):]
        host = compress.Supervisor().feed(wire)
        assert compress.transparent(host) == wire
        m.outbox.arq.on_host_data(host)
        m._opening = False
        m._heard = heard
        m._gateway_raster = first['audio_start'] - n(.925)
        if normal:
            m.counter = first['status'] & 3
            m._first_data = False
            m.data_kind, m.ladder = Kind.BODY, ()
        m._data(first['audio_start'], State.ISS_DATA if normal else State.ISS_DATA_ACK,
                Kind.NORMAL if normal else Kind.BODY)
        packet = m.keyed()
        assert (packet.kind, packet.status, packet.payload) == (
            first['kind'], first['status'], prefix)
        rx.emissions.clear()
        rx.note_emission(Emission(packet.kind, Role.ISS, packet.stream_sample,
                                 (first['audio_end'] - first['audio_start']) / FS))
        machines.append(m)

    adapter = p4host.P4Host
    with ExitStack() as stack:
        declared(stack, stream)
        stack.enter_context(patch.object(P4Turn, 'seed_opening', seed))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(first['audio_start'] % 60000,
            60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    return tx.p4_probe, machines[0]


@pytest.mark.parametrize('decoded,late', [(False, False), (True, False), (False, True)])
def test_ws8eoc_1543_peer_request_grants_and_keeps_the_peer_raster(decoded, late):
    m, queue, packet = seeded('1543', 42.535, 'V27', data=LOGIN0)
    _, answers = read('1543', 43.459896)
    taking = next(r for r in answers if r.observation.word == 'X27'
                  and not r.observation.provisional)
    m.observe(replace(taking, responds_to=packet.stream_sample), now=n(43.71))
    assert queue.tx_acked_bytes == 31 and not m._bytes_waiting()
    m._next = replace(packet, stream_sample=emission('1543', 57.535)['audio_start'], repeat=True)
    packet = m.keyed()
    rx, records = read('1543', 58.460250, Expect.PACKET)
    head = next(r for r in records if r.observation.word == 'Y27' and not r.observation.provisional)
    incoming = next(r for r in records if r.observation.kind == Kind.BODY and r.observation.frame)
    assert incoming.observation.frame.status.byte == 0x40
    m.observe(replace(head, responds_to=packet.stream_sample), now=n(58.75))
    if decoded:
        m.observe(replace(incoming, responds_to=packet.stream_sample), now=n(59.30))
    due = head.observation.stream_sample + n(.925)
    proposal = m.decide(due + n(.01) if late else due - m.lead)
    assert proposal.stream_sample == due + (n(1.25) if late else 0)
    assert (proposal.kind, proposal.word, proposal.purpose) == (Kind.WORD, 'V27', 'peer-grant')
    grant = m.keyed()
    rx.note_emission(Emission(Kind.WORD, Role.IRS, grant.stream_sample, .244), peer_request=grant.current_slot)
    assert rx.clock.expects == Expect.PACKET
    assert rx.clock.next_due == grant.stream_sample + n(.325)
    for k in range(1, 17):
        answer = grant.stream_sample + k*n(1.25)
        m.silence(answer - m.lead, answer_due=answer)
        p = m.decide(answer - m.lead)
        assert p is None or p.kind == Kind.WORD
        if p is not None:
            m.keyed()
    assert queue.tx_acked_bytes == 31
    assert not m._bytes_waiting()
    assert all(p.kind == Kind.WORD for p in m._emissions.values() if p.stream_sample > packet.stream_sample)


def test_ws8eoc_1543_new_bytes_counter_waits_for_the_requesters_answer():
    m, queue, packet = seeded('1543', 42.535, 'V27')
    _, answers = read('1543', 43.459896)
    taking = next(r for r in answers if r.observation.word == 'X27'
                  and not r.observation.provisional)
    m.observe(replace(taking, responds_to=packet.stream_sample), now=n(43.71))
    assert queue.tx_acked_bytes == 31 and m.outbox.inflight == b'PR:'
    m._next = replace(packet, stream_sample=emission('1543', 57.535)['audio_start'], repeat=True)
    packet = m.keyed()
    _, records = read('1543', 58.460250, Expect.PACKET)
    head = next(r for r in records if r.observation.word == 'Y27' and not r.observation.provisional)
    m.observe(replace(head, responds_to=packet.stream_sample), now=n(58.75))
    counter = m.decide(head.observation.stream_sample+n(.925)-m.lead)
    # Class B / rule 3, rows 25/44: this renewed Y27 answers a
    # non-offering BODY; queued PR bytes cannot invent row 22's offer.
    # The peer receives V27 while those new bytes remain uncredited.
    assert (counter.kind, counter.word, counter.purpose) == (Kind.WORD, 'V27', 'peer-grant')
    assert bytes(queue._outbuf) == b'PR:' and not m.outbox.inflight
    counter = m.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, counter.stream_sample, .244, word='V27'),
                     peer_request=counter.current_slot)
    assert rx.clock.next_due == counter.stream_sample+n(.325)
    assert queue.tx_acked_bytes == 31
    for k in range(1, 17):
        due = counter.stream_sample+k*n(1.25)
        m.silence(due-m.lead, answer_due=due)
        p = m.decide(due-m.lead)
        assert (p.kind, p.word, p.stream_sample) == (Kind.WORD, 'V27', due)
        assert m.state == State.IRS_ANSWER and m.close_context is None
        m.keyed()
        assert queue.tx_acked_bytes == 31
        assert bytes(queue._outbuf) == b'PR:' and not m.outbox.inflight



def ve3kpg_1532_counter():
    m, queue = machine(data='long', breakin='stock', answer_offset=.925)
    m._opening = False
    queue.on_host_data(LOGIN0)
    _, request = read('1532', 70.965896, Expect.PACKET)
    head = next(r.observation for r in request if r.observation.word == 'Y27')
    m._begin_data_turn(head.stream_sample+n(.925))
    m._train_initial_data = False
    m._next = replace(m._next, current_slot=head.stream_sample)
    counter = m.keyed()
    assert counter.stream_sample/FS == pytest.approx(71.890896, abs=.002)
    assert counter.payload == LOGIN0
    return m, queue, counter


@pytest.mark.parametrize('read_kind', ['packet', 'onset', 'head'])
def test_ve3kpg_1532_only_complete_in_slot_packet_credits_login(read_kind):
    m, queue, counter = ve3kpg_1532_counter()
    at = 72.814271
    _, rows = read('1532', at, Expect.PACKET)
    incoming = next(r for r in rows if r.observation.kind == Kind.BODY and r.observation.frame)
    if read_kind == 'onset':
        incoming = replace(incoming, observation=replace(incoming.observation, frame=None))
    elif read_kind == 'head':
        incoming = next(r for r in rows if r.observation.word == 'Y27'
                        and not r.observation.provisional)
    m.observe(replace(incoming, responds_to=counter.stream_sample), now=n(at+.83))
    assert m.state == State.IRS_ANSWER
    confirmed = read_kind == 'packet'
    if confirmed:
        assert incoming.observation.frame.status.byte == 0
    credit = len(LOGIN0) if confirmed else 0
    held = LOGIN0 if read_kind == 'head' else b''
    queued = b'' if confirmed or held else LOGIN0
    assert not m.outbox.inflight and m.outbox.held == held
    assert bytes(queue._outbuf) == queued and queue.tx_acked_bytes == credit
    for k in range(1, 8):
        due = incoming.observation.stream_sample+n(.925)+k*n(1.25)
        m.silence(due-m.lead, answer_due=due)
        p = m.decide(due-m.lead)
        assert p is None or p.kind == Kind.WORD
        if p is not None:
            m.keyed()
        assert queue.tx_acked_bytes == credit and m.outbox.held == held
        assert bytes(queue._outbuf) == queued and not m.outbox.inflight


def test_ve3kpg_1532_packet_behind_v13_does_not_credit_the_preceding_body():
    m, queue, counter = ve3kpg_1532_counter()
    due = counter.stream_sample+n(1.25)
    m.silence(due-m.lead, answer_due=due)
    short = m.decide(due-m.lead)
    assert (short.kind, short.value, short.header, short.stream_sample) == (
        Kind.SHORT, 13, 'A', n(73.140875))
    short = m.keyed()
    _, rows = read('1532', 74.064438, Expect.PACKET)
    incoming = next(r for r in rows if r.observation.kind == Kind.BODY and r.observation.frame)
    assert incoming.observation.frame.status.byte == 0
    m.observe(replace(incoming, responds_to=short.stream_sample), now=n(74.064438+.83))
    assert m.state == State.IRS_ANSWER
    assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == LOGIN0
    assert not m.outbox.inflight and not m.outbox.held
    for k in range(7):
        due = incoming.observation.stream_sample+n(.925)+k*n(1.25)
        m.silence(due-m.lead, answer_due=due)
        p = m.decide(due-m.lead)
        assert (p.kind, p.word, p.stream_sample) == (Kind.WORD, 'V27', due)
        m.keyed()
        assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == LOGIN0
        assert not m.outbox.inflight and not m.outbox.held


def test_ws8eoc_1543_unassociated_x27_leaves_login_owed_behind_v13():
    m, queue, counter = seeded('1543', 42.535, 'V27')
    _, rows = read('1543', 43.459896)
    word = next(r for r in rows if r.observation.word == 'X27' and not r.observation.provisional)
    m.observe(replace(word, responds_to=None), now=n(43.71))
    due = counter.stream_sample+n(1.25)
    m.silence(due-m.lead, answer_due=due)
    # An unbound X27 leaves the first BODY unread. Its bytes go in the
    # packet announced by v13/A (o0802 1716.160, k0003 1524.911).
    p = m.decide(due-m.lead)
    assert (p.kind, p.value, p.header, p.stream_sample) == (Kind.SHORT, 13, 'A', due)
    m.keyed()
    assert m.state == State.ISS_LADDER and queue.tx_acked_bytes == 0
    assert counter.payload == LOGIN0 and bytes(queue._outbuf) == LOGIN0 + b'PR:'
    assert not m.outbox.inflight and not m.outbox.held


@pytest.mark.parametrize('at,answer,heard,next_kind,credit', [
    (42.535, 43.459896, 'V27', Kind.NORMAL, 31),
    (30.035, 30.960104, None, Kind.SHORT, 0),
    (42.535, 43.459896, 'X27', Kind.BODY, 0),
])
def test_ws8eoc_1543_word_answers_counter_under_the_body_rules(at, answer, heard, next_kind, credit):
    m, queue, counter = seeded('1543', at, heard)
    _, rows = read('1543', answer)
    word = next(r for r in rows if r.observation.kind == Kind.WORD and not r.observation.provisional)
    m.observe(replace(word, responds_to=counter.stream_sample), now=n(answer+.245))
    p = m.decide(counter.stream_sample+n(1.25)-m.lead)
    assert p.kind == next_kind
    assert queue.tx_acked_bytes == credit
    if next_kind == Kind.SHORT:
        assert p.value == 13
    elif next_kind == Kind.BODY:
        assert p.payload == LOGIN0
    else:
        assert p.payload == b'PR:'


def test_ws8eoc_1543_counter_to_our_request_still_draws_data():
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925)
    queue.on_host_data(source('1543'))
    m._opening = False
    m._body(n(28.187396), 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    _, records = read('1543', 29.110250, Expect.PACKET)
    for reg in records:
        m.observe(replace(reg, responds_to=request.stream_sample), now=n(29.94))
    p = m.decide(n(30.035313) - m.lead)
    assert (p.kind, p.status, p.payload) == (Kind.BODY, 0, LOGIN0)
    assert p.stream_sample / FS == pytest.approx(30.035313, abs=.002)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('name,at,heard,next_kind', [
    ('1543', 30.035, None, Kind.SHORT),
    ('1543', 42.535, 'V27', Kind.NORMAL),
    # Class B, row 15 / rule 4: taped T27 to a short-class packet draws the
    # next short form up (k0003 1486.810 -> 1488.061, S2 4.362 -> 5.610);
    # VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the long.
    ('1532', 61.290, 'Y27', Kind.NORMAL),
    ('1529', 21.885, 'Y27', Kind.NORMAL),
    ('1529', 30.585, 'Y27', Kind.NORMAL),
])
def test_taking_word_replaces_planned_body_in_driver(name, at, heard, next_kind):
    probe, m = suffix(name, at, at + 2.49, heard=heard)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert keys
    p = keys[0]
    assert p['at'] == emission(name, at)['audio_start'] + n(1.25)
    assert p['kind'] == next_kind
    if next_kind == Kind.SHORT:
        assert p['value'] == 13 and m.outbox.arq.tx_acked_bytes == 0
    else:
        assert p['status'] & 3 == 1 and bytes.fromhex(p['payload']) != LOGIN0
        assert m.outbox.arq.tx_acked_bytes == 31
    assert not any(e['kind'] == Kind.BODY for e in keys)


def test_ws8eoc_1529_unchanged_v27_still_repeats_the_normal_on_b():
    probe, m = suffix('1529', 36.835, 39.0, heard='V27', normal=True)
    first = emission('1529', 36.835)
    p = next(e for e in probe.link_events if e['event'] == 'Keyed')
    assert (p['kind'], p['header'], p['status'], p['payload']) == (
        Kind.NORMAL, 'B', first['status'], first['payload'])
    assert p['at'] == first['audio_start'] + n(1.25)
    assert m.outbox.arq.tx_acked_bytes == 0


@pytest.mark.parametrize('bad', [None, 'phase', 'weak'])
def test_ws8eoc_1541_standing_request_survives_c3_repeat_and_skipped_slots(bad):
    recorded, audio, _ = recording('1541')
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425, prekey_lead=.079)
    queue.on_host_data(LOGIN0)
    m._opening = False
    rx, records = read('1541', 22.261604, Expect.PACKET, acked=2)
    original = next(r for r in records if r.observation.kind == Kind.NORMAL and r.observation.frame)
    m.observe(original, now=n(23.10))
    m._next = None
    m._body(n(23.186604), 0x40, State.IRS_BREAKIN)
    m.keyed()
    m._body(n(24.436604), 0x40, State.IRS_BREAKIN)
    m.keyed()
    rx, records = read('1541', 26.013125, Expect.PACKET, acked=2)
    peer = next(r for r in records if r.observation.kind == Kind.NORMAL and r.observation.frame)
    assert any(e.get('header') == 'B' for e in rx.live_events)
    assert peer.observation.frame.status.byte == 3
    assert m.peer_watch is not None
    m.observe(replace(peer, peer_watch_generation=m.peer_watch.generation), now=n(26.858))
    assert m.state == State.IRS_ANSWER
    assert m.adapter.result.duplicate and m.adapter.result.new_source_bytes == 0
    assert m._next is None or m._next.kind == Kind.WORD
    held = next(e for e in recorded['emissions'] if abs(e['audio_start'] - n(41.938125)) < 10)
    assert held['word'] == 'X27'
    for at in (28.188125, 41.938125, 44.438125):
        m._next = Proposal(Kind.WORD, n(at), word='X27', state=State.IRS_ANSWER)
        m.keyed()
        if at == 28.188125:
            continue
        onset = 42.862667 if at == 41.938125 else 45.361313
        origin = n(onset - .08)
        obs = p4oracle.word_at(audio[origin:n(onset+.85)], FS, origin,
            onset-origin/FS, cfo_hz=0., slack_s=.035, whole=True,
            expected_words=('V27',), reacquire=True)
        assert obs is not None and obs.word == 'V27' and not obs.weak
        if bad == 'phase':
            obs = replace(obs, stream_sample=obs.stream_sample+n(.15))
        elif bad == 'weak':
            obs = replace(obs, weak=True)
        reg = RegisteredObservation(obs, Registered.NEW, responds_to=n(at))
        receipt = next(h['received_at_sample'] for h in recorded['heard']
                       if h.get('word') == 'V27' and not h.get('provisional')
                       and abs(h['onset_sample'] - n(onset)) < n(.01))
        m.observe(reg, now=receipt)
    if bad is None:
        p = m._next
        assert p.kind == Kind.SHORT and p.value == 13
        assert p.stream_sample >= receipt + m.lead
        assert m._held_answer is None and m._deferred is None
        m.keyed()
        m.observe(RegisteredObservation(replace(obs, stream_sample=p.stream_sample+n(.925), word='X27'),
            Registered.NEW, responds_to=p.stream_sample), now=p.stream_sample+n(1.17))
        announce = m.keyed()
        assert announce.kind == Kind.SHORT and announce.value == 60
        m.observe(RegisteredObservation(replace(obs, stream_sample=announce.stream_sample+n(.925), word='U27'),
            Registered.NEW, responds_to=announce.stream_sample), now=announce.stream_sample+n(1.17))
        data = m._next
        assert data.kind == Kind.LONG and data.payload.startswith(b';FW: W9SSJ\r')
        assert queue.tx_acked_bytes == 0
    else:
        assert m._next is None or m._next.kind == Kind.WORD


@pytest.mark.parametrize('measured', [False, True])
def test_ws8eoc_1541_unheard_long_cannot_become_a_protected_span(measured):
    _, audio, _ = recording('1541')
    rx = P4Receiver(FS, admitted=True, breakin=True)
    onset = n(23.511604)
    watch = PeerPacketWatch(1, n(22.261604), Clock(Expect.PACKET, onset, .330, 1.25, 0.),
        1, n(23.186604), (n(22.261604), n(1.25)), (n(22.261604), n(1.25)))
    rx.note_emission(Emission(Kind.BODY, Role.ISS, n(23.186604), .797625))
    rx.note_gap(n(23.186604), n(23.984229))
    if measured:
        watch.reference = (1., .000001)
        rx.capture_gaps.clear()
        rx.emissions.clear()
    rx.hear_peer_extent(watch, audio[n(22):n(24.44)], n(22), onset)
    if measured:
        assert watch.heard_on == onset and watch.burst
    else:
        assert watch.heard_on is None and watch.located_raster is None and not watch.burst


@pytest.mark.parametrize('closing', [False, True])
def test_ve3kpg_1532_counter_preserves_pending_close(closing):
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925)
    m._opening = False
    m._body(n(98.739521), 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    m.app_done = m._closing_failure = closing
    _, records = read('1532', 99.664229, Expect.PACKET)
    for reg in records:
        m.observe(replace(reg, responds_to=request.stream_sample), now=n(100.50))
    incoming = next(r.observation for r in records if r.observation.frame)
    due = incoming.stream_sample + n(.925)
    p = m.decide(due-m.lead)
    if closing:
        assert (p.kind, p.status, p.state) == (Kind.BODY, 0x20, State.ISS_CLOSE)
    else:
        assert (p.kind, p.word, p.state) == (Kind.WORD, 'V27', State.IRS_ANSWER)
    assert p.stream_sample / FS == pytest.approx(100.589229, abs=.002)
    assert queue.tx_acked_bytes == 0


def test_ws8eoc_1543_late_v27_reconciles_the_body_that_actually_keyed():
    m, queue, packet = seeded('1543', 30.035)
    _, records = read('1543', 30.960104)
    whole = next(r.observation for r in records if r.observation.word == 'V27'
                 and not r.observation.provisional)
    partial = replace(whole, provisional=True)
    m.observe(RegisteredObservation(partial, Registered.NEW, responds_to=packet.stream_sample),
              now=whole.stream_sample+n(.215))
    assert m._next.kind == Kind.SHORT and m._next.value == 13
    m._next = replace(packet, stream_sample=packet.stream_sample+n(1.25), repeat=True)
    fallback = m.keyed()
    assert queue.tx_acked_bytes == 0
    m.observe(RegisteredObservation(whole, Registered.CONFIRMED, replaced=partial,
        answered=fallback.stream_sample, responds_to=packet.stream_sample),
        now=fallback.stream_sample+n(.02))
    assert m.state == State.ISS_LADDER
    assert m._next.kind == Kind.SHORT and m._next.value == 13
    assert m._next.stream_sample == fallback.stream_sample+n(1.25)
    assert queue.tx_acked_bytes == 0 and not m.outbox.inflight
    assert bytes(queue._outbuf).startswith(LOGIN0)


@pytest.mark.parametrize('outcome', [Registered.CONFIRMED, Registered.EXPIRED])
def test_ve3kpg_1532_t27_delivery_order_commits_only_whole_confirmation(outcome):
    m, queue, packet = seeded('1532', 61.290, 'Y27')
    _, records = read('1532', 62.215167)
    whole = next(r.observation for r in records if r.observation.word == 'T27'
                 and not r.observation.provisional)
    partial = replace(whole, provisional=True)
    m.observe(RegisteredObservation(partial, Registered.NEW, responds_to=packet.stream_sample),
              now=2997214)
    # Class B, row 15 / rule 4: taped T27 to a short-class packet draws the
    # next short form up (k0003 1486.810 -> 1488.061, S2 4.362 -> 5.610), so
    # the challenge answer goes in S1 88.680's SL6 short above row 13's SL5;
    # VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the long.
    assert (m._next.kind, m._next.level) == (Kind.NORMAL, 6)
    assert m._next.status & 3 == 1
    assert m._next.payload.startswith(b'PR: 28637334\r')
    assert m.gateway_packet_due(m._next.stream_sample, n(.84)) is None
    following = m.keyed()
    assert following.stream_sample == packet.stream_sample+n(1.25)
    assert queue.tx_acked_bytes == 0
    m.observe(RegisteredObservation(whole if outcome == Registered.CONFIRMED else partial,
        outcome, replaced=partial, answered=following.stream_sample,
        responds_to=packet.stream_sample), now=n(63.372021))
    assert queue.tx_acked_bytes == (31 if outcome == Registered.CONFIRMED else 0)


@pytest.mark.parametrize('movement', [-3, 3])
def test_ws8eoc_1529_counter_refinement_keeps_its_checked_answer(movement):
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925)
    queue.on_host_data(source('1529'))
    m._opening = False
    m._body(n(18.185833), 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    _, records = read('1529', 19.110250, Expect.PACKET)
    head = next(r.observation for r in records if r.observation.word == 'Y27')
    incoming = next(r.observation for r in records if r.observation.frame)
    m.observe(RegisteredObservation(head, Registered.NEW, responds_to=request.stream_sample),
              now=958681)
    m.observe(RegisteredObservation(incoming, Registered.ENRICHED, responds_to=request.stream_sample),
              now=958681)
    refined = replace(head, stream_sample=incoming.stream_sample+movement, extent_s=.796)
    m.observe(RegisteredObservation(refined, Registered.EXTENDED, replaced=head,
        responds_to=request.stream_sample), now=958894)
    due = incoming.stream_sample+n(.925)
    p = m.decide(due-m.lead+max(0, movement))
    assert (p.kind, p.status, p.payload, p.stream_sample) == (Kind.BODY, 0, LOGIN0, due)
    m.heard = lambda: (n(18.510833), n(3.75), False)
    assert m.peer_span_fits(p, n(.797625), n(.1))
    assert queue.tx_acked_bytes == 0


def test_ve3kpg_1532_submitted_login_contains_the_response_and_the_extra_prefix():
    _, _, audio = recording('1532')
    for at in (61.290063, 62.540063, 63.790063, 65.040063, 66.290063, 67.540063, 68.790063):
        sent = emission('1532', at)
        start = sent['audio_start']-2532
        rx = P4Receiver(FS, admitted=True, breakin=True)
        rx.enable_hold()
        rx.clock = Clock(Expect.PACKET, start, .330, 1.25, 0.)
        origin = start-n(.07)
        if sent['kind'] == Kind.BODY:
            rows = rx.read_window(audio[origin:start+n(.89)], origin, whole=True, reacquire=False)
            peer = next(r.observation for r in rows if r.observation.frame)
            assert peer.frame.data == LOGIN0
        else:
            peer = rx._normal(audio[origin:start+n(.89)], origin)
            assert peer.frame is not None and peer.frame.data.startswith(b'PR: 28637334\r')
        assert peer.frame.status.byte == sent['status']
        assert peer.frame.data == bytes.fromhex(sent['payload']).ljust(len(peer.frame.data), b'\x1e')


def test_ws8eoc_1541_request_retry_has_no_unheard_span_refusal():
    recorded, audio, submitted = recording('1541')

    def bounded(capture, lane='stream.json'):
        return (audio if lane == 'stream.json' else submitted)[:n(24.55)].copy()

    def own(capture, probe):
        spans = [(e['audio_start'], e['audio_end']) for e in probe['emissions']]
        nonzero = np.flatnonzero(submitted)
        for run in np.split(nonzero, np.flatnonzero(np.diff(nonzero) > FS//100)+1):
            if not run.size or run[0] < spans[0][0]-2532:
                continue
            first = min(spans, key=lambda span: abs(span[0]-run[0]))
            lag = first[0]-int(run[0])
            assert lag in (1092, 2532)
            spans.append((int(run[0])+lag, int(run[-1])+1+lag))
        return spans

    options = {k: v for k, v in preset().items()
               if k in ('p4_data', 'p4_breakin', 'p4_answer_offset', 'p4_long_answer_offset')}
    with patch.dict(flights.CAPTURES, {'1541-1215': RECORDS['1541']}), \
            patch.object(flights, 'tape', bounded), \
            patch.object(flights, 'own_transmissions', own):
        probe = flights.replay('1541-1215', queue=((22.90, LOGIN0),), **options)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed'
            and abs(e['at']-n(24.436604)) < n(.005)]
    assert len(keys) == 1
    assert (keys[0]['kind'], keys[0]['status'], keys[0].get('payload', '')) == (Kind.BODY, 0x40, '')
    assert not [e for e in probe.link_events if e['event'] == 'Refused'
                and e['reason'] == 'peer protected span'
                and abs(e['at']-n(24.436604)) < n(.005)]
