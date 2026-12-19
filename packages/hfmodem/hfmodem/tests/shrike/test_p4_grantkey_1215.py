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

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4chirprx, p4host, p4oracle
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import P4Turn, PeerPhase, Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261217T052620986096Z-616ee8e1-fb39-4cf3-ab58-145864b38a03'
COPIED = FLIGHT_RECORDS / 'flights-1217a'
CHIRP, REQUEST, GRANT = 9946385, 10110785, 10154880
DUE = REQUEST + n(1.25)
SOURCE = b'FS +\r'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not capture.exists():
        capture = COPIED / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


@cache
def grant(partial):
    probe, audio, submitted = recording()
    row = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
               and abs(h['onset_sample']-GRANT) < n(.003) and h['provisional'] == partial)
    origin = GRANT-n(.1)
    obs = p4oracle.word_at(audio[origin:GRANT+n(.22 if partial else .85)],
        FS, origin, .1, cfo_hz=15.002348252247907, whole=not partial,
        provisional=partial, expected_words=('X27', 'V27', 'Y27', 'Z27'), reacquire=True)
    assert obs.word == 'V27' and obs.placed and obs.weak and not obs.unexpected
    assert obs.symbols_read == (20 if partial else 27)
    assert obs.score == pytest.approx(.814096 if partial else .845052, abs=.001)
    request = next(e for e in probe['emissions'] if e['audio_start'] == REQUEST)
    at = request['output_enqueue_sample']
    sent = p4oracle.word_at(submitted[at-n(.1):at+n(.85)], FS, at-n(.1), .1,
        cfo_hz=0., whole=True, expected_words=('Y27',), reacquire=True)
    assert sent.word == 'Y27' and not sent.weak
    return row, obs


@cache
def peer():
    probe, audio, _ = recording()
    row = next(h for h in probe['heard'] if h['kind'] == Kind.CHIRP
               and h['onset_sample'] == CHIRP and h.get('crc_ok'))
    received = p4chirprx.decode_packet(audio, start_sample=CHIRP,
                                     frequency_offset=row['cfo_hz'])
    assert received.frame.status.byte == 2 and received.marker == 9
    assert received.frame.data == b' 4247 0\rF> F8\r'.ljust(22, b'\x1e')
    assert any(bytes.fromhex(e.get('payload') or '') == SOURCE for e in probe['emissions'])
    return Observation(Kind.CHIRP, FS, 0, CHIRP, CHIRP, 3.3075,
                       row['cfo_hz'], 0., frame=received.frame)


def requested(turn):
    turn._opening = False
    turn.outbox.arq.on_host_data(SOURCE)
    obs = peer()
    turn.peer_phase = PeerPhase(CHIRP, Kind.CHIRP, n(3.75), turn._peer_generation,
                               (Kind.CHIRP, CHIRP, 2, obs.frame.data))
    turn._peer_cycle = 3.75
    turn._open_receive_epoch(CHIRP)
    turn.events.append(RegisteredObservation(obs, Registered.CONFIRMED))
    turn._next = Proposal(Kind.WORD, REQUEST, word='Y27', state=State.IRS_BREAKIN)
    return turn.keyed()


@pytest.mark.parametrize('partial', [False, True])
def test_row26_ws8eoc_0526_placed_grant_keeps_the_first_sender_slot(partial):
    # Rows 22/26 / rule 6, WS8EOC-80 12-17 05:26Z: the V27 at
    # 211.560 grants bare Y27 210.641; its low match must not leave v13 unkeyed.
    turn, queue = machine(role='irs', data='long', long_level=3, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    requested(turn)
    row, obs = grant(partial)
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=REQUEST),
                 now=row['received_at_sample'] if partial else GRANT+n(.244))
    p = turn.decide(DUE-turn.lead)
    assert p is not None
    assert (p.kind, p.value, p.header, p.state, p.stream_sample) == (
        Kind.SHORT, 13, 'A', State.ISS_LADDER, DUE)
    assert p.stream_sample/FS == pytest.approx(obs.stream_sample/FS+.325, abs=.007)
    assert turn.can_key(p) and turn.peer_phase is None and turn.peer_watch is None
    first = turn.keyed()
    if partial:
        whole_row, whole = grant(False)
        turn.observe(RegisteredObservation(whole, Registered.CONFIRMED, replaced=obs,
            responds_to=REQUEST, answered=first.stream_sample), now=whole_row['received_at_sample'])
        assert turn.state == State.ISS_LADDER and turn.last is first
        assert not any(e['event'] == 'turn-withdrawn' for e in turn.link_events)
    assert queue.tx_acked_bytes == 0 and not turn.outbox.inflight
    assert bytes(queue._outbuf) == SOURCE and turn.close_context is None


def test_row26_ws8eoc_0526_whole_grant_keeps_the_unkeyed_first_short():
    # Row 26, WS8EOC-80 12-17 05:26Z: the full low-match V27 agrees
    # with its head. No stock tape covers publication before the first key.
    turn, queue = machine(role='irs', data='long', long_level=3, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    requested(turn)
    row, head = grant(True)
    turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=REQUEST),
                 now=row['received_at_sample'])
    first = turn._next
    _, whole = grant(False)
    turn.observe(RegisteredObservation(whole, Registered.CONFIRMED, replaced=head,
        responds_to=REQUEST), now=GRANT+n(.250))
    assert turn._next is first and turn.state == State.ISS_LADDER
    assert (first.value, first.header, first.stream_sample) == (13, 'A', DUE)
    assert not any(e['event'] == 'turn-withdrawn' for e in turn.link_events)
    assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == SOURCE


def test_row26_ws8eoc_0526_first_short_keeps_physical_admission_rescue():
    # Row 26 / rule 1: this grant owns request +1.250 even when a read
    # crosses the planning cutoff. No stock tape specifies decoder lateness.
    turn, queue = machine(role='irs', data='long', long_level=3, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    requested(turn)
    _, obs = grant(True)
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=REQUEST),
                 now=DUE-turn.lead+1)
    rolled = turn._next
    assert rolled.stream_sample == DUE+n(1.25)
    turn._next = owed = turn.owed(rolled, DUE)
    assert (owed.kind, owed.value, owed.header, owed.stream_sample) == (Kind.SHORT, 13, 'A', DUE)
    assert turn.can_key(owed)
    sent = turn.keyed()
    assert (sent.kind, sent.value, sent.header, sent.stream_sample, sent.state, sent.payload) == (
        Kind.SHORT, 13, 'A', DUE, State.ISS_LADDER, b'')
    assert turn.last is sent
    assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == SOURCE


@pytest.mark.parametrize('bad', ['unplaced', 'incomplete', 'phase', 'carrier',
    'unexpected', 'unassociated', 'expired', 'expired-no-phase', 'stale-response', 'body'])
def test_row26_ws8eoc_0526_grant_still_needs_its_request_and_word_support(bad):
    # Rows 22/26: this V27 is a grant only on its keyed request's answer
    # phase and peer carrier; the lower placed-word knee is not acquisition.
    turn, queue = machine(role='irs', data='long', long_level=3, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    requested(turn)
    _, obs = grant(True)
    if bad == 'unplaced':
        obs = replace(obs, placed=False)
    elif bad == 'incomplete':
        obs = replace(obs, symbols_read=19)
    elif bad == 'phase':
        obs = replace(obs, stream_sample=obs.stream_sample+n(.15))
    elif bad == 'carrier':
        obs = replace(obs, cfo_hz=113.)
    elif bad == 'unexpected':
        obs = replace(obs, unexpected=True)
    elif bad == 'body':
        obs = replace(obs, extent_s=.8)
    elif bad == 'expired-no-phase':
        turn.peer_phase = None
    turn.observe(RegisteredObservation(obs,
        Registered.EXPIRED if bad in ('expired', 'expired-no-phase') else Registered.NEW,
        responds_to=None if bad == 'unassociated' else REQUEST,
        response_generation=999 if bad == 'stale-response' else None), now=DUE-turn.lead)
    assert turn.state == State.IRS_BREAKIN
    assert turn._next is None or turn._next.state != State.ISS_LADDER
    assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == SOURCE


@pytest.mark.parametrize('suffix', [False, True])
def test_driver_ws8eoc_0526_keys_v13_without_a_missed_or_refused_slot(suffix):
    # Rows 22/26/3/46, WS8EOC-80 12-17 05:26Z: the first key and
    # the granted raster stay owed through the next readable V27 at 222.810.
    # This fixed-tape suffix answers the flown silence, not the corrected keys.
    probe, raw, _ = recording()
    receipt = grant(True)[0]['received_at_sample']
    first = next(e for e in probe['emissions'] if e['audio_start'] == REQUEST)
    audio = raw[:DUE+n(14.8 if suffix else .8)].copy()
    spans = [(e.get('output_enqueue_sample', e['audio_start']-2532), e['audio_end'])
             for e in probe['emissions']]
    for left, right in spans:
        audio[left:right] = 0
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
    tx.p4_probe.values = (7, 38)
    for key, value in arms.preset().items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio)-stream.pos)/FS
    tx.p4_link_options.tx_timing_plan = TxTimingPlan(
        'ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)
    rx, take = tx.sessrx.p4, stream.take_until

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
            if any(r.observation.kind == Kind.WORD and r.observation.provisional
                   and r.observation.word == 'V27'
                   and abs(r.observation.stream_sample-GRANT) < n(.003) for r in result):
                # Row 26: this head arrived only 14 samples before the
                # decision in WS8EOC-80 12-17 05:26Z; its slot is still owed.
                stream.wall = max(stream.wall, receipt)
            return result

        setattr(rx, method, timed)
    transmit = tx._tx
    outgoing = []

    def emit(audio, what):
        outgoing.append(audio.copy())
        transmit(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)

    tx._tx = emit
    turns = []

    def seed(turn, *args, **kwargs):
        requested(turn)
        rx.emissions.clear()
        rx.cfo_hz, rx._body_carrier_known = 15.002348252247907, True
        rx._peer_heads = sorted({h['onset_sample'] for h in probe['heard']
            if h['kind'] in (Kind.LONG, Kind.CHIRP) and h['onset_sample'] <= CHIRP})[-2:]
        rx.note_emission(Emission(Kind.WORD, Role.IRS, REQUEST,
            (first['audio_end']-REQUEST)/FS, word='Y27'))
        turns.append(turn)

    adapter = p4host.P4Host
    with ExitStack() as stack:
        arms.declared(stack, stream)
        stack.enter_context(patch.object(P4Turn, 'seed_opening', seed))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(REQUEST % n(1.25),
            n(1.25), 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed' and e['at'] > REQUEST]
    expected = [(Kind.SHORT, 13, 'A', State.ISS_LADDER, DUE)]
    if suffix:
        expected = [(Kind.SHORT, value, header, State.ISS_LADDER, DUE+i*n(1.25))
            for i, (value, header) in enumerate(((13, 'A'), (13, 'B'), (49, 'A'),
                                               (49, 'B'), (53, 'A'), (53, 'B')))]
        chirp = next(e for e in probe['emissions'] if e.get('kind') == Kind.CHIRP
                     and e['audio_start'] > REQUEST)
        first_chirp = DUE+6*n(1.25)+chirp['audio_start']-chirp['proposed_at']
        expected += [(Kind.CHIRP, None, 'A', State.ISS_DATA, first_chirp+i*n(3.75))
                     for i in range(2)]
        assert any(h['word'] == 'V27' and not h['provisional'] and not h['weak']
                   and abs(h['onset_sample']-n(222.810)) < n(.003)
                   for h in tx.p4_probe.heard)
        assert all(e['status'] == 0x41 and bytes.fromhex(e['payload']) == SOURCE
                   for e in tx.p4_probe.emissions if e['kind'] == Kind.CHIRP)
    assert [(e['kind'], e['value'], e['header'], e['state'], e['at']) for e in keys] == expected
    assert not [e for e in tx.p4_probe.link_events if e['event'] in ('Refused', 'KeyGuarantee')]
    assert all(e['missed_slots'] == 0 for e in tx.p4_probe.link_events if e['event'] == 'Decision')
    head = next(h for h in tx.p4_probe.heard if h['word'] == 'V27' and h['provisional'])
    assert (head['received_at_sample'], head['capture_end_sample']) == (receipt, 10165505)
    assert turns[0].outbox.arq.tx_acked_bytes == 0 and not turns[0].outbox.inflight
    assert len(outgoing) == len(expected)
    waveform = np.pad(outgoing[0], (n(.1), n(.1)))
    short = p4oracle.robust_at(waveform, FS, .1, 0.)
    assert (short['p4_value'], short['p4_hdr'], short['p4_walsh_peak']) == (13, 'A', 64)
