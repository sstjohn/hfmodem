# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4oracle, p4words
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_bare_y27_0929 import k0003
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4turn import FS, machine

COPIED = FLIGHT_RECORDS / 'flights-1217b'
RECORDS = {
    'k4msu': ('onair-20261217T142718858685Z-07350b5c-087f-4a8d-9771-0142c08bf164',
               1892938, 1937242),
    'ws8eoc': ('onair-20261215T231919752591Z-e3c58c89-722c-46b9-80be-e366d239daf0',
               1262180, 1306093),
}
UNTAKEN = tuple(RECORDS)
TAKEN = {
    've1424': ('onair-20261217T142452182775Z-f4739c08-2bfa-4341-a19b-94d0e965e98d',
               2193259, 2237643, 'W27'),
    've1536': ('onair-20261217T153631074387Z-ec50a611-4d8d-4d2b-aa92-fef65bad49cb',
               3482022, 3526428, 'T27'),
    'ws1835': ('onair-20261217T183559234837Z-3d7c2525-9298-4a19-bb74-f7f675f033a5',
               1532977, 1577350, 'W27'),
}
RECORDS.update({name: row[:3] for name, row in TAKEN.items()})


def capture(name):
    record = RECORDS[name][0]
    path = OPERATOR_DATA / 'captures' / record
    return path if path.exists() else COPIED / record


@cache
def recording(name):
    path = capture(name)
    probe = json.loads(require_input(path / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', lane):
        return probe, arms.tape(path)


@cache
def counter(name):
    probe, audio = recording(name)
    at = RECORDS[name][2]
    row = next(h for h in probe['heard'] if h['kind'] == Kind.BODY
               and h['onset_sample'] == at and h.get('crc_ok'))
    obs = decode(audio, at, Kind.BODY, row['cfo_hz'])
    assert obs.frame.status.byte == (0x40 if name == 've1536' else 0)
    assert obs.frame.data == b'\x1e'*31
    return obs


def requested(at, payload=b'login bytes waiting for a grant', *, data='long', managed=False):
    turn, queue = machine(role='irs', data=data, long_level=3, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079,
        managed_application=managed)
    queue.on_host_data(payload)
    turn._open_receive_epoch(at-n(1.25))
    turn._next = Proposal(Kind.BODY, at, status=0x40, state=State.IRS_BREAKIN)
    turn.keyed()
    return turn, queue


@pytest.mark.parametrize('name', UNTAKEN)
def test_recorded_counter_body_never_grants_a_sending_turn(name):
    # Rows 22/28: K4MSU-40 12-17 40.359 and WS8EOC-80 12-15
    # 27.210 counter our 0x40; k0003 1461.861 supplies the later V27 grant.
    at = RECORDS[name][1]
    turn, queue = requested(at, data='chirp')
    obs = counter(name)
    turn.observe(RegisteredObservation(obs, Registered.ENRICHED, responds_to=at),
                 now=obs.stream_sample+n(.81))
    due = obs.stream_sample+n(.925)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.kind, proposal.state, proposal.stream_sample, proposal.payload) == (
        Kind.BODY, State.IRS_BREAKIN, due, b'login bytes waiting for a grant')
    turn.keyed()
    assert turn.state == State.IRS_BREAKIN
    assert not [e for e in turn.link_events if e['event'] == 'turn']
    turn.silence(due+n(1.25)-turn.lead, answer_due=due+n(1.25))
    assert turn.state not in (State.ISS_DATA_ACK, State.ISS_LADDER)
    assert turn._next is None or turn._next.kind not in (Kind.SHORT, Kind.LONG, Kind.CHIRP)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('data', ['body', 'long', 'chirp'])
def test_a_previous_local_handback_does_not_grant_the_counter_body(data):
    # Rows 22/28 / K4MSU-40 12-17 40.359: local hand-back
    # history cannot grant a new counter; its data body still requests.
    at = RECORDS['k4msu'][1]
    turn, queue = requested(at, data=data, managed=True)
    turn._handback_attempted = True
    obs = counter('k4msu')
    turn.observe(RegisteredObservation(obs, Registered.ENRICHED, responds_to=at),
                 now=obs.stream_sample+n(.81))
    due = obs.stream_sample+n(.925)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.kind, proposal.state, proposal.payload) == (
        Kind.BODY, State.IRS_BREAKIN, b'login bytes waiting for a grant')
    turn.keyed()
    assert turn.state == State.IRS_BREAKIN
    assert not [e for e in turn.link_events if e['event'] == 'turn']
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('name,monitor', [('k4msu', False), ('ws8eoc', False), ('k4msu', True)])
def test_driver_replays_the_counter_without_entering_the_sender_ladder(name, monitor):
    # Rows 22/28/30: neither recorded counter suffix takes our body.
    replay, turns = replay_counter(name, monitor=monitor)
    at = RECORDS[name][1]
    keys = [e for e in replay.link_events if e['event'] == 'Keyed' and e['at'] > at]
    assert keys and keys[0]['kind'] == Kind.BODY
    assert all(e['state'] not in (State.ISS_DATA_ACK, State.ISS_LADDER) for e in keys)
    assert all(e['kind'] not in (Kind.SHORT, Kind.LONG, Kind.CHIRP) for e in keys)
    if monitor:
        assert turns[0]._receive_epoch == 1
        packets = [h for h in replay.heard if h.get('crc_ok')
                   and h['kind'] in (Kind.NORMAL, Kind.LONG)]
        assert {(h['kind'], h['status']) for h in packets} >= {
            (Kind.NORMAL, 0x41), (Kind.LONG, 0x02), (Kind.LONG, 0x43)}
        for packet in packets:
            due = packet['onset_sample']+n(3.425 if packet['kind'] == Kind.LONG else .925)
            assert any(abs(e['at']-due) < n(.004) for e in keys)


def replay_counter(name, payload=b'login bytes', *, monitor=False, duration=3.2):
    probe, audio = recording(name)
    if monitor:
        audio = witness()
    at = RECORDS[name][1]
    entry = next(e for e in probe['emissions'] if e['audio_start'] == at)
    run = onair._run_p4_link
    turns = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic',
        336, 0, False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:RECORDS[name][2]+n(13.2 if monitor else duration)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = counter(name).cfo_hz
        init = P4Turn.__init__

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            turn._open_receive_epoch(at-n(1.25))
            turn._next = Proposal(Kind.BODY, at, status=0x40, state=State.IRS_BREAKIN)
            turn.keyed()
            rx.note_emission(Emission(Kind.BODY, Role.ISS, at, .798, packet_reply=True))
            turns.append(turn)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'oneside': str(capture(name))}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args:
                [(e['audio_start']-2532, e['audio_end'])
                 for e in ([entry] if monitor else probe['emissions'])]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('oneside', queue=((at/FS-.1, payload),),
            p4_breakin='stock', p4_data='chirp', p4_answer_offset=.925,
            p4_long_answer_offset=3.425, tx_timing_plan=plan)
    return replay, turns


def taken_body(name):
    probe, audio = recording(name)
    at = RECORDS[name][2]+n(.925)
    first = next(e for e in probe['emissions'] if e['audio_start'] == at)
    following = next(e for e in probe['emissions'] if e['audio_start'] == at+n(1.25))
    row = next(h for h in probe['heard'] if h.get('responds_to') == at
               and h['kind'] == Kind.WORD and not h['provisional'])
    obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
    assert obs.word == TAKEN[name][3]
    wire = bytes.fromhex(first['payload']+following['payload'])
    raw = bytearray()
    cursor = 0
    while cursor < len(wire):
        if wire[cursor] == 0x1c:
            assert wire[cursor+1] in (0x7c, 0x7d, 0x7e)
            cursor += 1
            raw.append(wire[cursor]-0x60)
        else:
            raw.append(wire[cursor])
        cursor += 1
    return first, following, row, obs, bytes(raw)+b'pending source bytes'*8


def expected_c1(word, following):
    flown = bytes.fromhex(following['payload'])
    if word != 'T27':
        return Kind(following['kind']), following['status'], flown
    # Class B, row 15: VE3KPG-40 12-17 15:36Z flew c1 as an SL5 long the
    # peer never read. Taped T27 to a short-class packet draws the next short
    # form (k0003 1486.810, S2 4.362): S1 88.680's SL6, same bytes from c1's
    # start, counter 1, more to follow.
    assert (following['kind'], following['status']) == (Kind.LONG, 0x61)
    return Kind.NORMAL, 1, flown[:84]


@pytest.mark.parametrize('name', TAKEN)
@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('previous_turn', [False, True])
def test_recorded_changed_taking_word_grants_and_credits_the_counter_body(name, partial, previous_turn):
    # VE3KPG-40 12-17 48.468 W27 / 75.317 T27 and WS8EOC-40
    # 34.711 W27 take c0; c1 follows with the requested form (rows 13–15).
    first, following, row, obs, payload = taken_body(name)
    turn, queue = requested(RECORDS[name][1], payload)
    turn.normal_long = True
    if previous_turn:
        turn._heard = obs.word
    reply = counter(name)
    turn.observe(RegisteredObservation(reply, Registered.ENRICHED,
        responds_to=turn.last.stream_sample), now=reply.stream_sample+n(.81))
    due = reply.stream_sample+n(.925)
    assert turn.decide(due-turn.lead).state == State.IRS_BREAKIN
    sent = turn.keyed()
    assert sent.payload == bytes.fromhex(first['payload'])
    if partial:
        head = replace(obs, provisional=True, symbols_read=20)
        turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=sent.stream_sample),
            now=obs.stream_sample+n(.19))
        assert queue.tx_acked_bytes == 0
        proposal = turn.decide(due+n(1.25)-turn.lead)
        assert proposal is not None
        keyed = turn.keyed()
        reg = RegisteredObservation(obs, Registered.CONFIRMED, replaced=head,
            responds_to=sent.stream_sample, answered=keyed.stream_sample)
    else:
        keyed = None
        reg = RegisteredObservation(obs, Registered.NEW, responds_to=sent.stream_sample)
    turn.observe(reg, now=obs.stream_sample+n(.245))
    next_packet = keyed or turn._next
    kind, status, field = expected_c1(obs.word, following)
    assert (next_packet.kind, next_packet.status, next_packet.payload) == (kind, status, field)
    assert next_packet.stream_sample == due+n(1.25)
    assert queue.tx_acked_bytes == len(sent.payload) == 31
    assert [e['word'] for e in turn.link_events if e['event'] == 'turn'] == [obs.word]


@pytest.mark.parametrize('name', TAKEN)
def test_driver_counter_take_sends_the_next_packet_as_sender(name):
    first, following, _, obs, payload = taken_body(name)
    replay, turns = replay_counter(name, payload, duration=4.2)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed'
            and e['at'] > RECORDS[name][1]]
    assert keys[0]['kind'] == Kind.BODY and keys[0]['state'] == State.IRS_BREAKIN
    kind, status, field = expected_c1(obs.word, following)
    assert keys[1]['kind'] == kind and keys[1]['state'] == State.ISS_DATA
    assert keys[1]['at'] == pytest.approx(first['audio_start']+n(1.25), abs=n(.003))
    emissions = [e for e in replay.emissions if e['audio_start'] > RECORDS[name][1]]
    assert emissions[1]['status'] == status
    assert emissions[1]['payload'] == field.hex()
    assert turns[0].outbox.arq.tx_acked_bytes == 31
    assert [e['word'] for e in replay.link_events if e['event'] == 'turn'] == [obs.word]


@pytest.mark.parametrize('name', TAKEN)
def test_an_unchanged_word_does_not_take_or_grant_the_counter_body(name):
    # Rule 3: the W27/T27 takes in these flights require a changed register.
    _, _, _, obs, payload = taken_body(name)
    turn, queue = requested(RECORDS[name][1], payload)
    turn._counter_body(RECORDS[name][2]+n(.925))
    sent = turn.keyed()
    turn._heard = obs.word
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=sent.stream_sample),
        now=obs.stream_sample+n(.245))
    assert turn.state not in (State.ISS_DATA_ACK, State.ISS_DATA, State.ISS_LADDER)
    assert queue.tx_acked_bytes == 0
    assert not [e for e in turn.link_events if e['event'] == 'turn']


def test_ws8eoc_1215_did_not_take_the_sid_body():
    # WS8EOC-80 12-15 27.210 counters; no taking word answers our
    # 28.135 SID at 29.060. Its absence cannot authorize the flown v13.
    probe, audio = recording('ws8eoc')
    first = next(e for e in probe['emissions'] if e['audio_start'] == 1350493)
    at = first['audio_start']+n(.925)
    obs = p4oracle.word_at(audio[at-n(.1):at+n(.30)], FS, at-n(.1), .1,
        cfo_hz=counter('ws8eoc').cfo_hz, whole=True, reacquire=True,
        expected_words=('X27', 'V27', 'W27', 'T27', 'Y27', 'Z27', 'U27'))
    assert obs is None
    assert not [h for h in probe['heard'] if h.get('responds_to') == first['audio_start']
                and h.get('word') in ('X27', 'V27', 'W27', 'T27')]
    replay, _ = replay_counter('ws8eoc', bytes.fromhex(first['payload'])+b'PR: pending\r')
    keys = [e for e in replay.link_events if e['event'] == 'Keyed'
            and e['at'] > first['audio_start']+n(.01)]
    assert keys and all(e['state'] == State.IRS_BREAKIN and e['kind'] == Kind.BODY for e in keys)


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('retry', ['none', 'body', 'request'])
def test_row28_counter_body_waits_for_its_v27_take_before_v13(partial, retry):
    # k0003 1459.087 request, 1460.011 counter, 1460.937 body,
    # 1461.861 V27, 1462.187 v13; row 28's body does not award the turn.
    start = 1458.5
    audio = k0003(start, 1463.)
    request = decode(audio, n(1459.087-start), Kind.BODY, 3.)
    reply = decode(audio, n(1460.011-start), Kind.BODY, 3.)
    offered = decode(audio, n(1460.937-start), Kind.BODY, 3.)
    grant = read_word(audio, n(1461.861-start), 3.)
    assert (request.frame.status.byte, reply.frame.status.byte,
            offered.frame.status.byte, grant.word) == (0x40, 0x40, 0, 'V27')
    from hfmodem.tests.shrike.test_p4_reference_twins_1208 import on_tape
    rung = on_tape('caller', 1462.187)
    assert (rung.value, rung.header) == (13, 'A')
    payload = source_payload(offered.frame.status, offered.frame.data)
    turn, queue = requested(request.stream_sample, payload)
    turn.observe(RegisteredObservation(reply, Registered.ENRICHED,
        responds_to=turn.last.stream_sample), now=reply.stream_sample+n(.81))
    due = reply.stream_sample+n(.925)
    turn.decide(due-turn.lead)
    sent = turn.keyed()
    assert sent.state == State.IRS_BREAKIN and sent.kind == Kind.BODY
    assert sent.payload == payload
    assert sent.stream_sample/FS+start == pytest.approx(1460.937, abs=.003)
    due = sent.stream_sample+n(1.25)
    if retry != 'none':
        if retry == 'body':
            turn._repeat()
        else:
            turn._next = Proposal(Kind.BODY, due, status=0x40,
                state=State.IRS_BREAKIN, purpose='counter-request')
        turn.keyed()
        due += n(1.25)
        assert {'X27', 'V27', 'W27', 'T27'} <= turn.expected_words()
    if partial:
        head = replace(grant, provisional=True, symbols_read=20)
        turn.observe(RegisteredObservation(head, Registered.NEW,
            responds_to=sent.stream_sample),
            now=sent.stream_sample+n(1.3) if retry != 'none' else grant.stream_sample+n(.19))
        assert queue.tx_acked_bytes == 0
        assert turn.decide(due-turn.lead).value == 13
        keyed = turn.keyed()
        reg = RegisteredObservation(grant, Registered.CONFIRMED, replaced=head,
            responds_to=sent.stream_sample, answered=keyed.stream_sample)
    else:
        reg = RegisteredObservation(grant, Registered.NEW, responds_to=sent.stream_sample)
    turn.observe(reg, now=(keyed.stream_sample+n(.01) if partial else
        sent.stream_sample+n(1.35) if retry != 'none' else grant.stream_sample+n(.245)))
    assert turn.state == State.ISS_LADDER
    proposal = keyed if partial else turn._next
    assert (proposal.kind, proposal.value, proposal.stream_sample) == (
        Kind.SHORT, 13, due)
    # Class B / row 14: k0003 1461.861 grants, but its 1460.937
    # body is replayed from byte zero in the long, as at 1477.460.
    assert queue.tx_acked_bytes == 0


def test_unchanged_v27_does_not_grant_or_credit_a_counter_body():
    # Rule 3 / k0003 1461.861: V27 grants as a changed taking word,
    # not as an unconditional grant to a data-bearing counter answer.
    start = 1458.5
    audio = k0003(start, 1463.)
    grant = read_word(audio, n(1461.861-start), 3.)
    turn, queue = requested(n(1459.087-start))
    turn._counter_body(n(1460.937-start))
    sent = turn.keyed()
    turn._heard = 'V27'
    turn.observe(RegisteredObservation(grant, Registered.NEW,
        responds_to=sent.stream_sample), now=grant.stream_sample+n(.245))
    assert turn.state == State.IRS_BREAKIN
    assert queue.tx_acked_bytes == 0
    assert not [e for e in turn.link_events if e['event'] == 'turn']


@pytest.mark.parametrize('data', ['body', 'long'])
def test_unanswered_counter_body_keeps_irs_and_its_uncredited_prefix(data):
    # 2327 120.024 -> 121.274: body mode repeats the data request;
    # the recorded X27 at 122.203 can then take its copy. The robust
    # ladder policy keeps its empty request (K4MSU 78.784 -> 80.034).
    turn, queue = requested(0, b'pending source bytes'*8, data=data)
    turn._counter_body(n(.925))
    sent = turn.keyed()
    due = sent.stream_sample+n(1.25)
    turn.silence(due-turn.lead, answer_due=due)
    request = turn.decide(due-turn.lead)
    assert (request.kind, request.state, request.stream_sample) == (
        Kind.BODY, State.IRS_BREAKIN, due)
    assert (request.payload, request.status) == (
        (sent.payload, sent.status) if data == 'body' else (b'', 0x40))
    assert queue.tx_acked_bytes == 0
    assert turn.outbox.inflight == sent.payload
    assert not [e for e in turn.link_events if e['event'] == 'turn']


def test_row43_late_offer_data_body_is_still_a_request_until_a_grant():
    # Rows 28/43 / K4MSU 05:34Z 279.054 c2 offers: a data-body
    # request keeps IRS authority until the peer's V27 grants the turn.
    from hfmodem.tests.shrike.test_p4_longgrid2_1215 import long_packet

    obs = replace(long_packet(), late_decode=True)
    turn, queue = machine(role='irs', breakin='stock', data='long', long_level=3,
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    queue.on_host_data(b'late offer body waiting for a grant')
    turn._heard = 'W27'
    turn._open_receive_epoch(obs.stream_sample-n(3.75))
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=obs.stream_sample+n(3.40))
    due = obs.stream_sample+n(7.175)
    proposal = turn.decide(due-turn.lead)
    assert proposal is not None and proposal.kind == Kind.BODY and proposal.payload
    assert proposal.state == State.IRS_BREAKIN and proposal.stream_sample == due
    sent = turn.keyed()
    assert turn.state == State.IRS_BREAKIN
    assert turn._heard == 'W27'
    assert not [e for e in turn.link_events if e['event'] == 'turn']
    assert queue.tx_acked_bytes == 0
    # Row 43 retains actual word history; rule 3's held W27 takes nothing.
    held = replace(taken_body('ws1835')[3], stream_sample=due+n(.925),
        cfo_hz=obs.cfo_hz+p4words.CARRIER_HZ.get('W27', 0.))
    turn.observe(RegisteredObservation(held, Registered.NEW,
        responds_to=sent.stream_sample), now=held.stream_sample+n(.245))
    assert turn.state not in (State.ISS_DATA, State.ISS_DATA_ACK, State.ISS_LADDER)
    assert queue.tx_acked_bytes == 0
    assert not [e for e in turn.link_events if e['event'] == 'turn']


@pytest.mark.parametrize('bad', ['weak', 'unexpected', 'provisional', 'expired', 'stale'])
def test_iss_recovery_requires_a_current_qualified_peer_packet(bad):
    # Rule 1: the K4MSU 45.359 c2 is a sender packet; an old or
    # unqualified observation cannot transfer its turn to a different slot.
    turn, queue = requested(n(39.434208))
    turn._short(n(44.), 0)
    turn.keyed()
    obs = witness_packet(45.359355, Kind.LONG)
    if bad in ('weak', 'unexpected', 'provisional'):
        obs = replace(obs, **{bad: True})
    elif bad == 'stale':
        obs = replace(obs, stream_sample=n(40.))
    turn.observe(RegisteredObservation(obs,
        Registered.EXPIRED if bad == 'expired' else Registered.NEW), now=n(48.7))
    assert turn.state == State.ISS_LADDER and queue.tx_acked_bytes == 0


def test_row29_v27_from_the_requester_grants_the_countering_station():
    # k0003 1480.887 request, 1481.811 counter, caller's V27
    # 1482.737, N9VC's v13 1483.060: the caller does not become ISS.
    start = 1480.
    audio = k0003(start, 1484.)
    request = decode(audio, n(1480.887-start), Kind.BODY, 3.)
    reply = decode(audio, n(1481.811-start), Kind.BODY, 3.)
    grant = read_word(audio, n(1482.737-start), 3.)
    assert request.frame.status.byte == reply.frame.status.byte == 0x40
    assert grant.word == 'V27'
    requester, _ = requested(request.stream_sample, payload=b'')
    requester.observe(RegisteredObservation(reply, Registered.ENRICHED,
        responds_to=requester.last.stream_sample), now=reply.stream_sample+n(.81))
    answer = requester.decide(reply.stream_sample+n(.925)-requester.lead)
    assert (answer.kind, answer.word, answer.state) == (Kind.WORD, 'V27', State.IRS_ANSWER)
    countering, queue = machine(role='irs', data='long', long_level=3,
        breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    countering._next = Proposal(Kind.BODY, reply.stream_sample,
        status=0x40, state=State.ISS_GRANT)
    countering.keyed()
    countering.observe(RegisteredObservation(grant, Registered.NEW,
        responds_to=reply.stream_sample), now=grant.stream_sample+n(.245))
    assert (countering._next.kind, countering._next.value) == (Kind.SHORT, 13)
    assert countering._next.stream_sample/FS+start == pytest.approx(1483.060, abs=.004)
    assert queue.tx_acked_bytes == 0


def test_row13_real_x27_takes_the_counter_body_and_grants_c1_normal():
    # Row 13 / K4MSU-30m 12-16 00:53Z: X27 at 5,472,367
    # takes the 31-byte counter body, then c1 carries only the suffix.
    from hfmodem.tests.shrike import test_p4_k4msu_0053_1216 as take_pin

    row, obs = next((row, obs) for row, obs in take_pin.replies()
                    if row['responds_to'] == take_pin.BODY and obs.word == 'X27')
    payload = b'body bytes waiting for a grant!'+b'suffix'*20
    turn, queue = requested(take_pin.BODY-n(1.85), payload)
    turn._data(take_pin.BODY, State.IRS_BREAKIN, Kind.BODY)
    turn._next = replace(turn._next, purpose='counter-body')
    first = turn.keyed()
    assert first.payload == payload[:31]
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=first.stream_sample),
                 now=row['received_at_sample'])
    following = turn._next
    assert (following.kind, following.status, following.payload) == (Kind.NORMAL, 1, payload[31:71])
    assert queue.tx_acked_bytes == 31
    assert [e['word'] for e in turn.link_events if e['event'] == 'turn'] == ['X27']


@cache
def witness():
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from hfmodem.core import wav

    path = capture('k4msu')
    metadata = json.loads(require_input(path / 'witness.json').read_text())
    stream = json.loads(require_input(path / 'recording.json').read_text())
    with require_input(next((path / 'witness').glob('*.flac'))).open('rb') as source, \
            wav.decoded(source) as decoded:
        rate, pcm = wavfile.read(decoded)
    offset = stream['lanes']['rx']['monotonic_origin']-metadata['monotonic_origin']+.085
    audio = resample_poly(pcm.astype(float)/32768., FS, rate)
    return audio[n(offset):]


@cache
def witness_packet(at, kind):
    if kind == Kind.BODY:
        return decode(witness(), n(at), kind, 1.85)
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=1.85)
    rx.enable_hold()
    rx._had_irs_emission = True
    rx.expected = True
    rx.clock = Clock(Expect.PACKET, n(at), .330, 3.75, 1.85)
    origin = n(at)-n(.1)
    obs, = [r.observation for r in rx.read_window(witness()[origin:n(at)+n(3.4)],
        origin, whole=True, reacquire=False, long_fallback=True)
        if r.observation.frame is not None]
    assert obs.kind == kind
    return obs


@pytest.mark.parametrize('at,kind,status,size', [(44.109355, Kind.NORMAL, 0x41, 40),
    (45.359355, Kind.LONG, 0x02, 203), (49.109271, Kind.LONG, 0x43, 203)])
def test_iss_watch_reads_peer_c1_c2_c3_and_answers_as_irs(at, kind, status, size):
    # Rule 1 / K4MSU-40 12-17: normal SL5 c1, then c2/c3 longs
    # retain the peer's turn and owe +0.925/+3.425 answers.
    turn, queue = requested(n(39.434208))
    turn._short(n(at-1.1), 0)
    sent = turn.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=1.85)
    rx.enable_hold()
    rx._had_irs_emission = True
    previous, previous_kind = ((42.8592, Kind.BODY) if kind == Kind.NORMAL else
        (44.109355, Kind.NORMAL) if status == 0x02 else (45.359355, Kind.LONG))
    anchor = witness_packet(previous, previous_kind)
    rx.observations.append(anchor)
    rx.note_emission(Emission(sent.kind, Role.ISS, sent.stream_sample, .758))
    rx.sync_peer_watch(None)
    watch = rx.peer_watch
    assert watch is not None and watch.passive and rx.clock.expects == Expect.WORD
    onset = watch.clock.next_due
    assert onset == pytest.approx(n(at), abs=n(.003))
    origin = onset-n(.1)
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        regs = rx.read_window(witness()[origin:onset+n(3.4 if kind == Kind.LONG else .88)],
            origin, whole=True, reacquire=False, long_fallback=True)
    packet, = [r for r in regs if r.observation.frame is not None]
    obs = packet.observation
    assert (obs.kind, obs.frame.status.byte, obs.frame.data) == (kind, status, b'\x1e'*size)
    assert packet.peer_watch_generation is None
    assert rx.finish_cycle(obs.stream_sample) == 0
    turn.observe(packet, now=obs.stream_sample+n(3.34 if kind == Kind.LONG else .81))
    assert turn.state == State.IRS_ANSWER
    due = obs.stream_sample+n(3.425 if kind == Kind.LONG else .925)
    answer = turn.decide(due-turn.lead)
    assert answer.stream_sample == due
    assert answer.state in (State.IRS_ANSWER, State.IRS_BREAKIN)
    assert answer.kind in (Kind.WORD, Kind.BODY)
    assert queue.tx_acked_bytes == 0


def test_iss_receives_and_answers_the_recorded_peer_chirp():
    # Rule 1 / WS8EOC-80 12-17 05:26Z 188.465: its c2/0x62
    # chirp remains a sender packet beside an ISS word expectation.
    from hfmodem.tests.shrike.test_p4_annrep_1215 import recording as chirp_recording

    probe, audio = chirp_recording()
    row = next(h for h in probe['heard'] if h['kind'] == Kind.CHIRP
               and h.get('crc_ok') and h.get('status') == 0x62)
    at = row['onset_sample']
    turn, queue = requested(at-n(2.))
    turn.allow_breakin = False
    turn._short(at-n(1.1), 0)
    sent = turn.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=row['cfo_hz'])
    rx.enable_hold()
    rx._had_irs_emission = True
    rx.note_emission(Emission(sent.kind, Role.ISS, sent.stream_sample, .758))
    packet_clock = Clock(Expect.PACKET, at, .330, 3.75, row['cfo_hz'])
    origin = at-n(.1)
    with rx.scoped_clock(packet_clock):
        packet, = [r for r in rx.read_window(audio[origin:at+n(3.4)], origin,
            whole=True, reacquire=False, long_fallback=True) if r.observation.frame is not None]
    assert packet.observation.kind == Kind.CHIRP and packet.observation.frame.status.byte == 0x62
    turn.observe(packet, now=at+n(3.33))
    assert turn.state == State.IRS_ANSWER
    due = packet.observation.stream_sample+n(3.425)
    answer = turn.decide(due-turn.lead)
    assert (answer.kind, answer.state, answer.stream_sample) == (Kind.WORD, State.IRS_ANSWER, due)
    assert queue.tx_acked_bytes == 0


def test_passive_packet_read_preserves_the_independent_grant_word():
    # Row 26 / WS8EOC-80 12-17 05:26Z: the placed V27's
    # confirmation belongs to its request clock beside the packet watch.
    from hfmodem.tests.shrike import test_p4_grantkey_1215 as grant_pin

    peer = grant_pin.peer()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=peer.cfo_hz)
    rx.enable_hold()
    rx._emit(peer, [])
    rx.note_emission(Emission(Kind.WORD, Role.ISS, grant_pin.REQUEST, .244, word='Y27'))
    rx.sync_peer_watch(None)
    watch = rx.peer_watch
    _, head = grant_pin.grant(True)
    rx._emit(head, [])
    primary = rx.clock
    carrier = rx.cfo_hz, rx._word_cfo_hz
    onset = watch.clock.next_due
    origin = onset-n(.1)
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        rows = rx.read_window(grant_pin.recording()[1][origin:onset+n(3.4)],
            origin, whole=True, reacquire=False, long_fallback=True)
    assert rx.clock is primary and head in rx.observations
    assert (rx.cfo_hz, rx._word_cfo_hz) == pytest.approx(carrier)
    assert not [r for r in rows if r.observation.kind == Kind.WORD and r.observation.word == 'V27']
    assert not [r for r in rows if r.replaced is head and r.outcome == Registered.EXPIRED]


def test_passive_packet_watch_leaves_empty_answer_cycles_to_the_iss_clock():
    # Rule 1 / K4MSU-40 12-17: three short peer-watch reads beside
    # one long ISS answer opportunity cannot count as three missed answers.
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.observations.append(counter('k4msu'))
    rx.note_emission(Emission(Kind.CHIRP, Role.ISS, n(50.039), 3.308))
    rx.sync_peer_watch(None)
    watch = rx.peer_watch
    for _ in range(3):
        assert rx.finish_peer_watch(watch, watch.clock.next_due) == 0
    assert rx.finish_cycle(rx.clock.next_due) == 1
    assert rx.finish_cycle(rx.clock.next_due) == 1
    assert rx.finish_cycle(rx.clock.next_due+n(3.75)) == 2


def test_stale_peer_projection_cannot_mask_empty_iss_cycles():
    # K4MSU-40 12-17: stale 40.359 projected into our 41.284 body
    # and 42.534 ladder; each subsequent missed cycle still counts.
    rx = P4Receiver(FS, admitted=True)
    rx.peer_onset = n(40.359208)
    for at, kind, duration, due in ((41.284, Kind.BODY, .798, 42.209),
            (42.534, Kind.SHORT, .758, 43.469), (50.039, Kind.CHIRP, 3.308, 53.442)):
        rx.note_emission(Emission(kind, Role.ISS, n(at), duration))
        before = rx.silent_cycles
        assert not rx._masked(n(due))
        assert rx.finish_cycle(n(due)) == before+1


@pytest.mark.parametrize('placed,shift,expected', [(True, 0., True),
    (False, 0., False), (True, -1.25, False)])
def test_mask_requires_a_fresh_placed_overlapping_peer_head(placed, shift, expected):
    # Rule 1: only a head placed in this slot can establish actual overlap.
    rx = P4Receiver(FS, admitted=True)
    rx.note_emission(Emission(Kind.BODY, Role.ISS, n(10.), .798))
    rx.observations.append(Observation(Kind.LONG, FS, 0, n(10.2+shift),
        n(10.2+shift), 3.3, 0., .9, placed=placed, provisional=True))
    assert rx._masked(n(10.2)) is expected
