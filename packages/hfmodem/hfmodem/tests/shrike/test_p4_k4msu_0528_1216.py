# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import Kind, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261216T052834257836Z-3bbd0dd9-1642-4978-bfb1-69447f00f503'
COPIED = FLIGHT_RECORDS / 'flights-0525'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not capture.exists():
        capture = COPIED / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


def emission(at):
    row = min(recording()[0]['emissions'], key=lambda e: abs(e['audio_start'] - n(at)))
    assert abs(row['audio_start'] - n(at)) < n(.003)
    return row


@cache
def request():
    probe, audio, _ = recording()
    row = next(h for h in probe['heard'] if h['kind'] == Kind.BODY
               and abs(h['onset_sample'] - n(100.356)) < n(.003))
    obs = decode(audio, row['onset_sample'], Kind.BODY, row['cfo_hz'])
    assert obs.frame.status.byte == 0x40 and obs.frame.data == b'\x1e' * 31
    return obs


def offered(queued):
    row = emission(96.937)
    packet = decode(recording()[2], row['output_enqueue_sample'], Kind.LONG,
                    previous=3)
    payload = source_payload(packet.frame.status, packet.frame.data)
    assert (packet.frame.status.byte, payload) == (0x40, b'05MH 572 426 0\rF> A9\r')
    turn, queue = machine(data='long', long_level=2, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(payload)
    turn._first_data = False
    turn._heard = 'X27'
    turn._data(row['audio_start'], kind=Kind.LONG)
    actual = turn.keyed()
    assert actual.final and actual.payload == payload
    if queued:
        queue.on_host_data(b'FS Y\r')
    obs = request()
    turn.observe(RegisteredObservation(obs, Registered.ENRICHED,
                 responds_to=actual.stream_sample), now=obs.stream_sample+n(.83))
    return turn, queue, payload


@pytest.mark.parametrize('queued', [False, True])
def test_row22_empty_request_after_the_final_long_grants_unless_bytes_wait(queued):
    # Row 22, K4MSU-80 12-16 05:28Z 100.356: empty request after 0x40;
    # k0003 1460.011 is a counter, while V27 grants 20/26 empty requests.
    turn, queue, payload = offered(queued)
    due = request().stream_sample+n(.925)
    proposal = turn.decide(due-turn.lead)
    assert proposal.stream_sample == due
    assert due/FS == pytest.approx(101.280979, abs=.002)
    assert queue.tx_acked_bytes == len(payload)
    if queued:
        assert (proposal.kind, proposal.status, proposal.payload, proposal.state) == (
            Kind.BODY, 0x40, b'', State.ISS_GRANT)
        assert bytes(queue._outbuf) == b'FS Y\r'
    else:
        assert (proposal.kind, proposal.word, proposal.purpose) == (Kind.WORD, 'V27', 'peer-grant')
        grant = turn.keyed()
        assert turn.state == State.IRS_ANSWER and not turn._bytes_waiting()
        rx = P4Receiver(FS, admitted=True, breakin=True)
        rx.note_emission(Emission(Kind.WORD, Role.IRS, grant.stream_sample, .244),
                         peer_request=grant.current_slot)
        assert rx.clock.expects == Expect.PACKET
        assert rx.clock.next_due == request().stream_sample+n(1.25)
        assert rx.clock.next_due == grant.stream_sample+n(.325)


@pytest.mark.parametrize('bad', [None, 'weak', 'unassociated', 'phase', 'queued'])
@pytest.mark.parametrize('held', [False, True])
def test_v27_to_our_empty_counter_starts_the_idle_ladder_within_one_cycle(bad, held):
    # Rows 18-20/26, k0003 counter 1481.811 -> V27 1482.737 ->
    # v13/A 1483.060: K4MSU 05:28Z supplies the incoming V27 at 105.956.
    # No stock tape covers the late-read suffix behind an idle fallback.
    probe, audio, submitted = recording()
    row = emission(110.031 if held else 105.031)
    body = decode(submitted, row['output_enqueue_sample'], Kind.BODY)
    assert body.frame.status.byte == 0x40 and body.frame.data == b'\x1e'*31
    turn, queue = machine(data='body', breakin='stock', answer_offset=.925)
    turn._body(row['audio_start'], 0x40, State.ISS_GRANT)
    counter = turn.keyed()
    due = counter.stream_sample+n(1.25)
    if held:
        # Rule 1: the flight's first empty normal is 112.531; a grant
        # delivered behind it retains its counter. No stock late-read tape.
        idle = emission(112.531)
        assert idle['kind'] == Kind.NORMAL and idle['status'] == 1
        turn.counter = idle['status'] & 3
        turn._idle(idle['audio_start'])
        turn.keyed()
        due = idle['audio_start']+n(1.25)
    if bad == 'queued':
        queue.on_host_data(b'FS Y\r')
    answer = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
                  and h.get('word') == 'V27' and not h['provisional']
                  and h.get('responds_to') == counter.stream_sample)
    obs = read_word(audio, answer['onset_sample'], answer['cfo_hz'])
    assert obs.word == 'V27'
    if bad == 'weak':
        obs = replace(obs, weak=True)
    elif bad == 'phase':
        obs = replace(obs, stream_sample=obs.stream_sample+n(.15))
    turn.observe(RegisteredObservation(obs, Registered.NEW,
                 responds_to=None if bad == 'unassociated' else counter.stream_sample),
                 now=idle['audio_end'] if held else obs.stream_sample+n(.245))
    proposal = turn.decide(due-turn.lead)
    assert queue.tx_acked_bytes == 0
    if bad is None:
        assert (proposal.kind, proposal.value, proposal.header, proposal.state) == (
            Kind.SHORT, 13, 'A', State.ISS_LADDER)
        assert proposal.stream_sample == due
        turn.keyed()
        assert turn.state == State.ISS_LADDER and turn.close_context is None
        # Class B / rows 3/46, o0802 1716.160-1723.666: silence
        # spends each A/B rung even for an empty BODY-configured sender.
        for k, (value, header) in enumerate([(13, 'B'), (49, 'A'), (49, 'B'), (53, 'A')], 1):
            at = due+k*n(1.25)
            turn.silence(at-turn.lead, answer_due=at)
            next_packet = turn.decide(at-turn.lead)
            assert next_packet is not None and (next_packet.kind, next_packet.value, next_packet.header) == (Kind.SHORT, value, header)
            assert next_packet.stream_sample == at
            turn.keyed()
        assert queue.tx_acked_bytes == 0 and turn.close_context is None
    else:
        assert proposal is None or proposal.kind != Kind.WORD or proposal.word != 'V27'
        assert turn.state != State.IRS_ANSWER
