# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC-40 19:02Z: row 28's counter slot is never an ACK slot."""

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import Kind, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset, tape
from hfmodem.tests.shrike.test_p4_client_turn_1125 import client, hear_body
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word

CAPTURE = 'onair-20261213T190249505983Z-7aea3fde-7bc6-497f-a106-3ea0b7e82bc9'
NAME = 'ws8eoc-40-1213-1902'
LOGIN = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'
         b'PR: 07443146\r; WS8EOC DE W9SSJ (EN63BC)\r'
         b'FC EM 46039MIDI58V 575 428 0\rF> DD\r')


def n(seconds):
    return round(seconds * FS)


def normal(at):
    field = p4frame.encode_field(b'\x1e' * 40, p4frame.Status.from_byte(0x41))
    frame = p4frame.decode_field(field, data_bytes=40)
    return replace(body(at).observation, kind=Kind.NORMAL, duration_s=.840, frame=frame)


def counter():
    turn, queue, rx = client(answer_offset=.925)
    turn._next = Proposal(Kind.WORD, n(14.435), word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    turn._body(752973, 0x40, State.IRS_BREAKIN)
    request = turn.keyed()
    rx.note_emission(Emission(Kind.BODY, Role.ISS, request.stream_sample, .796,
                              packet_reply=True))
    hear_body(turn, rx, 797268, b'', 0)
    return turn, queue, rx


def own_spans(capture, recorded):
    keyed = [(e['audio_start'], e['audio_end']) for e in recorded['emissions']]
    sent = np.flatnonzero(tape(capture, 'submitted-tx.json'))
    runs = np.split(sent, np.flatnonzero(np.diff(sent) > FS//100) + 1)
    bursts = np.array([(run[0], run[-1] + 1) for run in runs if run.size])
    lags = {start - bursts[np.abs(bursts[:, 0] - start).argmin(), 0] for start, _ in keyed}
    assert lags == {1092, 2532}
    # Submitted TX precedes the key by its stream latency, plus the 30 ms
    # answer residual. Cover both placements without masking the peer gap.
    return keyed + [(int(start + min(lags)), int(end + max(lags))) for start, end in bursts]


@cache
def flown():
    capture = OPERATOR_DATA / 'captures' / CAPTURE
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    fields = [bytes.fromhex(e['payload']) for e in recorded['emissions'] if e.get('payload')]
    assert b''.join(b for i, b in enumerate(fields) if not i or b != fields[i-1]) == LOGIN

    def bounded(capture, lane='stream.json'):
        # Row 28: the corrected 17.535 body is the first divergence. The
        # taped 17.860 counter and 19.110 normals answer the old X27, not it.
        return tape(capture, lane)[:n(18.45)]

    options = {k: v for k, v in preset().items()
               if k in ('p4_breakin', 'p4_data', 'p4_answer_offset', 'p4_long_answer_offset')}
    with patch.dict(flights.CAPTURES, {NAME: CAPTURE}), \
            patch.object(flights, 'tape', bounded), \
            patch.object(flights, 'own_transmissions', own_spans):
        return flights.replay(NAME, queue=((15.55, LOGIN),), **options)


@pytest.mark.slow
def test_row28_ws8eoc_1902_keys_login_at_17535_without_acknowledging_the_counter():
    probe = flown()
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    replies = [e for e in keys if n(17.50) < e['at'] < n(17.57)]
    assert len(replies) == 1
    reply = replies[0]
    assert reply['kind'] == Kind.BODY and reply['status'] == 0
    assert reply['at'] / FS == pytest.approx(17.535, abs=.005)
    assert bytes.fromhex(reply['payload']) == LOGIN[:31]
    peer = next(h for h in probe.heard if h['kind'] == Kind.BODY and h.get('crc_ok')
                and abs(h['onset_sample'] - n(16.610)) < n(.005))
    assert reply['at'] == peer['onset_sample'] + n(.925)
    assert not [e for e in probe.link_events if e['event'] == 'Refused'
                and n(17.50) < e['at'] < n(17.57)]
    normals = [(9.760, 10.600), (11.010, 11.850), (12.260, 13.100),
               (13.510, 14.350), (14.762, 15.602)]
    for emission in probe.emissions:
        if emission['audio_start'] >= reply['at']:
            break
        assert all(emission['audio_end'] <= n(start) or emission['audio_start'] >= n(end)
                   for start, end in normals)


def test_row28_row30_a_refused_counter_answer_holds_the_request_never_x27_or_v27():
    turn, queue, _ = counter()
    due = 797268 + n(.925)
    proposal = turn.decide(due - turn.lead)
    assert proposal.kind == Kind.BODY and proposal.payload
    turn.refused('peer protected span', now=due - turn.lead)
    held = turn.hold_slot(due)
    # Rows 28/30: X27 at 17.535 took WS8EOC's fill body (row 13)
    # and made it send normals over our login. A lost data slot asks again.
    assert (held.kind, held.status, held.payload) == (Kind.BODY, 0x40, b'')
    assert held.stream_sample == due
    assert held.word is None and queue.tx_acked_bytes == 0


def test_row28_row30_a_missed_counter_slot_requires_a_fresh_counter_to_send_data():
    turn, queue, _ = counter()
    onset, due = 797268, 797268 + n(.925)
    turn._defer(onset, turn.pending[onset], due)
    following = turn.decide(due + n(1.25) - turn.lead)
    assert (following.kind, following.status, following.payload, following.state) == (
        Kind.BODY, 0x40, b'', State.IRS_BREAKIN)
    assert following.stream_sample == due + n(1.25)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('continuation', ['normal', 'body', 'head_after_word'])
@pytest.mark.parametrize('current', [True, False])
def test_row28_a_deferred_counter_expires_when_the_peer_sends_again(continuation, current):
    turn, queue, rx = counter()
    onset, due = 797268, 797268 + n(.925)
    turn._defer(onset, turn.pending[onset], due)
    if continuation == 'normal':
        later = normal(n(19.110))
    elif continuation == 'body':
        later = body(onset + n(1.25), b'', 0).observation
    else:
        turn.slot_held(Proposal(Kind.WORD, due, word='X27', state=State.IRS_BREAKIN))
        later = word('Y27', onset + n(1.25), extent=.8).observation
    registered = rx.register(later)
    if not current:
        registered = replace(registered, response_generation=-1)
    turn.observe(registered, now=later.stream_sample + n(.81))
    assert turn._deferred is None
    following = turn.decide(later.stream_sample + n(.925) - turn.lead)
    assert following is None or following.kind != Kind.BODY or not following.payload
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('offset', [0., .325, .700])
@pytest.mark.parametrize('rejected', [None, 'generation', 'weak', 'unexpected'])
def test_rule1_a_decoded_peer_normal_protects_its_actual_extent_without_a_watch(offset, rejected):
    turn, _, rx = counter()
    # WS8EOC 19.110 c1/0x41 fill normal, independently CRC-checked on
    # witness RX: the flown 18.785 body ran across it by 0.325 s.
    peer = normal(n(19.110))
    if rejected in ('weak', 'unexpected'):
        peer = replace(peer, **{rejected: True})
    registered = rx.register(peer)
    if rejected == 'generation':
        registered = replace(registered, response_generation=-1)
    turn.observe(registered, now=n(19.960))
    proposal = Proposal(Kind.BODY, n(19.110 - offset), payload=b'login',
                        state=State.ISS_DATA_ACK)
    assert not turn.peer_span_fits(proposal, n(.796), n(.100))
    assert turn.peer_span_fits(replace(proposal, stream_sample=n(20.035)), n(.796), n(.100))


@pytest.mark.slow
def test_row15_the_recorded_t27_takes_login_and_advances_to_its_next_bytes():
    # This suffix retains the flown 35.035 body; the earlier corrected
    # counter answer cannot establish the gateway's counterfactual ACK.
    audio = tape(OPERATOR_DATA / 'captures' / CAPTURE)
    turn, queue = machine(role='irs', data='body', breakin='stock', answer_offset=.925,
                          prekey_lead=.025)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    queue.on_host_data(LOGIN)
    turn._data(n(35.03475), State.ISS_DATA_ACK, Kind.BODY)
    first = turn.keyed()
    rx.note_emission(Emission(Kind.BODY, Role.ISS, first.stream_sample, .796))
    rx.clock = Clock(Expect.WORD, n(35.95975), .925, 1.25, 0.)
    records = rx.read_window(audio[n(35.85):n(36.36)], n(35.85), whole=True, reacquire=False)
    ack = next(r for r in records if r.observation.word == 'T27'
               and not r.observation.provisional)
    turn.observe(ack, now=n(36.205))
    following = turn.decide(n(36.28475) - turn.lead)
    assert queue.tx_acked_bytes == 31
    # Class B, row 15 / rule 4: taped T27 to a short-class packet draws the
    # next short form up (k0003 1486.810 -> 1488.061, S2 4.362 -> 5.610), so
    # the login continues in S1 88.680's SL6 short above row 13's SL5;
    # VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the long.
    assert (following.kind, following.level) == (Kind.NORMAL, 6)
    assert following.stream_sample == first.stream_sample + n(1.25)
    assert following.status & 3 == 1
    assert following.payload == LOGIN[31:31 + len(following.payload)]
    assert following.payload.startswith(b'PR: 07443146\r')
