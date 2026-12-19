# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""GRIDLOSS: a clean V27 run hands a requester the turn on the run's raster.

WS8EOC-80 12-18 16:45Z: the gateway's counter at 66.611 drew our data body
at 67.536; it went unread, and our empty 0x40 requests followed on our own
raster (phase .036). From 81.560 the gateway stood a V27 run on a raster of
its own (81.560, 82.810, X27 at 107.810, 21 cycles on), the receiver's side of
rows 26/46 awaiting v13 at V27 + .325. Neither V27 sat in an answer slot of
ours, so we kept keying 0.8 s bodies at .036-.834 over every word of the run
(.310-.555) until the operator closed."""

from dataclasses import replace
from functools import cache
import json

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_oneside_1217 import requested
from hfmodem.tests.shrike.test_p4turn import body, word

RECORD = 'onair-20261218T164550819202Z-a9c8baed-d290-4b93-9dd0-4c9334a893c2'
CAPTURE = OPERATOR_DATA / 'captures' / RECORD
REQUEST, COUNTER, DATA_BODY = 3152934, 3197317, 3241717
LAST_REQUEST, NEXT_KEY = 3841717, 4021717
V27_A, V27_B, CLOSING_X27 = 3914909, 3974902, 5174892
READ_A, READ_B = 3961547, 4014955


@cache
def recording():
    return json.loads(require_input(CAPTURE / 'p4-probe.json').read_text()), arms.tape(CAPTURE)


def test_recorded_v27_run_stands_off_our_answer_raster_and_under_our_keys():
    probe, audio = recording()
    run = [read_word(audio, at, -5.7) for at in (V27_A, V27_B)]
    assert [o.word for o in run] == ['V27', 'V27']
    assert abs(V27_B - V27_A - n(1.25)) < n(.001)
    assert read_word(audio, CLOSING_X27, -.3).word == 'X27'
    assert abs((CLOSING_X27 - V27_B + n(.625)) % n(1.25) - n(.625)) < n(.005)
    keys = [e['audio_start'] for e in probe['emissions'] if e['audio_start'] > REQUEST]
    assert keys[:2] == [DATA_BODY, DATA_BODY + n(1.25)] and LAST_REQUEST in keys
    # Our request raster answers at key + .925, .6 s off the run.
    assert abs((V27_A - LAST_REQUEST - n(.925)) % n(1.25) - n(.6)) < n(.01)
    # Every key from NEXT_KEY covers the run's word slot (.275-.520 after the key).
    covered = [k for k in keys if k >= NEXT_KEY]
    assert len(covered) == 19
    for k in covered:
        slot = V27_B + ((k - V27_B) // n(1.25) + 1) * n(1.25)
        assert k < slot and slot + n(.245) < k + n(.798)


def unanswered_counter_requests():
    turn, queue = requested(REQUEST, b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;')
    counter = body(COUNTER, b'\x1e'*31, status=0).observation
    turn.observe(RegisteredObservation(counter, Registered.ENRICHED, responds_to=REQUEST),
                 now=COUNTER + n(.85))
    data = turn.decide(DATA_BODY - turn.lead)
    assert (data.kind, data.stream_sample, data.state) == (Kind.BODY, DATA_BODY, State.IRS_BREAKIN)
    assert data.payload
    turn.keyed()
    due = DATA_BODY
    while due < LAST_REQUEST:
        due += n(1.25)
        turn.silence(due - turn.lead, answer_due=due)
        p = turn.decide(due - turn.lead)
        assert (p.kind, p.status, p.state, p.stream_sample) == (
            Kind.BODY, 0x40, State.IRS_BREAKIN, due)
        turn.keyed()
    assert due == LAST_REQUEST
    return turn, queue


def v27(at, *, unexpected=False):
    reg = word('V27', at, extent=.245, responds_to=None)
    return replace(reg, observation=replace(reg.observation, unexpected=unexpected))


def test_v27_run_off_our_raster_grants_v13_on_the_run():
    turn, queue = unanswered_counter_requests()
    turn.observe(v27(V27_A), now=READ_A)
    # The live receiver flagged the second word unexpected: off our slots.
    turn.observe(v27(V27_B, unexpected=True), now=READ_B)
    p = turn.decide(READ_B)
    assert turn.state != State.IRS_BREAKIN
    # Row 26: v13/A at V27 + .325, on the run's raster (rule 1).
    assert (p.kind, p.value, p.header) == (Kind.SHORT, 13, 'A')
    assert (p.stream_sample - V27_B - n(.325)) % n(1.25) == 0
    assert p.stream_sample >= READ_B + turn.lead
    assert queue.tx_acked_bytes == 0


def test_one_v27_off_our_raster_moves_the_request_to_its_sender_slot():
    turn, _ = unanswered_counter_requests()
    now = V27_A + n(.28)
    turn.observe(v27(V27_A), now=now)
    due = V27_A + n(.325 + 1.25)
    turn.silence(due - turn.lead, answer_due=due)
    p = turn.decide(due - turn.lead)
    assert turn.state == State.IRS_BREAKIN
    assert (p.kind, p.status, p.stream_sample) == (Kind.BODY, 0x40, due)
    # The run's next word, V27_A + 2.5, now follows the request's end.
    assert due + n(.798) < V27_A + n(2.5)
