# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""K4GRID: a U27 that accepts an announcing short owns the announced phase.

K4MSU-80 12-18 06:05Z: K4MSU's U27 at 58.459 took our v60/A at 57.534 and
adopted 58.784 as our first SL3 long. The driver's late read only kept
request heads, keyed v60/B at 58.784, read the U27 behind that key and
started the longs at 60.034, one short slot off the receiver's raster.

K4MSU-40 12-18 16:00Z shows the stock sender's side of a lost first long
slot: v49/B went at 89.108, 90.358 and 91.609 while our U27 held the long
raster of v49/A, and the long came at 92.859, on that raster."""

from functools import cache
import json

import pytest

from hfmodem.shrike.p4observation import Observation, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, P4Receiver, Registered, Role
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4turn import FS, machine


RECORD = 'onair-20261218T060525846381Z-b4200d64-9a45-4140-bd69-094c41230ae9'
CAPTURE = OPERATOR_DATA / 'captures' / RECORD
V60_A, U27_ONSET, EARLY_END = 2761617, 2806027, 2816817
V60_B = FIRST_LONG = V60_A + round(1.25*FS)
DECISION, ADMISSION = 2817825, 2818701
READ_START, READ_DONE = 2818264, 2818528     # 30.1 ms capture lag, 5.5 ms read
LATE_U27 = 2859704
SOURCE = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 69909483\r; K4MSU DE W9SSJ (EN63BC)\rNEXT'


@cache
def recording():
    return json.loads(require_input(CAPTURE / 'p4-probe.json').read_text()), arms.tape(CAPTURE)


def rung_receiver():
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=-.36324)
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, V60_A, .757))
    rx.clock = Clock(Expect.WORD, V60_A + round(.925*FS), .035, 1.25, -.36324)
    return rx


def test_recorded_u27_is_the_flown_accept_of_v60_a():
    probe, _ = recording()
    u27, = [h for h in probe['heard'] if h['word'] == 'U27' and h['onset_sample'] == U27_ONSET]
    assert (u27['responds_to'], u27['received_at_sample']) == (V60_A, LATE_U27)
    keys = [e for e in probe['link_events'] if e['event'] == 'Keyed'
            and V60_A <= e['at'] <= FIRST_LONG + round(1.25*FS)]
    assert [(e['at'], e['kind'], e['value'], e['header']) for e in keys] == [
        (V60_A, 'short', 60, 'A'), (V60_B, 'short', 60, 'B'),
        (FIRST_LONG + round(1.25*FS), 'long', None, 'new')]
    decision, = [e for e in probe['link_events'] if e['event'] == 'Decision'
                 and e['scheduled_at'] == V60_B]
    assert (decision['decision_at'], decision['admission_at'], decision['capture_end_sample'],
            decision['registrations']) == (DECISION, ADMISSION, EARLY_END, 0)
    assert 'read_request_head' in decision['work_ms'] and 'read_partial' not in decision['work_ms']


def test_late_head_read_keeps_the_announcing_rungs_u27():
    _, audio = recording()
    origin = U27_ONSET - FS//2
    head = rung_receiver().read_request_head(audio[origin:EARLY_END], origin, deadline=EARLY_END)
    assert head == []
    reg, = rung_receiver().read_request_head(audio[origin:EARLY_END], origin,
                                             deadline=EARLY_END, announcing=True)
    obs = reg.observation
    assert (obs.word, obs.provisional, obs.weak) == ('U27', True, False)
    assert abs(obs.stream_sample - U27_ONSET) < FS//100
    assert reg.responds_to == V60_A


def announced_rung(**kwargs):
    turn, arq = machine(data='long', long_level=3, breakin='stock', answer_offset=.925,
                        long_answer_offset=3.425, prekey_lead=.079, **kwargs)
    arq.on_host_data(SOURCE)
    turn._opening = False
    turn.ladder = turn._turn_values = (13, 60)
    turn._heard = 'X27'
    turn._turn_body = Proposal(Kind.BODY, V60_A - round(2.5*FS), status=0x40, state=State.IRS_BREAKIN)
    turn._short(V60_A, 1)
    turn.keyed()
    return turn


def u27(at, answers, *, provisional=False):
    obs = Observation(Kind.WORD, FS, 0, at, at, .24, -3.51, .34, word='U27', score=.992,
                      placed=True, provisional=provisional)
    return RegisteredObservation(obs, Registered.NEW, responds_to=answers)


@pytest.mark.parametrize('in_budget', [True, False])
def test_armed_rung_copy_yields_the_announced_long_only_within_admission(in_budget):
    turn = announced_rung()
    fallback = turn.arm(V60_B, now=READ_START)
    assert (fallback.kind, fallback.value, fallback.header, fallback.stream_sample) == (
        Kind.SHORT, 60, 'B', V60_B)
    published = turn.replace(V60_B, [(u27(U27_ONSET, V60_A, provisional=True), READ_DONE)],
                             now=READ_DONE, publishable=lambda: in_budget)
    if in_budget:
        assert (published.kind, published.level, published.status, published.stream_sample) == (
            Kind.LONG, 3, 0x62, FIRST_LONG)
        assert published.payload == SOURCE[:69]
    else:
        assert published is fallback


def test_u27_read_behind_the_next_copy_keeps_the_answered_copys_phase():
    turn = announced_rung()
    turn._repeat()
    assert (turn._next.value, turn._next.header, turn._next.stream_sample) == (60, 'B', V60_B)
    turn.keyed()
    turn.observe(u27(U27_ONSET, V60_A), now=LATE_U27)
    assert turn._next is None or turn._next.kind == Kind.SHORT
    # The receiver adopted V60_A + 1.25 + 3.75 n; the rung goes on until a
    # U27 answers its latest copy, which on that raster is the copy at +3.75.
    copies = [V60_B]
    for _ in range(2):
        due = copies[-1] + round(1.25*FS)
        turn.silence(due - turn.lead, answer_due=due)
        p = turn.decide(due - turn.lead)
        assert (p.kind, p.value, p.stream_sample) == (Kind.SHORT, 60, due)
        turn.keyed()
        copies.append(due)
    held = V60_A + round((1.25 + 3.425)*FS)
    assert held == copies[-1] + round(.925*FS)
    turn.observe(u27(held, copies[-1]), now=held + 11712)
    p = turn.decide(held + 11712)
    assert (p.kind, p.level, p.stream_sample) == (Kind.LONG, 3, FIRST_LONG + round(3.75*FS))
    assert turn.outbox.arq.tx_acked_bytes == 0


# K4MSU-40 12-18 16:00Z, receiver side (transcript times on the same clock).
V49_A, OUR_U27 = 4217251, 4261651
LONG_AT = V49_A + round(5.0*FS)


def v49(at, header):
    obs = Observation(Kind.SHORT, FS, 0, at, at, .757, 3.94, .41, value=49, header=header,
                      placed=True)
    return RegisteredObservation(obs, Registered.NEW)


def test_receiver_holds_the_announced_raster_through_the_senders_b_copies():
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    turn.observe(v49(V49_A, 'A'), now=V49_A + round(.84*FS))
    p = turn.decide(V49_A + round(.846*FS))
    assert (p.word, p.stream_sample) == ('U27', OUR_U27)
    turn.keyed()
    # Rows 35b/37: no word in the short slots of the sender's B copies.
    for copy in (1, 2):
        b = V49_A + round(copy*1.25*FS)
        turn.observe(v49(b, 'B'), now=b + round(.84*FS))
        assert turn.decide(b + round(.925*FS) - turn.lead) is None, copy
    b = V49_A + round(3*1.25*FS)
    turn.observe(v49(b, 'B'), now=b + round(.84*FS))
    due = b + round(.925*FS)
    assert due == V49_A + round((1.25 + 3.425)*FS)
    turn.silence(due - turn.lead, answer_due=due)
    held = turn.decide(due - turn.lead)
    assert (held.word, held.stream_sample) == ('U27', due)
    assert LONG_AT == due + round(.325*FS)
    assert queue.tx_acked_bytes == 0
