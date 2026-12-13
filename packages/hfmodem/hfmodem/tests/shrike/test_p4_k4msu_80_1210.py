# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 80 m 12-10 01:50Z: after the "U >" prompt (c0 chirps from 266.015)
the gateway offered the turn in chirps c1 0x41 at 277.253 and c2 0x42 at
281.015, then robust longs c3 0x43 from 299.763 and c0 0x40 chirps from
329.765. Live, c1 went unread: the sweep placed it 12 ms early, and its
header was given up at 3.3075 s, before the +15 ms phase that reads it had
audio. c2 drew our request at +3.425 s; c3, after four unanswered requests,
drew V27 five times, and the 0x40 chirps X27. We never sent the SID."""

import pytest

from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.shrike.p4turn import ANSWER_S, LONG_ANSWER_S, State
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.evidence import OPERATOR_DATA
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack

CAPTURE = OPERATOR_DATA / 'captures' / flights.CAPTURES['k4msu-80-1210']
CFO = 3.978868422931431
C1 = 13308327
CYCLE = round(3.75 * FS)
PROMPT = round(266.015 * FS)


@pytest.fixture(scope='module')
def offer_c1():
    origin = C1 - 2 * FS
    return tape(CAPTURE)[origin:C1 + 4 * FS], origin


def test_the_unread_c1_offer_is_read_at_a_later_sweep_phase(offer_c1):
    audio, origin = offer_c1
    rx = P4Receiver(FS, admitted=True, chirp=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, C1, .33, 3.75, CFO)
    rx.expected = True

    def heard_to(s):
        return audio[:C1 + round(s * FS) - origin]

    head = rx.read_partial(heard_to(.81), origin, deadline=C1 + round(.81 * FS))
    onset = head[-1].observation.stream_sample
    assert head[-1].observation.kind == Kind.CHIRP and abs(onset - 13308158) < FS // 1000
    assert rx.read_chirp(heard_to(3.3075), origin, onset=onset) is None
    records = rx.read_chirp(heard_to(3.33), origin, onset=onset)
    frame = records[-1].observation.frame
    assert (frame.status.byte, frame.data.strip(b'\x1e')) == (0x41, b'')


def offers(statuses):
    m, _ = machine(role='irs', data='long', breakin='stock',
                   answer_offset=ANSWER_S, long_answer_offset=LONG_ANSWER_S)
    m.managed_application = True
    keyed = []
    for k, status in enumerate(statuses):
        at = PROMPT + k * CYCLE
        proposal = propose_ack(m, ack_frame(at, b'', status, kind=Kind.CHIRP))
        assert proposal is not None and proposal.stream_sample == at + round(LONG_ANSWER_S * FS)
        assert m.can_key(proposal), (k, proposal)
        m.keyed()
        keyed.append(proposal.status if proposal.kind == Kind.BODY else proposal.word)
    return m, keyed


def test_every_offer_draws_the_request_however_many_went_unanswered():
    m, keyed = offers([0x00] * 3 + [0x41] + [0x42] * 4 + [0x43] * 3 + [0x40] * 4)
    # Each copy of the c0 chirp draws the word not keyed last (mon 4064.474
    # X27, 4068.219 V27 to one chirp).
    assert keyed[:3] == ['X27', 'V27', 'X27']
    assert keyed[3:] == [0x40] * 12
    assert m.state == State.IRS_BREAKIN and m.peer_watch.attempts >= 4
