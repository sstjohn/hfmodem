# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 40 m 12-12 19:35Z: header A starts a packet's copies, B repeats it.

The gateway sent c1 on A at 12.262 and repeated it on B to 18.512, c2 on A at
19.762 with repeats from 21.012, c3 on A at 24.762, and c0 on A at 26.012 with
its repeat at 27.264. The hold kept undecoded c1 repeats in the sum with c2
and c3's copy in the sum with c0; the c2 sum failed CRC at 21.012 and the
copy that decodes alone did not fit beside it in the slot."""

from functools import cache

import numpy as np

from hfmodem.shrike import p4short
from hfmodem.shrike.p4hold import BreakinHold
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_normal_budget_0929 import fields

FS = 48000
CAPTURE = (OPERATOR_DATA / 'captures'
           / 'onair-20261212T193500614801Z-e237c339-b862-419b-a130-05f9fd574dd7')
# Predicted onset and tracked carrier of each copy as the flight's receiver had them.
COPIES = {
    17.262: (828579, -3.296), 18.512: (888579, -3.296), 19.762: (948579, -3.296),
    21.012: (1008579, -3.296), 24.762: (1188569, -3.396), 26.012: (1248569, -3.396),
    27.264: (1308569, -3.396),
}
QUICK, FULL = .004, .032
ALLOWANCE = .040


@cache
def audio():
    require_input(CAPTURE / 'stream.json')
    return tape(CAPTURE)


def costed(monkeypatch, hold, quick=QUICK, full=FULL):
    clock = [0.]
    hold.now = lambda: clock[0]
    hold.quick_decode_times, hold.decode_times = [quick], [full]
    decode = p4short.decode_scores

    def charged(scores, *, iterations=8):
        clock[0] += quick if iterations == 1 else full*iterations/8
        return decode(scores, iterations=iterations)

    monkeypatch.setattr(p4short, 'decode_scores', charged)
    return clock


def fly(monkeypatch, onsets):
    """Read the copies in turn as the receiver does, with a full decode
    costing 32 ms against a 40 ms answer allowance; returns the frame each
    copy yielded in its slot and the hold's member onsets after it."""
    rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=-3.3)
    rx.enable_hold()
    rx.acked_counter = 1
    rx._normal_costs = {width: [1.] for width in rx._normal_costs}
    clock = costed(monkeypatch, rx.hold)
    rx.normal_deadline = lambda onset: clock[0]+ALLOWANCE
    read = {}
    for at in onsets:
        predicted, cfo = COPIES[at]
        rx.peer_onset = predicted-round(1.25*FS)
        rx.clock = Clock(Expect.PACKET, predicted, .330, 1.25, cfo)
        start = predicted-round(.05*FS)
        obs = rx._normal(audio()[start:predicted+round(.846*FS)], start)
        assert obs is not None
        read[at] = (obs.frame, [round(m.onset/FS, 3) for m in rx.hold.members])
    return read


def test_c2_reads_in_its_slot_from_its_own_copies(monkeypatch):
    read = fly(monkeypatch, [17.262, 18.512, 19.762, 21.012])
    assert read[19.762][1] == [19.762]
    frame, members = read[21.012]
    assert frame is not None and frame.status.byte == 0x82
    assert bytes(frame.data).startswith(b'\x01\x01\x01ivers')
    assert set(members) <= {19.762, 21.012}


def test_c0_is_never_summed_with_c3(monkeypatch):
    read = fly(monkeypatch, [24.762, 26.012, 27.264])
    assert read[26.012][1] == [26.012]
    frame, members = read[27.264]
    assert frame is not None and frame.status.byte == 0x00
    assert bytes(frame.data).startswith(b'B2FWIHJM$]')
    assert 24.762 not in members


def test_a_first_copy_restarts_the_sum_with_nothing_decoded():
    hold = BreakinHold(FS)
    _, scores = fields()
    hold.normal(FS, 0, 0., .7, -scores, None)
    hold.normal(FS+60000, 0, 0., .7, -scores, None)
    assert hold.frame is None and len(hold.members) == 2
    hold.normal(FS+120000, 0, 0., .7, scores*.1, None, first=True)
    assert [m.onset for m in hold.members] == [FS+120000]
    assert any(e.get('reason') == 'first copy' for e in hold.events)


def test_a_repeat_keeps_the_copies_since_its_first():
    hold = BreakinHold(FS)
    rng = np.random.default_rng(1912)
    for k, first in enumerate((False, True, False, False)):
        hold.normal(FS+60000*k, 0, 0., .7, rng.normal(0., 1., 1056), None, first=first)
    assert [m.onset for m in hold.members] == [FS+60000, FS+120000, FS+180000]


def test_a_copy_that_decodes_alone_keeps_the_allowance_from_a_poisoned_sum(monkeypatch):
    # A new packet whose header reads B joins an undecoded copy of the last.
    hold = BreakinHold(FS)
    frame, scores = fields()
    _, other = fields(status=0)
    flipped = np.random.default_rng(1935).random(other.size) < .3
    hold.normal(FS, 0, 0., .7, 1.5*np.where(flipped, -other, other), None)
    assert hold.frame is None
    clock = costed(monkeypatch, hold, quick=.008)
    assert hold.normal(FS+60000, 0, 0., .7, scores, None, deadline=ALLOWANCE) == frame
    assert clock[0] <= ALLOWANCE
    assert [m.onset for m in hold.members] == [FS+60000]
