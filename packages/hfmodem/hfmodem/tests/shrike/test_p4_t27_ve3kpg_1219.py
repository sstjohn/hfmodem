# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-19 00:13Z replayed through the driver: the opening's T27 run
and the normal 0x43 that the short run before it had already counted."""

from functools import cache

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4hold import BreakinHold
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arm
from hfmodem.tests.shrike.test_p4_link_0927 import FS

CAPTURE = 'onair-20261219T001348783902Z-1b856da8-9ac0-4fd4-8a6f-2d4c4d3fd64c'


@cache
def keyed():
    arm.CAPTURES.setdefault('ve3kpg-1219', CAPTURE)
    probe = arm.replay('ve3kpg-1219', until=76.)
    return [(round(e['at'] / FS, 3), e.get('word') or e.get('value') or e['kind'], e)
            for e in probe.link_events if e['event'] == 'Keyed']


def test_opening_t27_run_repeats_v7_until_x27_then_v38_through_the_z27_run():
    # Stock callee: T27 to every v7 until X27 8.45 s after the first (here
    # the probe at 10.058), then Z27 to v38 until its Y27 (every flight
    # 12-13..12-18, K4MSU-40 12-18 16:00Z among them).
    opening = [(at, what) for at, what, _ in keyed() if at < 30]
    assert opening == [(11.308, 7), (12.558, 7), (13.808, 7), (15.058, 7), (16.308, 7),
                       (17.558, 7), (18.808, 38), (20.058, 38), (21.308, 38), (22.558, 38),
                       (23.808, 38), (25.058, 38), (26.308, 38), (27.558, 38), (28.808, 38)]


def test_normal_after_a_taken_v11_is_taken_at_the_counter_v11_carried():
    # v8 c2 and v11 c3 follow our c0 body ACK; the 72.863 normal is 0x43,
    # CRC-valid. Refused on its counter, it drew T27 repeat requests and
    # VE3KPG keyed B over twenty times.
    tail = [(at, what, e.get('purpose'), e.get('ack_identity')) for at, what, e in keyed()
            if 71 < at < 76]
    assert [row[:3] for row in tail[:2]] == [(71.283, 'V27', None), (72.533, 'T27', None)]
    taken = tail[2]
    assert taken[0] == 73.783 and taken[2] != 'repeat-request'
    assert taken[3][0] == 0x43


def short(value):
    return Observation(Kind.SHORT, FS, 0, 0, 0, .8, 0., .8, value=value)


def normal(status):
    data = b'\x1e' * 40
    return p4frame.decode_field(p4frame.encode_field(data, p4frame.Status.from_byte(status)),
                                data_bytes=40)


def test_hold_admits_the_counter_the_last_short_carried():
    hold = BreakinHold(FS)
    hold.acked_counter = 0
    assert not hold.status_ok(normal(0x43), combined=False)
    hold.peer(short(11))
    hold._select('normal')
    assert hold.status_ok(normal(0x43), combined=False)
    assert not hold.status_ok(normal(0x42), combined=False)
    hold.peer(short(8))
    assert not hold.status_ok(normal(0x43), combined=False)
    assert hold.status_ok(normal(0x42), combined=False)
