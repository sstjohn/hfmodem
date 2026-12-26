# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive timing on the 2026-12-12 40 m WS8EOC flights.

14:33Z: the gateway announced an SL2 long with v58/B at 79.107 and sent
longs from 80.357 on a 3.75 s raster; none read. One silent slot at 95.357
held its read past the decision, the key rolled 1.25 s to 100.032, and the
receiver then expected the gateway at our key + 0.325, so four answers fell
inside its longs. A receiver answers an unread long at onset + 3.425 with the
word it last keyed and keeps the long raster."""

from functools import cache
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike.p4hold import BreakinHold, Copy
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import Kind
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_flights_1211 import keyed
from hfmodem.tests.shrike.test_p4_grant_flights_1212 import Spans
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import FS

CAPTURES = {
    'ws8eoc-40-1212-1433': 'onair-20261212T143350491646Z-6bd0d5cc-e348-40cb-b7ae-517fc5cb1237',
}
ANNOUNCE, FIRST_LONG = 79.107, 80.357
LONGS = [FIRST_LONG + 3.75 * k for k in range(11)]


def n(seconds):
    return round(seconds * FS)


def test_a_rolled_key_keeps_the_long_raster_of_unread_longs():
    receiver = P4Receiver(FS, admitted=True)
    receiver.observations.append(Observation(
        Kind.SHORT, FS, 0, 0, n(ANNOUNCE), .7, 0., .73, header='B', value=58))
    receiver.clock = Clock(Expect.PACKET, n(95.357), .330, 3.75, 0.)
    receiver.note_emission(Emission(Kind.WORD, Role.IRS, n(100.032), .2))
    assert receiver.clock.next_due == n(102.857)
    assert receiver.clock.cycle_s == 3.75


def test_a_key_on_time_keeps_the_next_long_of_the_raster():
    receiver = P4Receiver(FS, admitted=True)
    receiver.observations.append(Observation(
        Kind.SHORT, FS, 0, 0, n(ANNOUNCE), .7, 0., .73, header='B', value=58))
    receiver.clock = Clock(Expect.PACKET, n(95.357), .330, 3.75, 0.)
    receiver.note_emission(Emission(Kind.WORD, Role.IRS, n(98.782), .2))
    assert receiver.clock.next_due == n(99.107)


def test_a_decoded_short_after_the_longs_sets_the_short_raster_again():
    receiver = P4Receiver(FS, admitted=True)
    receiver.observations.append(Observation(
        Kind.SHORT, FS, 0, 0, n(121.607), .7, 0., .73, header='A', value=13))
    receiver.clock = Clock(Expect.PACKET, n(121.607), .330, 3.75, 0.)
    receiver.note_emission(Emission(Kind.WORD, Role.IRS, n(122.532), .2))
    assert receiver.clock.next_due == n(122.857)


def held_normal():
    hold = BreakinHold(FS)
    hold._select('normal')
    hold.members = [Copy(0, 0, 0., 1., np.ones(64))]
    hold._decode_normal = lambda scores, *, iterations: None
    hold._normal_crc_valid = False
    return hold


def test_a_refine_behind_the_key_leaves_the_decode_budget_to_in_time_runs():
    # WS8EOC-40 12-12 14:28Z: refines cost 8-12 ms behind our key, in-time
    # decodes 3.4-4.2 ms; their p95 left a normal 4-5 ms against 9-12.
    hold = held_normal()
    hold.refine(deadline=hold.now() + 1)
    assert hold.quick_decode_times == hold.decode_times == []
    hold._normal_results.clear()
    hold._normal_decode(hold.now() + 1)
    assert len(hold.quick_decode_times) == len(hold.decode_times) == 1


def test_a_normal_follows_only_a_decoded_normal():
    receiver = P4Receiver(FS, admitted=True)
    assert not receiver._normal_follows()
    receiver.observations.append(Observation(
        Kind.NORMAL, FS, 0, 0, n(18.511), .805, 0., .88, frame=object()))
    receiver.observations.append(Observation(
        Kind.NORMAL, FS, 0, 0, n(19.762), .805, 0., .43))
    assert receiver._normal_follows()
    receiver.observations.append(Observation(
        Kind.SHORT, FS, 0, 0, n(21.011), .7, 0., .7, value=13, frame=object()))
    assert not receiver._normal_follows()


@cache
def ws8eoc_1433(as_flown, seconds=126):
    # Reads as slow as the flight's from the first long on (48 ms a window).
    name = 'ws8eoc-40-1212-1433'
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    sf8 = P4Receiver._sf8_long

    def unread(receiver, *args, **kwargs):
        # The flight heard and placed each of these longs, and read none
        # before the 0x40 at 121.607. A replay that reads the copy at 87.857
        # asks for the turn at 91.282, where the flight keyed U27.
        if not (as_flown and any(abs(receiver.clock.next_due - n(at)) < n(.02) for at in LONGS)):
            return sf8(receiver, *args, **kwargs)
        jobs = dict(receiver._long_jobs)
        with patch.object(receiver, '_advance_long', lambda job: None):
            placed = sf8(receiver, *args, **kwargs)
        receiver._long_jobs = jobs
        return placed

    with patch.dict(flights.CAPTURES, CAPTURES), patch.dict(owed.FLIGHTS, {name: seconds}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}), \
            patch.object(P4Receiver, '_sf8_long', unread):
        return owed.replay(name, Spans((80.3, seconds, 48)))


@pytest.mark.slow
def test_ws8eoc_1433_the_long_behind_our_answer_word_is_read_in_its_slot():
    # Its SF8 preparation failed on air: the pre-roll held our U27's tail.
    decision = next(e for e in ws8eoc_1433(False, 92).link_events
                    if e['event'] == 'Decision' and e['at'] == pytest.approx(n(84.107), abs=n(.02)))
    assert decision['reason'] != 'body unread at decision'


@pytest.mark.slow
def test_ws8eoc_1433_unread_longs_are_answered_on_their_raster():
    probe = ws8eoc_1433(True)
    answers = [(s, e) for s, e in keyed(probe) if FIRST_LONG < s < 121.5]
    assert [s for s, _ in answers] == pytest.approx([at + 3.425 for at in LONGS], abs=.002)
    assert all(e['kind'] == Kind.WORD for _, e in answers)
    assert not [s for s, _ in answers for at in LONGS if at < s < at + 3.28]
