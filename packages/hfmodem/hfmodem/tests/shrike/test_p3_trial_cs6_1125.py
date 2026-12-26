# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The first packet at the level our CS4 asked for is acknowledged, not toggled.

WS8EOC 80 m 2026-11-25 13:18Z (arm acdcf916). Our CS4 at :380 brought SL2 long
seq=1, status 0x01 (:397), the SID with bit 5 clear, and we answered it CS6 for
the short cycle (:408). The gateway repeated it unchanged (:451, :472) until our
break-in. The CS4 at :1735 brought SL4 long seq=1, 0x01 (:1751); our CS6 at
:1762 drew the same repeat (:1792), and the CS2 at :1797 moved it on. Each cost
about 7.5 s. Every other CS6 of the arm was taken, :746 among them, long to
short at SL1.

The scenes replay the recorded packets in order, as `test_p3_cs6_refusal_1121`
does, from the clean run that keyed each CS4: three packets, as flown.
"""
from hfmodem.shrike import arq
from hfmodem.tests.shrike.test_p3_cs6_refusal_1121 import (
    P3, answers, flown, recorded, replay)

ARM = '20261125T131838Z'
FLOWN_RUN = 3


def test_ws8eoc_1318_the_sl2_trial_is_acknowledged():
    rows = recorded(ARM, 325, 397)
    words, _, _ = replay(rows, speed_up_after=FLOWN_RUN)
    assert answers(words[:3]) == answers(flown(rows)) == ['ACK', 'ACK', 'CS4']
    assert words[3] == (397, 'ACK')


def test_ws8eoc_1318_the_sl4_trial_is_acknowledged():
    rows = recorded(ARM, 1684, 1751)
    words, _, _ = replay(rows, speed_up_after=FLOWN_RUN)
    assert answers(words[:3]) == answers(flown(rows)) == ['ACK', 'ACK', 'CS4']
    assert words[3] == (1751, 'ACK')


def test_ws8eoc_1318_bit_5_dropping_without_a_climb_still_asks_for_short():
    words, _, _ = replay(recorded(ARM, 716, 738))
    assert words == [(716, 'ACK'), (738, 'CS6')]
    assert flown(recorded(ARM, 716, 746)) == [(724, 'ACK'), (746, 'CS6')]


def test_the_packet_behind_the_trial_asks_for_short():
    _, fsm, io = replay(recorded(ARM, 325, 397), speed_up_after=FLOWN_RUN)
    n = len(io.controls)
    fsm.on_rx_packet(2, b'FF\r', 0x02, True, protocol=P3, cycle_long=True)
    assert io.controls[n:] == [arq.CS_CYCLE_TOG]


def test_the_same_level_after_cs4_is_acknowledged_before_the_short_cycle():
    """A new packet at the old level took our CS4 as an acknowledgement, but
    does not say whether the peer still holds the trial, and a trial settles
    on the acknowledgement alone. CS6 waits one packet; the climb request
    ends, as a failed one, with the third."""
    words, fsm, io = replay(recorded(ARM, 325, 380), speed_up_after=FLOWN_RUN)
    assert answers(words) == ['ACK', 'ACK', 'CS4']
    assert fsm._p3_climb_from == 1

    def answer(status):
        n = len(io.controls)
        fsm.on_rx_packet(1, b'FF\r', status, True, protocol=P3, cycle_long=True)
        for cs in io.controls[n:]:
            fsm.on_cs_emitted(cs)
        return io.controls[n:]

    assert answer(0x01) == [arq.CS_ACK]
    assert answer(0x02) == [arq.CS_CYCLE_TOG]
    assert fsm._p3_irs.wire_trial is None
    answer(0x03)
    assert fsm._p3_climb_from is None and fsm._p3_irs.request is None
    assert fsm._p3_cs4_failures == 1
