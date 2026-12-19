# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU-80 12-19 02:13Z: a late CRC of the trial packet, then CS1 for good.

CS2 on seq=3, CS4 twice on seq=0, and the SL2 seq=1 trial decoded first in
the window after its own (copy 1, late), then again in time (copy 2). The
current copy was a duplicate, so it never settled the trial, and the trial
answered its second failure with the saved CS2 toggled: CS1. The gateway
re-cut seq=1 at SL1; the rejection had moved the alternation as if CS1
acknowledged seq=1, and every copy drew CS1 again, a repeat request.

The stock rules (stock reference facts (12-12) 4.6): a good packet at the new level takes
the letter sent before the S; after two failures the receiver answers with
that letter toggled; the same letter as last time is a repeat request. The
same tape shows the rejection done right earlier: CS4 twice on seq=3, the
rejection CS2, seq=0 re-sent at SL1, and CS1 on it advanced the gateway.
"""
import re

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_v27_arq_emission_opportunity import linked

TAPE = ('onair-20261219T020521502881Z-33d415ed-3b1a-4411-b3c2-23cb55f0b9f0/'
        'pactor-current-k4msu-80-force-20261219T020520Z-robust--'
        '33d415ed-3b1a-4411-b3c2-23cb55f0b9f0.log')
P3 = spec.Protocol.PACTOR3


class Link:
    def __init__(self):
        self.a, self.io = linked(repeat_gear=0)
        self.a._cycle_long = True
        self.phase = 440.0

    def rx(self, sl, status, payload, phase):
        self.a.on_rx_packet(sl, payload, status, True, protocol=P3,
                            cycle_long=True, packet_phase=phase)

    def window(self, *frames):
        """One receive window: (sl, status, payload, cycles back) per CRC."""
        a, io = self.a, self.io
        token = a.begin_receive_opportunity()
        a._receive_opportunity.packet_phase = self.phase
        for sl, status, payload, back in frames:
            self.rx(sl, status, payload, self.phase - 3.75 * back)
        a.qualify_peer(token, a._link_generation, 'current CRC' if any(
            back == 0 for *_, back in frames) else None)
        a.settle_peer_presence(elapsed_ticks=1)
        if io.pending is None:
            io.pending = PtcHost._counter_cs_for(io, arq.CS_ACK)
        word = io.pending
        io.emit()
        a.finish_receive_opportunity(token)
        self.phase += 3.75
        return word


def trial():
    """CS2 on seq=3, then CS4 on seq=0 and again on the first failed window."""
    link = Link()
    assert link.window((1, 0x23, b'three', 0)) == arq.CS_REQUEST
    link.a.cfg.p3_speed_up_after = 1
    assert link.window((1, 0x20, b'zero', 0)) == arq.CS_SPEED_UP
    link.a.cfg.p3_speed_up_after = 1000
    assert link.window() == arq.CS_SPEED_UP
    return link


def test_a_current_copy_behind_a_late_crc_takes_the_saved_word():
    link = trial()
    one = b'one at SL2'
    assert link.window((2, 0x21, one, 1), (2, 0x21, one, 0)) == arq.CS_REQUEST
    assert link.a.rx_seq == 1 and link.a.p3_ack_phase == 0
    assert link.window((2, 0x22, b'two', 0)) == arq.CS_ACK


def test_the_rejection_after_a_late_crc_leaves_the_next_word_to_acknowledge():
    link = trial()
    assert link.window((2, 0x21, b'one at SL2', 1)) == arq.CS_ACK
    assert link.a.rx_seq == 1
    for _ in range(3):
        assert link.window((1, 0x21, b'one', 0)) == arq.CS_REQUEST
    assert link.window((1, 0x22, b'two', 0)) == arq.CS_ACK


def test_the_tape_stalled_on_cs1_after_the_sl2_trial_fell_back():
    path = evidence.require_input(evidence.OPERATOR_DATA / 'working' / TAPE)
    row = re.compile(r'\[traffic\] (?:TX P3 (CS\d) |RX P3 SL(\d) DATA long/3\.75s seq=(\d))')
    events = []
    for line in path.read_text(errors='replace').splitlines():
        if m := row.search(line):
            events.append(m[1] or (int(m[2]), int(m[3])))
    start = next(i for i in range(len(events) - 3)
                 if events[i:i + 3] == [(1, 0), 'CS4', 'CS4']
                 and events[i + 3] == (2, 1))
    tail = events[start:]
    assert tail[:7] == [(1, 0), 'CS4', 'CS4', (2, 1), (2, 1), 'CS1', 'CS1']
    stall = tail[7:60]
    assert set(stall) == {(1, 1), 'CS1'} and stall.count('CS1') >= 23
    earlier = events[:start]
    climb = next(i for i in range(len(earlier) - 3)
                 if earlier[i:i + 3] == [(1, 3), 'CS4', 'CS4'])
    assert earlier[climb + 3:climb + 7] == ['CS2', (1, 0), 'CS1', (1, 1)]
