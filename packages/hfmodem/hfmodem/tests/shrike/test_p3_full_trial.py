# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The first packet behind a CS4 fills its field on either counter.

K4MSU 80 m 2026-12-24 06:03Z sent 36 bytes in an SL2 long field of 116 on
counter 0, with more waiting; the gateway took the turn one packet later with
nothing to say, four times in a row.
"""
from itertools import product

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Sender
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle
from hfmodem.tests.shrike.test_p3_trial_fallback_1116 import long_frames

BODY = bytes(range(33, 123)) * 14
LONG = {1: 36, 2: 116, 3: 276, 4: 556}


class Peer:
    """Reads new counters at the level it listens on and answers as recorded:
    CS4 once more over an unread trial, then the held packet's word, one level
    lower; CS5 and a level down after six unread visits."""

    def __init__(self, seq, climbs):
        self.held, self.word, self.level = (seq - 1) & 3, ~seq & 1, 1
        self.said, self.climbs, self.failed = self.word, set(climbs), 0
        self.got, self.taken = bytearray(), 0

    def hear(self, frame, lost):
        level, status, data = frame
        seq = status & spec.STATUS_SEQ
        if lost or level != self.level and seq != self.held:
            self.failed += 1
            if self.said == 3 and self.failed == 2:
                self.said, self.level = self.word, self.level - 1
            elif self.failed == 6:
                self.said, self.level, self.failed = 4, max(1, self.level - 1), 0
                self.word = 1       # a CS5 makes CS1 the next acknowledgement
            return self.said
        if seq == self.held:
            return self.said
        self.held, self.word, self.failed = seq, self.word ^ 1, 0
        self.said = self.word
        self.got += data
        self.taken += 1
        if self.taken in self.climbs:
            self.said, self.level = 3, self.level + 1
        return self.said


def scene(seq, sl=1):
    wire = Sender()
    long_frames(wire)
    host = PtcHost(peer=wire, mycall='W9SSJ')
    a = host.arq
    a.role, a.dxcall = arq.ISS, 'K4MSU'
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    a.cfg.long_cycle = a.cycle_long = True
    a._sl = a._peer_sl = a._established_sl = sl
    a.on_host_data(BODY)
    a._next_seq = seq
    a._start_next_packet()
    return host, wire


@pytest.mark.parametrize('seq', [0, 1, 2, 3])
@pytest.mark.parametrize('sl', [1, 2, 3])
def test_a_trial_fills_its_field(seq, sl):
    host, wire = scene(seq, sl)
    preview = host.arq.next_packet(climb=True)
    cycle(host, 4)
    level, status, data = wire.frames[-1]
    assert (level, len(data)) == (sl + 1, LONG[sl + 1])
    assert status & spec.STATUS_SEQ == (seq + 1) & 3
    assert (level, data, status) == preview


# K4MSU 80 m 2026-12-24 at SL3; WS8EOC 80 m 2026-12-05 05:26Z and
# 2026-12-06 05:32Z at SL2: an even trial, CS4 again, the held packet's word.
@pytest.mark.parametrize('seq,sl', [(1, 2), (3, 1), (1, 1)])
def test_a_second_cs4_and_the_held_word_lose_and_repeat_nothing(seq, sl):
    host, wire = scene(seq, sl)
    head = wire.frames[-1][2]
    cycle(host, 4)
    trial = wire.frames[-1]
    cycle(host, 4)
    assert wire.frames[-1] == trial and host.sent_total == len(head)
    cycle(host, 2)
    level, status, data = wire.frames[-1]
    assert (level, status & 3) == (sl, trial[1] & 3)
    assert data == trial[2][:LONG[sl]]
    cycle(host, 1)
    assert host.sent_total == len(head + data)
    assert head + data + wire.frames[-1][2] == BODY[:len(head + data) + LONG[sl]]


@pytest.mark.parametrize('seq', [0, 1, 2, 3])
def test_every_early_loss_leaves_the_stream_whole(seq):
    """Packets unread and answers unheard, in each of the first five cycles."""
    for faults in product('.pa', repeat=5):
        host, wire = scene(seq)
        peer = Peer(seq, climbs=(1, 3, 5))
        for n in range(90):
            fault = faults[n] if n < len(faults) else '.'
            word = peer.hear(wire.frames[-1], fault == 'p')
            if fault == 'a':
                host.tick()
            else:
                cycle(host, word + 1)
            assert BODY.startswith(bytes(peer.got)), faults
            if peer.got == BODY:
                break
        assert peer.got == BODY, faults
