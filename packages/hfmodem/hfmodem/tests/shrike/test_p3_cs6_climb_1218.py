# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The packet behind our CS6 is acknowledged plainly; the climb waits a packet.

Between two of our own stations the IRS answered seq=1 CS2, seq=2 CS6 and
seq=3 CS4, then took the SL4 trial on seq=0 with the word saved from seq=1.
The ISS read that CS2 on an even counter as a repeat request, and the pair
repeated seq=0 for good. Stock PTC-II behaviour never keys CS4 on the packet
that completes its own cycle toggle (VE3KPG-40 12-18 15:50Z: CS6 on seq=1,
CS1 on seq=2, CS2 on seq=3, then CS4 on seq=0), and WS8EOC-40 12-18 17:12Z
repeated seq=3 unchanged under both our CS4s behind our CS6.
"""
import contextlib
import io

from hfmodem.shrike import arq, spec
from hfmodem.tests.shrike.onair_support import _Session
from hfmodem.tests.shrike.p3_arq_support import control
from hfmodem.tests.shrike.test_p3_issdown_1218 import recorded_turn, sent


def receiving():
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cfg.long_cycle, a.cfg.p3_speed_up_after = True, 2
    a._rx_seen, a._expected_seq, a._p3_rx_sl = True, 1, 3
    words = []

    def rx(sl, status, payload, long):
        with contextlib.redirect_stdout(io.StringIO()):
            a.on_rx_packet(sl, payload, status, True,
                           protocol=spec.Protocol.PACTOR3, cycle_long=long)
        words.append(s.host.peer.sent[-1][1])

    return a, words, rx


def test_the_irs_acknowledges_the_packet_behind_its_cs6_then_climbs():
    a, words, rx = receiving()
    rx(3, 0x01, b'one', False)
    rx(3, 0x22, b'two', False)       # bit 5 asks for the long cycle
    a._clean_run = a.cfg.p3_speed_up_after  # the climb is already due
    rx(3, 0x23, b'three', True)
    rx(3, 0x20, b'zero', True)
    rx(4, 0x21, b'one again', True)  # the trial at SL4
    assert words == [arq.CS_REQUEST, arq.CS_CYCLE_TOG, arq.CS_REQUEST,
                     arq.CS_SPEED_UP, arq.CS_REQUEST]
    assert a.rx_seq == 1 and a.p3_ack_phase == 0


def test_the_iss_takes_those_words_and_moves_on_at_sl4():
    host, a, seam = recorded_turn()
    for word, seq in ((2, 0), (4, 1), (2, 2)):
        control(host, word)
        assert a.tx_seq == seq, (word, sent(seam))
    assert [sl for sl, _, _ in sent(seam)[-3:]] == [3, 4, 4]


def test_a_goodbye_on_the_long_cycle_draws_its_acknowledgement_not_cs6():
    a, words, rx = receiving()
    rx(3, 0x01, b'one', False)
    rx(3, 0x22, b'two', False)
    rx(3, 0x23, b'three', True)
    rx(3, 0x80, b'', True)           # QRT, bit 5 clear
    assert words[-1] == arq.CS_ACK
