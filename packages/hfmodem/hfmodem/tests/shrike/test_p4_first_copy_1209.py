# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 40 m 12-09 17:49Z: with c1 held from 14.7475 s, the packet at
15.9975 s (header A 0.714 to B 0.187, counter 2, weaker than c1) was judged a
repeat of the held frame and never decoded, and c2 was lost to the mail."""

from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape

FS = 48000


def test_a_header_a_packet_is_decoded_as_a_first_copy_over_a_held_frame():
    capture = OPERATOR_DATA / 'captures' / flights.CAPTURES['ws8eoc-1209']
    require_input(capture / 'recording.json')
    audio = tape(capture)
    rx = P4Receiver(FS, admitted=True)
    rx.enable_hold()
    frames = []
    for onset in (round(14.7475 * FS), round(15.9975 * FS)):
        rx.clock = Clock(Expect.PACKET, onset, .330, 1.25, 0.)
        frames.append(rx._normal(audio[:onset + round(.9 * FS)], 0, predicted=onset).frame)
    held, first = frames
    assert held.status.counter == 1 and held.data.startswith(b'117 daily minutes')
    header = [e for e in rx.live_events if e['event'] == 'normal-header'][-1]
    assert header['header'] == 'A' and header['a'] - header['b'] > .4
    assert first.status.counter == 2 and first.data.startswith(b'(EN72QQ)\r{SFI = 121')
    assert not any(e['event'] == 'held-same' for e in rx.hold.events)
