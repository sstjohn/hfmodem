# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU-80 12-19 01:55Z: two Z27 runs the sender walked below the receiver.

The gateway reads one form and lowers it on every second unread copy, keying
Z27 there; a sender that recuts on each Z27 stays a form below it to the
chirp. 319.381-360.631 went SL6 to chirp under eleven Z27 after the refused
SL7 trial and was read on the seventh chirp. 469.381-551.881 went SL3 to a
0x00 chirp, read at 499.381 with U27, which it then held to every copy."""
from unittest.mock import patch

import pytest

from hfmodem.shrike import p4longrates
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire, respond
from hfmodem.tests.shrike.test_p4turn import FS, machine

C1, C2, TRIAL = b'a'*514, b'b'*514, b'c'*1031


def form(packet):
    return packet.kind, packet.level, packet.status, len(packet.payload), packet.repeat


@pytest.mark.parametrize('partial', [False, True])
def test_refused_sl7_trial_recut_holds_sl6_through_the_first_z27(partial):
    turn, queue = machine(data='long', long_level=4, normal_long=True, breakin='stock',
                          long_answer_offset=3.425)
    turn._take_form(6)
    queue_wire(queue, C1 + C2 + TRIAL + b'd'*2000)
    turn._first_data, turn.counter, turn._heard = False, 1, 'T27'
    turn._data(round(308.131*FS))
    turn.keyed()
    with patch.object(p4longrates, 'available', lambda level: True):
        respond(turn, 'V27', 311.553, partial)
        trial = respond(turn, 'T27', 315.303, partial)
    assert form(trial) == (Kind.LONG, 7, 0x63, 1031, False)
    # Rule 3 / S2 74.632: V before T makes X the refusal, without byte credit.
    recut = respond(turn, 'X27', 319.053, partial)
    assert form(recut) == (Kind.LONG, 6, 0x63, 514, False) and recut.payload == TRIAL[:514]
    held = respond(turn, 'Z27', 322.803, partial)
    assert form(held) == (Kind.LONG, 6, 0x63, 514, True)
    lower = respond(turn, 'Z27', 326.553, partial)
    assert form(lower) == (Kind.LONG, 5, 0x63, 203, False)
    assert queue.tx_acked_bytes == 1028
    taken = respond(turn, 'X27', 330.303, partial)
    assert taken.status & 3 == 0 and queue.tx_acked_bytes == 1028 + 203


@pytest.mark.parametrize('partial', [False, True])
def test_offer_recut_to_a_0x00_chirp_is_taken_by_u27(partial):
    turn, queue = machine(data='long', long_level=4, normal_long=True, breakin='stock',
                          long_answer_offset=3.425)
    turn._take_form(3)
    offer = bytes(range(0x20, 0x65))
    queue_wire(queue, offer)
    turn._first_data, turn.counter, turn._heard = False, 0, 'X27'
    turn._data(round(469.381*FS))
    assert form(turn.keyed()) == (Kind.LONG, 3, 0x40, 69, False)
    keys = [respond(turn, word, at, partial) for word, at in (
        ('X27', 472.799), ('Z27', 476.549), ('Z27', 480.299), ('Z27', 484.049),
        ('Z27', 487.799), ('Z27', 491.549))]
    # Camp seg-0029 936.900: a cut that leaves bytes behind retires the offer.
    assert [form(k) for k in keys] == [
        (Kind.LONG, 3, 0x40, 69, True), (Kind.LONG, 2, 0x00, 40, False),
        (Kind.LONG, 2, 0x00, 40, True), (Kind.CHIRP, None, 0x00, 22, False),
        (Kind.CHIRP, None, 0x00, 22, True), (Kind.CHIRP, None, 0x00, 22, True)]
    assert queue.tx_acked_bytes == 0
    following = respond(turn, 'U27', 495.299, partial)
    assert queue.tx_acked_bytes == 22
    assert (following.kind, following.status & 3, following.payload) == (Kind.CHIRP, 1, offer[22:44])
