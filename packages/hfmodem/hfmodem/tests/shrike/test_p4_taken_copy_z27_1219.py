# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""N5TRS-20 12-19 15:13Z: an unread copy of a packet we took draws the
taking word again, never Z27.

c1 (0x01) was read at 33.521 and taken with V27 at 35.696. The gateway did
not hear it and repeated c1 on header B every 1.25 s; we read copies through
39.771 and answered each V27 (rows 2/35b). 41.021 and 42.271 were unread at
decision and the second drew refuse-form Z27 at 43.196, as did 63.521 and
77.271; the last left Z27 as the register and the link ended. Onsets, headers
and read outcomes are the flight's; the field is its c1.
"""
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_downfix_1218 import answer, irs, n, packet
from hfmodem.tests.shrike.test_p4turn import ack_frame

C1 = bytes.fromhex('6f6e2054657861730d0a573953534a2068617320313230206461696c79206d696e75746573207265')


def normal(at, header, read):
    frame = ack_frame(n(at), C1, 1, Kind.NORMAL).observation.frame if read else None
    return replace(packet(at, kind=Kind.NORMAL, frame=frame), header=header)


def flight(*unread):
    turn, _ = irs('X27')
    words = [answer(turn, normal(33.521, 'A', True)).word]
    words += [answer(turn, normal(at, 'B', True)).word
              for at in (34.771, 36.021, 37.271, 38.521, 39.771)]
    words += [answer(turn, normal(at, 'B', False)).word for at in unread]
    return turn, words


def test_n5trs_unread_copies_of_the_taken_c1_keep_v27():
    turn, words = flight(41.021, 42.271, 43.521)
    assert words == ['V27'] * 9
    assert b''.join(turn.delivered) == C1


@pytest.mark.parametrize('header', ['B', None])
def test_unread_copy_after_the_flights_last_read_copy_keeps_v27(header):
    # 76.021 B and 77.271 with its header unread, after 74.771 was read.
    turn, words = flight()
    for at in (41.021, 42.271, 43.521, 44.771):
        answer(turn, normal(at, 'B', at == 44.771))
    assert answer(turn, normal(46.021, 'B', False)).word == 'V27'
    assert answer(turn, normal(47.271, header, False)).word == 'V27'


def test_a_new_header_a_packet_after_the_take_is_still_refused_on_its_second_copy():
    turn, words = flight()
    assert answer(turn, normal(41.021, 'A', False)).word == 'V27'
    assert answer(turn, normal(42.271, 'B', False)).word == 'Z27'
