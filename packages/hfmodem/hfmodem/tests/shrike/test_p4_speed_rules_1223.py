# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""When a refused PACTOR-4 long goes down a form."""
import pytest

from hfmodem.tests.shrike.test_p4_held_word_keeps_form_1219 import MORE, keyed_long
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_walkdown_1219 import gateway_word
from hfmodem.tests.shrike.test_p4turn import FS


def answers(turn, first, names, partial=False):
    return [first] + [
        heard(turn, gateway_word(name, first.stream_sample/FS+3.425+3.75*i), partial)
        for i, name in enumerate(names)]


@pytest.mark.parametrize('partial', [False, True])
def test_z27_lowers_a_long_at_once_then_keys_each_lower_form_twice(partial):
    # VE3KPG-40 12-20 04:05Z took the form below on the copy after each of
    # these refusals; K4MSU-80 12-19 01:55Z lost a sender that went down on
    # every Z27.
    turn, queue, first = keyed_long(6, 0x63, 242.49, 'X27', MORE)
    copies = answers(turn, first, ['Z27']*4, partial)
    assert [(c.level, c.repeat) for c in copies] == [
        (6, False), (5, False), (5, True), (4, False), (4, True)]
    assert all(c.status & 3 == 3 and first.payload.startswith(c.payload) for c in copies)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('partial', [False, True])
def test_z27_to_a_repeat_behind_a_held_word_lowers_it(partial):
    # S2 74.960-82.470: X27 held over the first SF8 copy, Z27 to the second.
    turn, _, first = keyed_long(4, 0x63, 74.960, 'X27')
    copies = answers(turn, first, ['X27', 'Z27'], partial)
    assert [(c.level, c.repeat) for c in copies] == [(4, False), (4, True), (3, False)]


@pytest.mark.parametrize('partial', [False, True])
def test_z27_behind_an_announcing_u27_still_keys_each_lower_form_twice(partial):
    # The gateway's word before the first Z27 is the U27 of our announcing short.
    turn, _, first = keyed_long(4, 0x63, 46.0, 'U27')
    copies = answers(turn, first, ['Z27']*4, partial)
    assert [(c.level, c.repeat) for c in copies] == [
        (4, False), (3, False), (3, True), (2, False), (2, True)]


def test_a_taken_cut_leaves_nothing_for_the_next_packet():
    turn, queue, first = keyed_long(4, 0x63, 46.0, 'X27', MORE)
    copies = answers(turn, first, ['Z27', 'V27', 'Z27'])
    assert queue.tx_acked_bytes == len(copies[1].payload)
    assert [(c.level, c.status & 3) for c in copies] == [(4, 3), (3, 3), (3, 0), (2, 0)]
