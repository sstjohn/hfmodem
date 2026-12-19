# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_trial_twocopies_1219 import (
    BODY, BODY_40, FIELD_40, REST_40, gateway_word, sl6_trial)
from hfmodem.tests.shrike.test_p4turn import FS

# VE3KPG-40 12-19 15:39Z, as keyed: the counter body at 53.790 and the tail
# its T27 at 54.714 sent up as an SL6 normal short.
TAIL_1539 = b'PR: 70325668\r; VE3KPG DE W9SSJ (EN63BC)\rFC EM NEI9UCWET52Q 4839 4788 0\rF> 00\r'


def announced_pair(partial):
    source = BODY_40 + FIELD_40 + REST_40
    turn, queue, _ = sl6_trial(source, BODY_40, 74.987917, 75.912, partial)
    keys = [heard(turn, gateway_word('T27', at), partial)
            for at in (77.163, 78.412, 79.662, 80.912, 82.162)]
    assert [(k.kind, k.value, k.header) for k in keys[1:]] == [
        (Kind.SHORT, 8, 'A'), (Kind.SHORT, 8, 'B'), (Kind.SHORT, 59, 'A'), (Kind.SHORT, 59, 'B')]
    return turn, queue


def plain_take(partial):
    # KB2PCN-8 12-19 14:50Z held T27 over the SL6 c1 trial, v8 A/B and the
    # first v59, then answered the second v59 X27, not U27. Row 1 takes
    # the short itself; every long on tape follows a U27 to its announcer.
    turn, queue = announced_pair(partial)
    again = heard(turn, gateway_word('X27', 83.412), partial)
    assert again.stream_sample == round(83.737917 * FS)
    assert (again.kind, again.value, again.header) == (Kind.SHORT, 58, 'A')
    assert queue.tx_acked_bytes == len(BODY_40)
    return turn, queue


@pytest.mark.parametrize('partial', [False, True])
def test_kb2pcn_1450_plain_take_of_the_announcer_announces_again_at_the_next_counter(partial):
    turn, queue = plain_take(partial)
    sl4 = heard(turn, gateway_word('U27', 84.662), partial)
    assert sl4.stream_sample == round(84.987917 * FS)
    assert (sl4.kind, sl4.level, sl4.status & 3) == (Kind.LONG, 4, 0)
    assert sl4.payload == (FIELD_40 + REST_40)[:141]
    assert queue.tx_acked_bytes == len(BODY_40)
    following = heard(turn, gateway_word('V27', 88.412), partial)
    assert following.status & 3 == 1 and queue.tx_acked_bytes == len(BODY_40) + 141


@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_1539_plain_take_of_v59_announces_sl4_at_c0(partial):
    # VE3KPG-40 12-19 15:39Z held T27 from 54.714 to 60.964 over SL6 c1 A/B,
    # v8 A/B and v59/A, then answered v59/B X27 at 62.214. The c0 SL4 long
    # keyed at 62.540 drew Z27 on every copy, down to chirps.
    turn, queue, trial = sl6_trial(BODY + TAIL_1539, BODY, 53.790417, 54.714, partial)
    assert (trial.stream_sample, trial.status, trial.payload) == (
        round(55.040417 * FS), 0x41, TAIL_1539)
    keys = [heard(turn, gateway_word('T27', at), partial)
            for at in (55.964, 57.214, 58.464, 59.714, 60.964)]
    assert [(k.kind, k.value, k.header) for k in keys[1:]] == [
        (Kind.SHORT, 8, 'A'), (Kind.SHORT, 8, 'B'), (Kind.SHORT, 59, 'A'), (Kind.SHORT, 59, 'B')]
    assert keys[-1].stream_sample == round(61.290417 * FS)
    again = heard(turn, gateway_word('X27', 62.214), partial)
    assert again.stream_sample == round(62.540417 * FS)
    assert (again.kind, again.value, again.header) == (Kind.SHORT, 58, 'A')
    sl4 = heard(turn, gateway_word('U27', 63.464), partial)
    assert sl4.stream_sample == round(63.790417 * FS)
    assert (sl4.kind, sl4.level, sl4.status, sl4.payload) == (Kind.LONG, 4, 0x40, TAIL_1539)
    assert queue.tx_acked_bytes == len(BODY)


@pytest.mark.parametrize('word', ['X27', 'Z27'])
@pytest.mark.parametrize('partial', [False, True])
def test_the_same_word_or_z27_to_the_new_announcer_keys_it_again(partial, word):
    # Rows 2 and 5: the same word or Z27 takes nothing; the short goes again
    # on header B at its counter (S2 10.282, S3 1.850 -> 3.100).
    turn, queue = plain_take(partial)
    copy = heard(turn, gateway_word(word, 84.662), partial)
    assert (copy.kind, copy.value, copy.header) == (Kind.SHORT, 58, 'B')
    sl4 = heard(turn, gateway_word('U27', 85.912), partial)
    assert (sl4.kind, sl4.level, sl4.status & 3) == (Kind.LONG, 4, 0)
    assert queue.tx_acked_bytes == len(BODY_40)


@pytest.mark.parametrize('partial', [False, True])
def test_a_second_plain_take_announces_one_counter_further(partial):
    turn, queue = plain_take(partial)
    again = heard(turn, gateway_word('V27', 84.662), partial)
    assert (again.kind, again.value, again.header) == (Kind.SHORT, 57, 'A')
    sl4 = heard(turn, gateway_word('U27', 85.912), partial)
    assert (sl4.kind, sl4.level, sl4.status & 3) == (Kind.LONG, 4, 1)
    assert queue.tx_acked_bytes == len(BODY_40)


@pytest.mark.parametrize('partial', [False, True])
def test_u27_to_the_announcer_keeps_the_long_at_its_counter(partial):
    # S1 94.600 v59 drew U27 and SF8 followed at c3 (row 4, 20/20).
    turn, queue = announced_pair(partial)
    sl4 = heard(turn, gateway_word('U27', 83.412), partial)
    assert sl4.stream_sample == round(83.737917 * FS)
    assert (sl4.kind, sl4.level, sl4.status & 3) == (Kind.LONG, 4, 3)
    assert sl4.payload == (FIELD_40 + REST_40)[:141]
    assert queue.tx_acked_bytes == len(BODY_40)
