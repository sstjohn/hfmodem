# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-18 15:51Z: the ISS reads the IRS's letters in stock order.

The IRS answers the changeover CS4, seq=1 CS2, seq=2 CS6 and seq=3 CS1, then
CS1 to every copy of seq=3 (sixteen) with no CS5. A stock IRS acknowledges
the packet after its CS6 with CS1 and repeats a duplicate's own letter; its
repeat request after CS6 is CS6 again. Counter parity read that CS1 as a
repeat request on seq=3, which held the link until the QRT deadline.
"""
from hfmodem.shrike import spec
from hfmodem.tests.shrike.p3_arq_support import control
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import _sender

MESSAGE = bytes(range(32, 127)) * 60


def turn(sl):
    """Our changeover is on the air with a long queue behind it."""
    host, seam = _sender(MESSAGE, sl=sl, seq=0, breakin=True,
                         p3_cs4_parity=False, p3_max_try=2, p3_max_down=5)
    assert seam.frames[-1][1] & spec.STATUS_SEQ == 0
    return host, host.arq, seam


def sent(seam):
    return [(sl, status & spec.STATUS_SEQ, len(payload)) for sl, status, payload in seam.frames]


def recorded_turn():
    host, a, seam = turn(2)
    for word in (4, 2, 6):
        control(host, word)
    # 15:51:28-15:51:34Z: SL3 short seq=1 and seq=2, then SL3 long seq=3.
    assert sent(seam)[1:] == [(3, 1, 59), (3, 2, 59), (3, 3, 276)]
    assert a.cycle_long and a.tx_seq == 3
    return host, a, seam


def test_cs1_after_cs6_on_an_even_counter_acknowledges_seq3():
    host, a, seam = recorded_turn()
    credited = a.tx_acked_bytes
    seq3 = seam.frames[-1][2]
    control(host, 1)
    assert a.tx_seq == 0 and a.tx_acked_bytes == credited + len(seq3)
    assert sent(seam)[-1] == (3, 0, 276) and seam.frames[-1][2] != seq3


def test_letters_alternate_from_the_cs6_through_the_rest_of_the_turn():
    host, a, seam = recorded_turn()
    for word, seq in ((1, 0), (2, 1), (1, 2), (2, 3)):
        control(host, word)
        assert a.tx_seq == seq and sent(seam)[-1][1] == seq
    frames = len(seam.frames)
    control(host, 2)  # the stock IRS's repeat request is its last letter
    assert a.tx_seq == 3 and len(seam.frames) == frames + 1
    assert seam.frames[-1] == seam.frames[-2]


def test_cs6_repeated_after_its_own_ack_is_a_repeat_request():
    host, a, seam = recorded_turn()
    copy = seam.frames[-1]
    control(host, 6)
    assert a.tx_seq == 3 and seam.frames[-1] == copy and a.cycle_long


def test_cs1_answered_turn_with_cs6_on_odd_counter_keeps_its_recorded_order():
    # 15:50:23-15:51:05Z on the same tape: the changeover answered CS1, seq=1
    # CS6, then CS1 CS2 CS4 CS2 CS4 CS2 CS1 CS4, CS4 again over the SL4
    # trial (a repeat), and CS1 accepting it at SL4.
    host, a, seam = turn(1)
    script = [(1, 1), (6, 2), (1, 3), (2, 0), (4, 1), (2, 2), (4, 3),
              (2, 0), (1, 1), (4, 2), (4, 2), (1, 3)]
    for word, after in script:
        control(host, word)
        assert a.tx_seq == after, (word, after, sent(seam))
    assert [sl for sl, _, _ in sent(seam)[1:]] == [1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4]


def test_cs2_after_cs6_on_an_even_counter_acknowledges_too():
    # A stock ISS takes either word behind CS6 (VE3KPG-80 0924-0010 and
    # VE1YZ-40 0921-0539 took CS2 on 3 behind our CS6 on 2).
    host, a, seam = recorded_turn()
    control(host, 2)
    assert a.tx_seq == 0 and sent(seam)[-1][1] == 0
    control(host, 1)
    assert a.tx_seq == 1
