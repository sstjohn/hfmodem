# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.shrike import arq
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import (
    _assert_identical_counters, _sender,
)


def test_first_and_sixth_cs5_can_lower_a_counter_whose_whole_field_fits():
    message = b'abcd'
    host, seam = _sender(message, sl=3, seq=2, trial_from=2)
    a = host.arq
    packet = a._inflight
    # P3-DESC-1217: first/sixth CS5 descend, with four copies at SL2.
    for level in (2, 2, 2, 2, 2, 1):
        cycle(host, 5)
        assert a._inflight is packet
        assert seam.frames[-1] == (level, 2, message)
        assert a.tx_acked_bytes == 0 and a._buffer_raw == len(message)
    _assert_identical_counters(seam.frames)
    cycle(host, 1)
    assert a.tx_acked_bytes == host.sent_total == len(message)


def test_return_can_use_an_intermediate_level_without_recutting():
    message = bytes(range(32, 55))
    host, seam = _sender(message, sl=3, seq=0, trial_from=2)
    a = host.arq
    a.note_unreadable_answer(answer=True)
    a._sl = a._peer_sl = 1
    a._on_nak(speed_down=False)
    assert a.speed_level == 1
    assert seam.frames[-1] == (2, 0, message)
    assert a._inflight.payload == message and not a._outbuf
    _assert_identical_counters(seam.frames)


def test_return_after_trial_cs4_recuts_to_the_requested_level():
    message = bytes(range(32, 55))
    host, seam = _sender(message, sl=3, seq=0, trial_from=2)
    a = host.arq
    cycle(host, 4)
    assert seam.frames[-1] == (3, 0, message)
    assert not a._inflight.delivery_uncertain
    a._sl = a._peer_sl = 1
    a._on_nak(speed_down=False)
    # The CS4 showed the trial unread, so no copy of it can be held.
    assert a.speed_level == 1
    assert seam.frames[-1] == (1, 0, message[:5])
    assert a._inflight.payload + bytes(a._outbuf) == message
    assert a.tx_acked_bytes == host.sent_total == 0


def test_refused_first_copy_can_be_cut_to_its_first_keyed_level():
    host, seam = _sender(b'', sl=3, seq=0)
    a = host.arq
    message = bytes(range(32, 55))
    a.on_host_data(message)
    seam.refuse = True
    cycle(host, 1)
    assert a._inflight.seq == 1 and a._inflight.sent_sl is None
    assert a._inflight.payload == message
    a._sl = a._peer_sl = 1
    seam.refuse = False
    a._on_nak(speed_down=False, answered=False)
    assert seam.frames[-1] == (1, 1, message[:5])
    assert a._inflight.payload + bytes(a._outbuf) == message
    assert a.tx_acked_bytes == 0
    _assert_identical_counters(seam.frames)


def test_acknowledged_whole_field_starts_new_counter_at_requested_lower_level():
    message = bytes(range(32, 127))
    host, seam = _sender(message, sl=3, seq=2, trial_from=2)
    a = host.arq
    field = seam.frames[-1][2]
    assert len(field) == 59
    a.note_unreadable_answer(answer=True)
    cycle(host, 5)
    cycle(host, 5)
    # P3-DESC-1217: the second CS5 still requests SL2; the sixth asks SL1.
    assert seam.frames[-1] == (2, 2, field[:23]) and a.speed_level == 2
    for _ in range(4):
        cycle(host, 5)
    # Class B P3-CS5-1218: the sixth command physically cuts to SL1.
    assert seam.frames[-1] == (1, 2, field[:5]) and a.speed_level == 1
    cycle(host, 1)
    assert a.tx_acked_bytes == host.sent_total == 5
    assert seam.frames[-1] == (1, 3, message[5:10])
    assert a._inflight.payload + bytes(a._outbuf) == message[5:]
    assert a._inflight.payload + bytes(a._outbuf) == message[5:]


def test_trial_cs4_then_first_and_sixth_cs5_recut_the_unread_field():
    message = bytes(range(32, 127))
    host, seam = _sender(message, sl=3, seq=2, trial_from=2)
    a = host.arq
    field = seam.frames[-1][2]
    assert len(field) == 59
    cycle(host, 4)
    assert seam.frames[-1] == (3, 2, field)
    cycle(host, 5)
    assert seam.frames[-1] == (2, 2, field[:23])
    # P3-DESC-1217: four held requests retain the exact field before SL1.
    for _ in range(4):
        cycle(host, 5)
        assert seam.frames[-1] == (2, 2, field[:23])
    cycle(host, 5)
    assert seam.frames[-1] == (1, 2, field[:5]) and a.speed_level == 1
    assert a._inflight.payload + bytes(a._outbuf) == message
    assert a.tx_acked_bytes == host.sent_total == 0
    cycle(host, 1)
    assert a.tx_acked_bytes == host.sent_total == 5
    assert seam.frames[-1] == (1, 3, message[5:10])
    assert a._inflight.payload + bytes(a._outbuf) == message[5:]


def test_provisional_last_field_keys_an_idle_counter_for_validation():
    message = b'last field'
    host, seam = _sender(message, sl=2, seq=3)
    a = host.arq
    packet = a._inflight
    cycle(host, 1)
    cycle(host, 6)
    assert a._p3_unsettled is packet and a.tx_acked_bytes == 0
    assert seam.frames[-1] == (2, 0x18, b'')
    assert a._inflight.seq == 0 and a._inflight.sent_sl == 2
    cycle(host, 1)
    assert a._p3_unsettled is None
    assert a.tx_acked_bytes == host.sent_total == len(message)
    assert a._buffer_raw == 0 and a.state == arq.State.CONNECTED


def test_provisional_even_established_counter_can_settle_on_following_ack():
    message = b'last field'
    host, seam = _sender(message, sl=2, seq=2)
    a = host.arq
    packet = a._inflight
    cycle(host, 2)
    cycle(host, 6)
    assert a._p3_unsettled is packet and packet.trial_from is None
    assert a._inflight.seq == 3 and a._inflight.sent_sl == 2
    cycle(host, 2)
    assert a._p3_unsettled is None
    assert a.tx_acked_bytes == host.sent_total == len(message)
    assert a._buffer_raw == 0 and a.state == arq.State.CONNECTED


def test_unread_answer_then_cs5_cannot_recut_a_possibly_delivered_field():
    message = bytes(range(32, 127))
    host, seam = _sender(message, sl=2, seq=1)
    a = host.arq
    original = seam.frames[-1]
    a.note_unreadable_answer(answer=True)
    cycle(host, 5)
    # Class B P3-CS5-1218: an unread answer does not veto explicit descent.
    assert a.speed_level == 1 and seam.frames == [original, (1, 1, message[:5])]
    assert a._inflight.delivery_uncertain
    assert a.tx_acked_bytes == host.sent_total == 0
    assert a._inflight.payload + bytes(a._outbuf) == message


def test_restored_provisional_field_keeps_its_delivery_uncertainty_after_cs5():
    message = bytes(range(32, 127))
    host, seam = _sender(message, sl=3, seq=3, p3_cs6_restore=True)
    a = host.arq
    original = seam.frames[-1]
    assert len(original[2]) == 59
    cycle(host, 1)
    cycle(host, 6)
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        cycle(host, 6)
    assert a._inflight is a._cs6_restored
    assert seam.frames[-1] == original
    cycle(host, 5)
    # Class B P3-CS5-1218: restore uncertainty survives the physical re-cut.
    assert a.speed_level == 2 and seam.frames[-1] == (2, 3, message[:23])
    assert a._inflight.delivery_uncertain
    assert a.tx_acked_bytes == host.sent_total == 0
    assert a._inflight.payload + bytes(a._outbuf) == message
