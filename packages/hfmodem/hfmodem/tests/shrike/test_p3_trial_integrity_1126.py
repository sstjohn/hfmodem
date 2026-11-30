# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Sender
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle
from hfmodem.tests.shrike.test_p3_trial_fallback_1116 import long_frames


def _sender(message, *, sl, seq, long_cycle=False, trial_from=None,
            breakin=False, **config):
    seam = Sender()
    long_frames(seam)
    host = PtcHost(peer=seam, mycall='W9SSJ')
    a = host.arq
    a.cfg = arq.ArqConfig(long_cycle=long_cycle, **config)
    a.role, a.dxcall = arq.ISS, 'K4MSU'
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    a.cycle_long = long_cycle
    a._sl = a._peer_sl = a._established_sl = sl
    a.on_host_data(message)
    a._next_seq = seq
    a._p3_next_trial_from = trial_from
    a._start_next_packet(breakin=breakin)
    return host, seam


def _unread_even_trial(**config):
    message = (bytes(range(32, 127)) * 3)[:236]
    host, seam = _sender(message, sl=1, seq=3, long_cycle=True, **config)
    head = seam.frames[0][2]
    cycle(host, 4)
    trial = seam.frames[-1]
    assert (trial[0], trial[1] & 3, len(trial[2])) == (2, 0, 36)
    cycle(host, 4)
    return host, seam, message, head, trial


def _assert_identical_counters(frames):
    fields = {}
    for _, status, payload in frames:
        counter = status & spec.STATUS_SEQ
        if counter in fields:
            # A peer may have delivered the first copy and discard later copies.
            assert payload == fields[counter], (counter, fields[counter], payload)
        else:
            fields[counter] = payload


def _assert_retained(host, message, peer_read):
    a = host.arq
    credited = a.tx_acked_bytes
    # A later control word cannot prove receipt of bytes the peer never read.
    assert 0 <= credited <= len(peer_read)
    assert message[:credited] == peer_read[:credited]
    assert a.payload_ledger.confirmed == host.sent_total == host.wire_sent_total == credited
    retained = a.transfer_unconfirmed
    pending = message[credited:]
    if pending:
        assert retained is not None
        assert retained['field'] + retained['suffix'] == pending
        assert retained['host_unconfirmed'] == pending
        assert retained['host_confirmed'] == credited
        assert retained['host_accepted'] == len(message)
    else:
        assert retained is None or (
            retained['field'] == retained['suffix'] == retained['host_unconfirmed'] == b'')


def test_unread_even_trial_cs4_cs6_keyed_c1_cs2_cannot_credit_unread_mail():
    host, seam, message, head, trial = _unread_even_trial()
    a = host.arq
    cycle(host, 6)
    assert (a._inflight.seq, a._inflight.sent_sl) == (1, 2)
    cycle(host, 2)
    a.on_host_abort()

    # The CS2 can still be the answer to c3; keying c1 proves no forward read.
    _assert_retained(host, message, peer_read=head)
    _assert_identical_counters(seam.frames)
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0 and retained['field'] == trial[2]
    assert retained['suffix'] == message[len(head) + len(trial[2]):]


def test_unread_even_trial_cs4_cs5_cs6_keyed_c1_cs2_cannot_credit_unread_mail():
    host, seam, message, head, trial = _unread_even_trial()
    a = host.arq
    packet = a._inflight
    assert packet.trial_from == 1 and packet.cs4_repeats == 1
    assert packet.delivery_uncertain and packet.ambiguous_trial_cs4
    cycle(host, 5)
    assert a._inflight is packet and packet.trial_from is None
    assert packet.delivery_uncertain and packet.ambiguous_trial_cs4
    assert seam.frames[-1][1:] == trial[1:]
    assert a.tx_acked_bytes == host.sent_total == len(head)
    cycle(host, 6)
    assert a._p3_unsettled is packet and packet.delivery_uncertain
    assert packet.ambiguous_trial_cs4
    assert a._inflight.seq == 1 and a._inflight.sent_sl is not None
    assert not a._inflight.ambiguous_trial_cs4
    assert seam.frames[-1][1] & spec.STATUS_SEQ == 1 and seam.frames[-1][2]
    assert a.tx_acked_bytes == host.sent_total == len(head)
    cycle(host, 2)

    # CS5 cannot make CS2 prove a forward read when it can still answer c3.
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == len(head)
    assert host.sent_total == host.wire_sent_total == len(head)
    a.on_host_abort()
    _assert_retained(host, message, peer_read=head)
    _assert_identical_counters(seam.frames)
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0 and retained['field'] == trial[2]
    assert retained['suffix'] == message[len(head) + len(trial[2]):]


def _fallback_after_ambiguous_trial_cs4(fallback, restore, **config):
    host, seam, message, head, trial = _unread_even_trial(
        p3_cs6_restore=restore, **config)
    a = host.arq
    packet = a._inflight
    assert packet.trial_from == 1 and packet.cs4_repeats == 1
    assert packet.delivery_uncertain and packet.ambiguous_trial_cs4
    cycle(host, 5 if fallback == 'cs5' else 2)
    assert a._inflight is packet and packet.trial_from is None
    assert a.speed_level == 1 and seam.frames[-1][1:] == trial[1:]
    assert packet.delivery_uncertain and packet.ambiguous_trial_cs4
    assert a.tx_acked_bytes == host.sent_total == len(head)
    if restore:
        cycle(host, 4)
        assert a._inflight is packet and packet.cs4_repeats == 1
        assert a.tx_acked_bytes == host.sent_total == len(head)
        cycle(host, 6)
        assert a._p3_unsettled is packet
        for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
            cycle(host, 6)
        packet = a._inflight
        assert packet is a._cs6_restored and packet.trial_from is None
        assert packet.cs4_repeats == 1 and packet.ambiguous_trial_cs4
    return host, seam, message, head, trial, packet


@pytest.mark.parametrize('fallback', ['cs5', 'maxtry'])
@pytest.mark.parametrize('restore', [False, True], ids=['direct', 'restored'])
def test_unread_even_trial_cs4_fallback_cs4_cannot_credit_unread_mail(fallback, restore):
    host, seam, message, head, trial, packet = _fallback_after_ambiguous_trial_cs4(
        fallback, restore)
    a = host.arq
    assert not a.cfg.p3_cs4_parity

    # Ending or restoring the trial cannot bypass its remaining parity hold.
    for _ in range(arq.P3_CS4_PARITY_REPEATS - packet.cs4_repeats):
        cycle(host, 4)
        assert a._inflight is packet and packet.trial_from is None
        assert packet.delivery_uncertain and packet.ambiguous_trial_cs4
        assert seam.frames[-1][1:] == trial[1:]
        assert a.tx_acked_bytes == a.payload_ledger.confirmed == len(head)
        assert host.sent_total == host.wire_sent_total == len(head)
        assert packet.payload + bytes(a._outbuf) == message[len(head):]
    assert packet.cs4_repeats == arq.P3_CS4_PARITY_REPEATS
    a.on_host_abort()
    _assert_retained(host, message, peer_read=head)
    _assert_identical_counters(seam.frames)
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0 and retained['field'] == trial[2]
    assert retained['suffix'] == message[len(head) + len(trial[2]):]


@pytest.mark.parametrize('parity', [False, True])
@pytest.mark.parametrize('fallback', ['cs5', 'maxtry'])
@pytest.mark.parametrize('restore', [False, True], ids=['direct', 'restored'])
def test_ambiguous_trial_cs4_fallback_resolves_after_its_parity_hold(
        parity, fallback, restore):
    host, seam, message, head, trial, packet = _fallback_after_ambiguous_trial_cs4(
        fallback, restore, p3_cs4_parity=parity)
    a = host.arq
    for _ in range(arq.P3_CS4_PARITY_REPEATS - packet.cs4_repeats):
        cycle(host, 4)
        assert a._inflight is packet
        assert a.tx_acked_bytes == host.sent_total == len(head)
        assert seam.frames[-1][1:] == trial[1:]

    # Sticky ambiguity must not veto the guard's own capped acknowledgement.
    cycle(host, 4)
    confirmed = len(head) + len(trial[2])
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == confirmed
    assert host.sent_total == host.wire_sent_total == confirmed
    assert a._p3_unsettled is None
    assert a._inflight.seq == 1 and a._inflight.cs4_repeats == 0
    assert not a._inflight.ambiguous_trial_cs4
    assert a._inflight.payload + bytes(a._outbuf) == message[confirmed:]
    assert any('parity repeats -> taken as its acknowledgement' in line
               for line in host.log_lines)
    _assert_identical_counters([
        frame for frame in seam.frames if frame[1] & spec.STATUS_SEQ == packet.seq])


@pytest.mark.parametrize('trial_from,repeat', [(None, 2), (None, 4), (1, 2)])
@pytest.mark.parametrize('speed_down', [False, True])
def test_even_counter_without_ambiguous_trial_cs4_settles_on_following_ack(
        trial_from, repeat, speed_down):
    # The field must fit SL1 so an ordinary CS5 rejection need not re-cut it.
    message = b'field'
    host, seam = _sender(message, sl=2, seq=2, trial_from=trial_from,
                         p3_cs4_parity=True)
    a = host.arq
    packet = a._inflight
    cycle(host, repeat)
    if speed_down:
        cycle(host, 5)
        assert packet.trial_from is None
    cycle(host, 6)
    assert a._p3_unsettled is packet and packet.delivery_uncertain
    assert not packet.ambiguous_trial_cs4
    assert a._inflight.seq == 3 and a._inflight.sent_sl is not None
    assert a.tx_acked_bytes == host.sent_total == 0
    cycle(host, 2)

    # Without a trial's ambiguous CS4, the next ACK can confirm the field.
    assert a._p3_unsettled is None
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == len(message)
    assert host.sent_total == host.wire_sent_total == len(message)
    assert a._buffer_raw == 0 and a.state == arq.State.CONNECTED
    _assert_identical_counters(seam.frames)


def test_restored_even_trial_cs4_cannot_credit_unread_mail():
    host, seam, message, head, trial = _unread_even_trial(p3_cs6_restore=True)
    a = host.arq
    original = a._inflight
    assert original.trial_from == 1 and original.cs4_repeats == 1
    cycle(host, 6)
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        cycle(host, 6)
    assert seam.frames[-1] == trial
    assert a._inflight.trial_from == original.trial_from
    assert a._inflight.cs4_repeats == original.cs4_repeats
    assert a._inflight.ambiguous_trial_cs4 and original.ambiguous_trial_cs4
    cycle(host, 4)
    a.on_host_abort()

    # Restoring a counter cannot turn its ambiguous CS4 into proof of receipt.
    _assert_retained(host, message, peer_read=head)
    _assert_identical_counters(seam.frames)
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0 and retained['field'] == trial[2]
    assert retained['suffix'] == message[len(head) + len(trial[2]):]


def test_top_trial_cs4_maxtry_cs2_cannot_resend_delivered_suffix_as_c2():
    message = (bytes(range(32, 127)) * 3)[:284]
    host, seam = _sender(message, sl=6, seq=1, trial_from=5)
    a = host.arq
    assert seam.frames[0] == (6, 1, message)
    for _ in range(a.p3_max_try):
        cycle(host, 4)
    before_ack = len(seam.frames)
    cycle(host, 2)
    a.on_host_abort()

    # Valid CS4s can follow a full c1 read; a shorter duplicate loses its suffix.
    _assert_identical_counters(seam.frames)
    assert not any(payload for _, status, payload in seam.frames[before_ack:]
                   if status & spec.STATUS_SEQ == 2)
    assert a.tx_acked_bytes == len(message)
    _assert_retained(host, message, peer_read=message)


def test_even_trial_after_breakin_two_cs5s_retain_suffix_until_its_own_ack():
    message = bytes(range(32, 127))
    host, seam = _sender(message, sl=1, seq=0, breakin=True)
    a = host.arq
    breakin = seam.frames[-1][2]
    cycle(host, 4)
    first = seam.frames[-1]
    assert (first[0], first[1] & 3, len(first[2])) == (2, 1, 23)
    cycle(host, 4)
    trial = seam.frames[-1]
    assert (trial[0], trial[1] & 3, len(trial[2])) == (3, 2, 23)
    cycle(host, 5)
    cycle(host, 5)

    # Only c0/c1 were delivered; c2's rejected suffix still needs its own ACKs.
    delivered = breakin + first[2]
    omitted = trial[2][5:]
    assert len(omitted) == 18
    assert seam.frames[-1] == (1, 2, trial[2][:5])
    assert a._inflight.payload + bytes(a._outbuf) == message[len(delivered):]
    assert bytes(a._outbuf).startswith(omitted)
    assert a.tx_acked_bytes == host.sent_total == len(delivered)
    cycle(host, 1)
    delivered += trial[2][:5]
    assert a.tx_acked_bytes == host.sent_total == len(delivered)
    assert seam.frames[-1] == (1, 3, omitted[:5])

    for _ in range(len(message)):
        if not a._buffer_raw:
            break
        packet = a._inflight
        assert packet is not None and packet.payload
        assert packet.payload + bytes(a._outbuf) == message[len(delivered):]
        assert a.tx_acked_bytes == a.payload_ledger.confirmed == len(delivered)
        assert host.sent_total == host.wire_sent_total == len(delivered)
        assert a._buffer_raw == len(message) - len(delivered)
        accepted = packet.payload
        cycle(host, 1 if packet.seq % 2 == 0 else 2)
        delivered += accepted
        assert a.tx_acked_bytes == host.sent_total == len(delivered)
    assert delivered == message
    assert a.payload_ledger.confirmed == host.wire_sent_total == len(message)
    assert a._buffer_raw == 0 and not a._outbuf


def test_ambiguous_cs4_then_cs5_resends_the_counter_byte_identical():
    message = bytes(range(32, 127))
    host, seam = _sender(message, sl=2, seq=0, p3_cs4_parity=True)
    a = host.arq
    original = seam.frames[-1]
    assert original == (2, 0, message[:23])
    cycle(host, 4)
    cycle(host, 5)

    # The CS4 may acknowledge this field; CS5 cannot erase that possibility.
    assert a.speed_level == 1 and seam.frames == [original] * 3
    assert a.tx_acked_bytes == host.sent_total == 0
    assert a._inflight.payload + bytes(a._outbuf) == message
    cycle(host, 1)
    assert a.tx_acked_bytes == host.sent_total == len(original[2])
    assert seam.frames[-1] == (1, 1, message[23:28])
    a.on_host_abort()
    _assert_retained(host, message, peer_read=original[2])


@pytest.mark.parametrize('size', [4, 95])
@pytest.mark.parametrize('seq', [0, 1])
def test_ordinary_counter_bare_timeout_then_cs5_resends_byte_identical_until_ack(size, seq):
    message = bytes(range(32, 32 + size))
    host, seam = _sender(message, sl=2, seq=seq, speed_up_after=1000)
    a = host.arq
    packet = a._inflight
    original = seam.frames[-1]
    assert packet.trial_from is None and not packet.delivery_uncertain
    assert original == (2, seq, message[:23])
    a._rx_this_cycle = False
    host.tick()
    assert seam.frames == [original] * 2
    assert packet.delivery_uncertain
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
    assert host.sent_total == host.wire_sent_total == 0
    assert packet.payload + bytes(a._outbuf) == message
    assert a._buffer_raw == len(message)
    for _ in range(2):
        cycle(host, 5)
        # A later CS5 cannot disprove delivery before the unanswered slot.
        level = 1 if len(original[2]) <= a._payload_bytes(level=1) else 2
        assert a.speed_level == 1 and a._inflight is packet
        assert seam.frames[-1] == (level, seq, original[2])
        assert packet.delivery_uncertain
        assert packet.payload + bytes(a._outbuf) == message
        assert a._buffer_raw == len(message)
        assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
        assert host.sent_total == host.wire_sent_total == 0
    _assert_identical_counters(seam.frames)
    cycle(host, 1 if seq % 2 == 0 else 2)
    credited = len(original[2])
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == credited
    assert host.sent_total == host.wire_sent_total == credited
    assert a._buffer_raw == len(message) - credited
    if size > credited:
        assert seam.frames[-1] == (1, seq + 1, message[credited:credited + 5])
        assert a._inflight.payload + bytes(a._outbuf) == message[credited:]
    else:
        assert not a._outbuf


def _assert_top_trial_cs4_lost_reply_keeps_delivered_field(host, seam, message):
    a = host.arq
    original = seam.frames[-1]
    assert original == (6, 1, message)
    assert a.p3_max_try == 2 and a._inflight.sent_at_level == 1
    assert a._inflight.trial_from == 5
    cycle(host, 4)
    assert seam.frames[-1] == original and a._inflight.sent_at_level == 2
    host.tick()
    assert a.speed_level == 5 and a.tx_acked_bytes == 0
    before_ack = len(seam.frames)
    cycle(host, 2)
    a.on_host_abort()

    # Losing the reply cannot make a delivered c1 suffix new data under c2.
    _assert_identical_counters(seam.frames)
    assert not any(payload for _, status, payload in seam.frames[before_ack:]
                   if status & spec.STATUS_SEQ == 2)
    assert a.tx_acked_bytes == len(message)
    _assert_retained(host, message, peer_read=message)


def test_top_trial_cs4_lost_reply_maxtry_cs2_cannot_resend_delivered_suffix_as_c2():
    message = (bytes(range(32, 127)) * 3)[:284]
    host, seam = _sender(message, sl=6, seq=1, trial_from=5)
    _assert_top_trial_cs4_lost_reply_keeps_delivered_field(host, seam, message)


def test_restored_odd_top_trial_cs4_lost_reply_maxtry_cs2_keeps_delivered_field():
    message = (bytes(range(32, 127)) * 3)[:284]
    host, seam = _sender(message, sl=6, seq=1, trial_from=5,
                         p3_cs6_restore=True)
    a = host.arq
    cycle(host, 4)
    cycle(host, 6)
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        cycle(host, 6)
    assert a._inflight is a._cs6_restored and not a.cycle_long
    assert a._inflight.trial_from is None and a._inflight.cs4_repeats == 0
    assert a._inflight.sent_sl == 6 and a._inflight.delivery_uncertain
    original = seam.frames[-1]
    cycle(host, 4)
    host.tick()
    # An odd restore must not restart MAXTry; silence can still hide its ACK.
    assert a.speed_level == 6 and a._inflight.sent_at_level > a.p3_max_try
    assert seam.frames[-1] == original and a.tx_acked_bytes == 0
    cycle(host, 5)
    assert a.speed_level == 5 and seam.frames[-1] == original
    before_ack = len(seam.frames)
    cycle(host, 2)
    a.on_host_abort()
    _assert_identical_counters(seam.frames)
    assert not any(payload for _, status, payload in seam.frames[before_ack:]
                   if status & spec.STATUS_SEQ == 2)
    assert a.tx_acked_bytes == len(message)
    _assert_retained(host, message, peer_read=message)


def test_top_trial_cs4_fallback_keeps_field_through_naks_and_later_restore():
    message = (bytes(range(32, 127)) * 3)[:284]
    host, seam = _sender(message, sl=6, seq=1, trial_from=5,
                         p3_cs6_restore=True)
    a = host.arq
    original = seam.frames[-1]
    cycle(host, 4)
    host.tick()
    assert a.speed_level == 5 and a._inflight.trial_from is None
    for cs in (5, 1):
        cycle(host, cs)
        assert seam.frames[-1] == original
        assert a._inflight.delivery_uncertain and a.tx_acked_bytes == 0
    cycle(host, 6)
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        cycle(host, 6)
    assert a._inflight is a._cs6_restored and not a.cycle_long
    assert a._inflight.delivery_uncertain and seam.frames[-1] == original
    host.tick()
    cycle(host, 5)
    assert seam.frames[-1] == original and a.tx_acked_bytes == 0
    assert a._inflight.payload + bytes(a._outbuf) == message
    cycle(host, 2)
    assert a.tx_acked_bytes == host.sent_total == len(message)
    a.on_host_abort()
    _assert_identical_counters(seam.frames)
    _assert_retained(host, message, peer_read=message)


def test_even_trial_after_breakin_two_cs5s_cannot_recut_counter():
    message = bytes(range(32, 127))
    host, seam = _sender(message, sl=1, seq=0, breakin=True)
    a = host.arq
    breakin = seam.frames[-1][2]
    cycle(host, 4)
    first = seam.frames[-1]
    assert (first[0], first[1] & 3, len(first[2])) == (2, 1, 23)
    cycle(host, 4)
    trial = seam.frames[-1]
    assert (trial[0], trial[1] & 3, len(trial[2])) == (3, 2, 23)
    # An unread answer may hide delivery before either later CS5.
    a.note_unreadable_answer(answer=True)
    cycle(host, 5)
    cycle(host, 5)
    a.on_host_abort()

    # Returning past the previous level must preserve any field the peer holds.
    _assert_identical_counters(seam.frames)
    _assert_retained(host, message, peer_read=breakin + first[2])
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 2 and retained['field'] == trial[2]
    assert retained['suffix'] == message[len(breakin) + len(first[2]) + len(trial[2]):]


def test_restored_odd_trial_cs4_cannot_recut_or_resend_delivered_suffix():
    message = (bytes(range(32, 127)) * 3)[:284]
    host, seam = _sender(message, sl=6, seq=1, trial_from=5,
                         p3_cs6_restore=True)
    a = host.arq
    trial = seam.frames[0]
    assert (trial[0], trial[1] & spec.STATUS_SEQ, trial[2]) == (6, 1, message)
    cycle(host, 4)
    cycle(host, 6)
    assert a._p3_unsettled.payload == message
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        cycle(host, 6)
    assert seam.frames[-1] == trial and not a.cycle_long
    restored = len(seam.frames) - 1
    cycle(host, 4)
    cycle(host, 4)
    cycle(host, 2)

    # A peer that delivered c1 discards its repeats but delivers a suffix on c2.
    repeats = [frame for frame in seam.frames[restored:]
               if frame[1] & spec.STATUS_SEQ == 1]
    resent = [frame for frame in seam.frames[restored:]
              if frame[1] & spec.STATUS_SEQ != 1 and frame[2]]
    assert (repeats, resent) == ([trial] * 3, [])
