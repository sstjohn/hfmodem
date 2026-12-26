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
    size = 36 if config.get('p3_cs4_parity') else 116
    assert (trial[0], trial[1] & 3, len(trial[2])) == (2, 0, size)
    cycle(host, 4)
    # The CS4 over the trial shows it unread: it goes out again, uncredited.
    assert seam.frames[-1] == trial
    assert host.arq.tx_acked_bytes == host.sent_total == len(head)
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


def _returned(trial, level=1):
    """The field an unread trial comes back with, one level down."""
    return level, trial[1], trial[2][:36]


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


def test_even_trial_cs4_then_cs6_keyed_c1_cs2_credits_the_repeated_trial():
    host, seam, message, head, trial = _unread_even_trial()
    a = host.arq
    packet = a._inflight
    assert not packet.delivery_uncertain
    cycle(host, 6)
    assert a._p3_unsettled is packet
    assert (a._inflight.seq, a._inflight.sent_sl) == (1, 2)
    assert a.tx_acked_bytes == host.sent_total == len(head)
    follow = seam.frames[-1][2]
    cycle(host, 2)
    a.on_host_abort()

    # The CS6 answers the trial's second copy, and c1's own word settles it.
    credited = len(head) + len(trial[2]) + len(follow)
    assert a.tx_acked_bytes == credited
    _assert_retained(host, message, peer_read=message[:credited])
    _assert_identical_counters(seam.frames)
    assert a.transfer_unconfirmed['counter'] == 2


def test_even_trial_cs4_cs5_cs6_keyed_c1_cs2_credits_the_resent_field():
    host, seam, message, head, trial = _unread_even_trial()
    a = host.arq
    packet = a._inflight
    assert packet.trial_from == 1 and packet.cs4_repeats == 1
    assert not packet.delivery_uncertain
    cycle(host, 5)
    assert a._inflight is packet and packet.trial_from is None
    assert not packet.delivery_uncertain
    assert seam.frames[-1] == _returned(trial)
    assert a.tx_acked_bytes == host.sent_total == len(head)
    cycle(host, 6)
    assert a._p3_unsettled is packet and packet.delivery_uncertain
    assert a._inflight.seq == 1 and a._inflight.sent_sl is not None
    assert seam.frames[-1][1] & spec.STATUS_SEQ == 1 and seam.frames[-1][2]
    assert a.tx_acked_bytes == host.sent_total == len(head)
    follow = seam.frames[-1][2]
    cycle(host, 2)

    # The CS6 answers the copy sent at the level the peer reads.
    credited = len(head) + len(packet.payload) + len(follow)
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == credited
    assert host.sent_total == host.wire_sent_total == credited
    a.on_host_abort()
    _assert_retained(host, message, peer_read=message[:credited])
    _assert_identical_counters([f for f in seam.frames if f != trial])
    assert a.transfer_unconfirmed['counter'] == 2


def test_unread_even_trial_cs4s_and_its_return_cannot_credit_unread_mail():
    host, seam, message, head, trial = _unread_even_trial()
    a = host.arq
    packet = a._inflight
    assert not a.cfg.p3_cs4_parity

    # A CS4 that follows a CS4 acknowledges nothing and keeps the trial at its
    # level; counter 3's CS2 returns it, as unread as before.
    for cs, level in ((4, 2), (4, 2), (4, 2), (4, 2), (2, 1)):
        cycle(host, cs)
        assert a._inflight is packet and not packet.delivery_uncertain
        assert seam.frames[-1] == (trial if cs == 4 else _returned(trial))
        assert a.tx_acked_bytes == a.payload_ledger.confirmed == len(head)
        assert host.sent_total == host.wire_sent_total == len(head)
        assert packet.payload + bytes(a._outbuf) == message[len(head):]
        assert (packet.trial_from, a.speed_level) == ((1, 2) if cs == 4 else (None, 1))
    a.on_host_abort()
    _assert_retained(host, message, peer_read=head)
    _assert_identical_counters([f for f in seam.frames if f != trial])
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0 and retained['field'] == trial[2][:36]
    assert retained['suffix'] == message[len(head) + 36:]


def _fallback_after_trial_cs4(fallback, restore, **config):
    host, seam, message, head, trial = _unread_even_trial(
        p3_cs6_restore=restore, **config)
    a = host.arq
    packet = a._inflight
    assert packet.trial_from == 1 and packet.cs4_repeats == 1
    assert not packet.delivery_uncertain
    cycle(host, 5 if fallback == 'cs5' else 2)
    assert a._inflight is packet and packet.trial_from is None
    assert a.speed_level == 1 and seam.frames[-1] == _returned(trial)
    assert not packet.delivery_uncertain
    assert a.tx_acked_bytes == host.sent_total == len(head)
    if restore:
        cycle(host, 6)
        assert a._p3_unsettled is packet
        for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
            cycle(host, 6)
        packet = a._inflight
        assert packet is a._cs6_restored and packet.trial_from is None
        assert packet.cs4_repeats == 0 and packet.delivery_uncertain
        assert seam.frames[-1][1:] == _returned(trial)[1:]
        assert a.tx_acked_bytes == host.sent_total == len(head)
    return host, seam, message, head, trial, packet


@pytest.mark.parametrize('fallback', ['cs5', 'maxtry'])
@pytest.mark.parametrize('restore', [False, True], ids=['direct', 'restored'])
def test_even_trial_cs4_fallback_cs4_acknowledges_the_resent_field(fallback, restore):
    host, seam, message, head, trial, packet = _fallback_after_trial_cs4(
        fallback, restore)
    a = host.arq
    assert not a.cfg.p3_cs4_parity

    # Back on the level it reads, the peer's CS4 follows another word.
    cycle(host, 4)
    confirmed = len(head) + 36
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == confirmed
    assert host.sent_total == host.wire_sent_total == confirmed
    climbed = a._inflight
    assert (climbed.seq, climbed.sl, climbed.trial_from) == (1, 2, 1)
    assert climbed.payload + bytes(a._outbuf) == message[confirmed:]
    cycle(host, 4)
    assert a._inflight is climbed and a.tx_acked_bytes == confirmed
    a.on_host_abort()
    _assert_retained(host, message, peer_read=message[:confirmed])
    _assert_identical_counters([
        frame for frame in seam.frames
        if frame[1] & spec.STATUS_SEQ == packet.seq and frame != trial])
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 1 and retained['field'] == climbed.payload


@pytest.mark.parametrize('fallback', ['cs5', 'maxtry'])
@pytest.mark.parametrize('restore', [False, True], ids=['direct', 'restored'])
def test_even_trial_cs4_fallback_parity_hold_resolves_on_its_cap(fallback, restore):
    host, seam, message, head, trial, packet = _fallback_after_trial_cs4(
        fallback, restore, p3_cs4_parity=True)
    a = host.arq
    # P3-DESC-1217: a CS5 arms CS1 independently of VH; a subsequent CS6
    # acceptance alternates it, including when its field is later restored.
    repeat = 1 if fallback == 'cs5' and restore else 2
    # A plain repeat between them makes each CS4 a first one, which the flag holds.
    for _ in range(arq.P3_CS4_PARITY_REPEATS):
        for cs in (4, repeat):
            cycle(host, cs)
            assert a._inflight is packet and packet.delivery_uncertain
            assert a.tx_acked_bytes == host.sent_total == len(head)
            assert seam.frames[-1][1:] == trial[1:]
    assert packet.cs4_repeats == arq.P3_CS4_PARITY_REPEATS

    cycle(host, 4)
    confirmed = len(head) + len(trial[2])
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == confirmed
    assert host.sent_total == host.wire_sent_total == confirmed
    assert a._p3_unsettled is None
    assert a._inflight.seq == 1 and a._inflight.cs4_repeats == 0
    assert a._inflight.payload + bytes(a._outbuf) == message[confirmed:]
    assert any('parity repeats -> taken as its acknowledgement' in line
               for line in host.log_lines)
    _assert_identical_counters([
        frame for frame in seam.frames if frame[1] & spec.STATUS_SEQ == packet.seq])


@pytest.mark.parametrize('trial_from,repeat', [(None, 2), (None, 4), (1, 2), (1, 4)])
@pytest.mark.parametrize('speed_down', [False, True])
def test_even_counter_settles_on_following_ack(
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
    assert a._inflight.seq == 3 and a._inflight.sent_sl is not None
    assert a.tx_acked_bytes == host.sent_total == 0
    cycle(host, 2)

    # The next counter's ACK confirms the field, a trial's CS4 before it or not.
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
    assert a._inflight.delivery_uncertain
    for cs in (4, 4, 4, 2):
        cycle(host, cs)
        assert seam.frames[-1] == (trial if cs == 4 else _returned(trial))
        assert a.tx_acked_bytes == host.sent_total == len(head)
    a.on_host_abort()

    # Restoring a counter cannot turn a CS4 over it into proof of receipt.
    _assert_retained(host, message, peer_read=head)
    _assert_identical_counters([f for f in seam.frames if f != trial])
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0 and retained['field'] == trial[2][:36]
    assert retained['suffix'] == message[len(head) + 36:]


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
    message = bytes(range(32, 127)) * 4
    host, seam = _sender(message, sl=1, seq=3, breakin=True)
    a = host.arq
    breakin = seam.frames[-1][2]
    cycle(host, 4)
    opener = seam.frames[-1]
    assert (opener[0], opener[1] & 3, len(opener[2])) == (3, 0, 59)
    # A trial takes its own parity word; the CS4 after that asks for SL4.
    cycle(host, 1)
    first = seam.frames[-1]
    assert (first[0], first[1] & 3, len(first[2])) == (3, 1, 59)
    cycle(host, 4)
    trial = seam.frames[-1]
    assert (trial[0], trial[1] & 3, len(trial[2])) == (4, 2, 122)
    cycle(host, 5)
    cycle(host, 5)
    # P3-DESC-1217: the second CS5 repeats SL3; the sixth reaches SL2.
    assert seam.frames[-1] == (3, 2, trial[2][:59])
    assert a.tx_acked_bytes == len(breakin + opener[2] + first[2])
    for _ in range(4):
        cycle(host, 5)

    # Only c3/c0/c1 were delivered; c2's rejected suffix still needs its own ACKs.
    delivered = breakin + opener[2] + first[2]
    omitted = trial[2][23:]
    assert len(omitted) == 99
    assert seam.frames[-1] == (2, 2, trial[2][:23])
    assert a._inflight.payload + bytes(a._outbuf) == message[len(delivered):]
    assert bytes(a._outbuf).startswith(omitted)
    assert a.tx_acked_bytes == host.sent_total == len(delivered)
    cycle(host, 1)
    delivered += trial[2][:23]
    assert a.tx_acked_bytes == host.sent_total == len(delivered)
    assert seam.frames[-1] == (2, 3, omitted[:23])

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
    # Class B P3-CS5-1218: explicit CS5 re-cuts; it credits no bytes.
    assert a.speed_level == 1 and seam.frames == [original] * 2 + [(1, 0, message[:5])]
    assert a.tx_acked_bytes == host.sent_total == 0
    assert a._inflight.payload + bytes(a._outbuf) == message
    cycle(host, 1)
    assert a.tx_acked_bytes == host.sent_total == 5
    assert seam.frames[-1] == (1, 1, message[5:10])
    a.on_host_abort()
    _assert_retained(host, message, peer_read=original[2][:5])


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
        # Class B P3-CS5-1218: retain the exact lower prefix and suffix.
        assert a.speed_level == 1 and a._inflight is packet
        assert seam.frames[-1] == (1, seq, original[2][:5])
        assert packet.delivery_uncertain
        assert packet.payload + bytes(a._outbuf) == message
        assert a._buffer_raw == len(message)
        assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
        assert host.sent_total == host.wire_sent_total == 0
    assert all(original[2].startswith(payload) for _, _, payload in seam.frames)
    # Class B P3-CS5-1218: the lower field takes CS1 and settles its prefix.
    cycle(host, 1)
    credited = min(5, len(original[2]))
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
    assert a._inflight.trial_from == 5 and a._inflight.cs4_repeats == 0
    assert a._inflight.sent_sl == 6 and a._inflight.delivery_uncertain
    original = seam.frames[-1]
    cycle(host, 4)
    host.tick()
    # The restored trial takes its MAXTry return; silence can still hide its
    # ACK, so the field stays whole at the level it was keyed.
    assert a.speed_level == 5 and a._inflight.trial_from is None
    assert seam.frames[-1] == original and a.tx_acked_bytes == 0
    cycle(host, 5)
    # Class B P3-CS5-1218: a later CS5 is an independent physical descent.
    capacity = a._payload_bytes(level=4)
    lower = (4, original[1], message[:capacity])
    assert a.speed_level == 4 and seam.frames[-1] == lower
    assert a._inflight.payload + bytes(a._outbuf) == message
    before_ack = len(seam.frames)
    # P3-DESC-1217: the intervening ordinary CS5 arms CS1, despite odd c1.
    cycle(host, 1)
    a.on_host_abort()
    assert all(message.startswith(payload) for _, _, payload in seam.frames[:before_ack])
    assert seam.frames[before_ack:][-1] == (4, 2, message[capacity:2*capacity])
    assert a.tx_acked_bytes == capacity
    _assert_retained(host, message, peer_read=message[:capacity])


def test_top_trial_cs4_fallback_keeps_field_through_naks_and_later_restore():
    message = (bytes(range(32, 127)) * 3)[:284]
    host, seam = _sender(message, sl=6, seq=1, trial_from=5,
                         p3_cs6_restore=True)
    a = host.arq
    original = seam.frames[-1]
    cycle(host, 4)
    host.tick()
    assert a.speed_level == 5 and a._inflight.trial_from is None
    # P3-DESC-1217: after CS5, CS2 repeats this odd field and CS1 accepts it.
    # Class B P3-CS5-1218: CS5 cuts the field, later restoration holds that cut.
    capacity = a._payload_bytes(level=4)
    lower = (4, original[1], message[:capacity])
    for cs in (5, 2):
        cycle(host, cs)
        assert seam.frames[-1] == lower
        assert a._inflight.delivery_uncertain and a.tx_acked_bytes == 0
    cycle(host, 6)
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        cycle(host, 6)
    assert a._inflight is a._cs6_restored and not a.cycle_long
    assert a._inflight.delivery_uncertain and seam.frames[-1] == lower
    host.tick()
    cycle(host, 5)
    # Restoring the trial starts another descent episode at the restored level.
    capacity = a._payload_bytes(level=3)
    assert seam.frames[-1] == (3, original[1], message[:capacity]) and a.tx_acked_bytes == 0
    assert a._inflight.payload + bytes(a._outbuf) == message
    cycle(host, 1)
    assert a.tx_acked_bytes == host.sent_total == capacity
    a.on_host_abort()
    assert all(message.startswith(payload) for _, status, payload in seam.frames if status & 3 == 1)
    _assert_retained(host, message, peer_read=message[:capacity])


def test_even_trial_after_breakin_two_cs5s_keep_its_field_and_suffix():
    message = bytes(range(32, 127)) * 4
    host, seam = _sender(message, sl=1, seq=3, breakin=True)
    a = host.arq
    breakin = seam.frames[-1][2]
    cycle(host, 4)
    opener = seam.frames[-1]
    assert (opener[0], opener[1] & 3, len(opener[2])) == (3, 0, 59)
    # A trial takes its own parity word; the CS4 after that asks for SL4.
    cycle(host, 1)
    first = seam.frames[-1]
    assert (first[0], first[1] & 3, len(first[2])) == (3, 1, 59)
    cycle(host, 4)
    trial = seam.frames[-1]
    assert (trial[0], trial[1] & 3, len(trial[2])) == (4, 2, 122)
    # An unread answer may hide delivery before either later CS5.
    a.note_unreadable_answer(answer=True)
    cycle(host, 5)
    cycle(host, 5)
    a.on_host_abort()

    # A CS5 cuts the field to the level it asks for, and the rest is held behind.
    assert seam.frames[-1] == (3, 2, trial[2][:59])
    delivered = breakin + opener[2] + first[2]
    _assert_retained(host, message, peer_read=delivered)
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 2 and retained['field'] == trial[2][:59]
    assert retained['suffix'] == message[len(delivered) + 59:]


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
