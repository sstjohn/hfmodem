# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CS4 advances either parity below the top, with parity protection on trials."""
import pytest

from hfmodem.shrike import arq, onair
from hfmodem.tests.shrike.p3_arq_support import control, sender
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle, keyed, recorded, scene
from hfmodem.tests.shrike.test_p3_trial_fallback_1116 import HEAD, TAIL, long_frames


def ws8eoc(**cfg):
    # Replaying only the first CS4 avoids feeding answers to duplicates that
    # the corrected ISS never sends. The 626-byte watermark and 425 bytes
    # already acknowledged (:751) leave 165 queued behind the 36-byte field.
    # operator-data/working/onair-20261126T141621235264Z-f75a7340-b149-498c-a43b-ca653e40b819/
    # pactor-current-ws8eoc-80-force-20261126T141620Z--f75a7340-b149-498c-a43b-ca653e40b819.log
    # :744 seq=0 SL1; :755/:773 CS4; :762/:780 repeats; :791 CS1 ACK.
    words, fields = recorded('20261126T141620Z', 744, 791)
    assert words == [(755, 4), (773, 4), (791, 1)]
    assert fields == [(744, 1, 0, 0, 36), (762, 1, 0, 0, 36), (780, 1, 0, 0, 36)]
    host, seam = scene('WS8EOC', sl=1, seq=0, sent=36, queued=165, **cfg)
    return host, seam, words


def test_ws8eoc_f75a7340_default_cs4_acknowledges_seq0_and_climbs():
    host, seam, words = ws8eoc()
    original = seam.frames[0][2]
    cycle(host, words[0][1])
    assert keyed(seam) == [(1, 0, 36), (2, 1, 116)]
    assert host.arq.tx_seq == 1
    assert host.arq.speed_level == 2
    assert host.arq.tx_acked_bytes == len(original)
    assert host.arq._inflight.trial_from == 1
    assert not any('is no acknowledgement' in line for line in host.log_lines)


def test_corpus_k4msu_bde20ee7_default_cs4_matches_stock_even_counter_advance():
    # This stock ISS is one of A5's 77 even-counter climbs, so its next
    # readable field pins ACK semantics independently of our ISS's policy.
    # working/p3-deepdive-1110/recordings/census/packet-opportunities.csv.gz
    # operator-data/working/onair-20261027T044541374673Z-bde20ee7-b757-43de-b25c-2cb44a714cbb/
    # pactor-current-k4msu-80-sense-20261027T044541Z--bde20ee7-b757-43de-b25c-2cb44a714cbb.log
    # :531 RX SL2 short seq=0 23B; :542 TX CS4; :553 RX SL3 short seq=1 1B.
    host, seam = scene('K4MSU', sl=2, seq=0, sent=23, queued=1, long_cycle=False)
    cycle(host, 4)
    assert keyed(seam) == [(2, 0, 23), (3, 1, 1)]
    assert host.arq.tx_seq == 1
    assert host.arq.speed_level == 3
    assert host.arq.tx_acked_bytes == 23
    assert host.arq._inflight.trial_from == 2


def test_p3_cs4_parity_flag_retains_even_counter_repeats():
    parser = onair.build_parser()
    assert parser.parse_args([]).p3_cs4_parity is False
    assert parser.parse_args(['--no-p3-cs4-parity']).p3_cs4_parity is False
    args = parser.parse_args(['--p3-cs4-parity'])
    assert args.p3_cs4_parity is True
    host, seam, words = ws8eoc(p3_cs4_parity=args.p3_cs4_parity)
    original = seam.frames[0]
    for _, cs in words[:2]:
        cycle(host, cs)
        assert seam.frames[-1] == original
        assert host.arq.tx_seq == 0
        assert host.arq.speed_level == 1
        assert host.arq.tx_acked_bytes == 0
    assert keyed(seam) == [(1, 0, 36)] * 3
    cycle(host, words[2][1])
    assert keyed(seam)[-1] == (1, 1, 36)
    assert host.arq.tx_acked_bytes == 36


def unread_sl2_trial(*, suffix=b'', long_cycle=True):
    head = HEAD if long_cycle else HEAD[:5]
    message = head + TAIL + suffix
    host, seam = sender(enabled=False, payload=message)
    if long_cycle:
        long_frames(seam)
    a = host.arq
    assert a.cfg.p3_cs4_parity is False
    a.dxcall = 'K4MSU'
    a._cycle_long = long_cycle
    a._outbuf = bytearray(TAIL + suffix)
    a._buffer_raw = len(message)
    a._inflight = arq._Packet(0x23 if long_cycle else 0x03, head, 1,
                             sent_sl=1, sent_at_level=1, offered=True)
    a._next_seq = 4
    seam.frames.append((1, a._inflight.status, head))
    control(host, 4)
    assert (a.tx_seq, a.speed_level, a._inflight.trial_from) == (0, 2, 1)
    return host, seam, message


@pytest.mark.parametrize('answer', [4, 2], ids=['second-cs4', 'keyed-counter1-cs2'])
def test_unread_even_trial_is_never_credited_by_following_control(answer):
    host, seam, message = unread_sl2_trial(suffix=b'x' * 200)
    a = host.arq
    trial = seam.frames[-1]
    cycle(host, 4)
    # A later keyed counter makes CS2 look like an ACK, bypassing the
    # unkeyed-answer recovery; it still cannot prove the trial was read.
    assert a._inflight.sent_sl is not None
    cycle(host, answer)
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == len(HEAD)
    assert host.sent_total == host.wire_sent_total == len(HEAD)
    assert a.tx_seq == 0 and a._p3_unsettled is None
    assert seam.frames[-1] == (2 if answer == 4 else 1, trial[1], trial[2])
    assert HEAD + a._inflight.payload + bytes(a._outbuf) == message


def test_abort_after_even_trial_cs4_retains_trial_and_host_suffix():
    host, seam, message = unread_sl2_trial(suffix=b'x' * 200)
    a = host.arq
    trial = seam.frames[-1]
    control(host, 4)
    a.on_host_abort()
    retained = a.transfer_unconfirmed
    assert retained is not None
    assert retained['field'] + retained['suffix'] == retained['host_unconfirmed']
    assert retained['counter'] == 0 and retained['sl'] == 2
    assert retained['field'] == trial[2]
    assert HEAD + retained['host_unconfirmed'] == message
    assert retained['host_confirmed'] == a.tx_acked_bytes == len(HEAD)
    assert host.sent_total == host.wire_sent_total == len(HEAD)


@pytest.mark.parametrize('cs4s', [0, 5], ids=['repeat-maxtry', 'cs4s-then-repeat'])
def test_failed_even_sl2_trial_falls_back_with_byte_identical_field(cs4s):
    host, seam, message = unread_sl2_trial(long_cycle=False)
    a = host.arq
    trial = seam.frames[-1]
    # CS4s spend no MAXTry, however many; the copies they drew do count, so
    # counter 3's CS2 behind them returns the trial at once.
    for _ in range(cs4s):
        control(host, 4)
        assert seam.frames[-1] == trial
        assert (a.speed_level, a._inflight.trial_from) == (2, 1)
    for _ in range(1 if cs4s else a.p3_max_try):
        control(host, 2)
    assert a.speed_level == 1 and a.tx_seq == 0
    assert a._inflight.trial_from is None
    assert seam.frames[-1] == (1, trial[1], trial[2])
    assert all(status == trial[1] and field == trial[2]
               for _, status, field in seam.frames[1:])
    assert len(trial[2]) == 5
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 5
    assert message[:5] + a._inflight.payload + bytes(a._outbuf) == message


def test_k4msu_1116_2242_default_preserves_mail_integrity():
    host, seam, message = unread_sl2_trial()
    a = host.arq

    # The replay's CS2s at 79.13 and 82.88 s still await counter 0: the
    # CS4 over its SL2 trial cannot prove the peer read the proposal's tail.
    peer_read = HEAD

    def assert_integrity(moment):
        credited = a.tx_acked_bytes
        assert 0 <= credited <= len(peer_read), (moment, credited, peer_read)
        assert a.payload_ledger.confirmed == credited, moment
        assert host.sent_total == host.wire_sent_total == credited, moment
        retained = a.transfer_unconfirmed
        if retained is not None:
            pending = retained['field'] + retained['suffix']
            if 'host_unconfirmed' in retained:
                assert retained['host_unconfirmed'] == pending, moment
        else:
            pending = b''.join(packet.payload for packet in
                               (a._p3_unsettled, a._inflight) if packet is not None)
            pending += bytes(a._outbuf)
            assert a.payload_ledger.unconfirmed == pending, moment
        assert message[:credited] == peer_read[:credited], moment
        assert message[:credited] + pending == message, (moment, credited, pending)
        if credited == len(message):
            assert peer_read == message, moment
        else:
            assert pending, moment

    assert seam.frames[-1] == (2, 0x00, TAIL)
    assert_integrity('71.63 s CS4')
    control(host, 4)
    assert_integrity('75.38 s CS4 over unread trial')

    # Closing before the later CS2s prevents recovery from hiding a retained
    # trial missing from field/suffix while host_unconfirmed still includes it.
    a.on_host_abort()
    assert_integrity('link closed')
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0
    assert retained['field'] == TAIL and retained['suffix'] == b''
    assert retained['host_unconfirmed'] == TAIL
