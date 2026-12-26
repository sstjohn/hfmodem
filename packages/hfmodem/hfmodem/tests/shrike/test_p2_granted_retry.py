# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 2026-09-20 23:25Z: repeated 0x6A9 is not silence.

The first response at 7.36 s opened P2. Subsequent slots were 0x6A9,
unread, 0x6A9, 0x6A9 (8.61/9.86/11.11/12.36 s). The granting station reads
PACTOR-2 only, so the entry stands for as long as it asks.
This is a replay of decoded events, not an independent waveform decode.
"""
from hfmodem.shrike import arq, onair, pactor1
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.test_p2_policy import grant, linked
from hfmodem.tests.shrike.test_p3_offer import cs_event


def granted():
    host, seam = linked()
    host.on_rx_event(grant(pactor1.CS_6A9))
    host.tick()
    assert host.protocol is Protocol.PACTOR2
    return host, seam


def repeat(host):
    host.on_rx_event(grant(pactor1.CS_6A9))
    host.tick()


def test_ws8eoc_recorded_reply_sequence_keeps_the_p2_entry_alive():
    host, seam = granted()
    packet = host.arq._inflight
    for received in (True, False, True, True):
        if received:
            host.on_rx_event(grant(pactor1.CS_6A9))
        host.tick()
    assert host.protocol is Protocol.PACTOR2
    assert host.arq._inflight is packet
    assert host.arq._upgrade_requests == 3
    assert host.arq._unanswered_upgrade == 0
    assert not any('silence rule' in line for line in host.log_lines)
    assert not seam.p3


def test_p2_repeated_grants_keep_the_entry_without_acking_data():
    host, seam = granted()
    host.arq.on_host_data(b'pending mail')
    queued = bytes(host.arq._outbuf)
    packet, entry = host.arq._inflight, seam.packets[-1]
    for _ in range(3 * arq.ENTRY_GRANT_CYCLES):
        keyed = len(seam.packets)
        repeat(host)
        assert host.protocol is Protocol.PACTOR2 and host.arq.p2_entry_pending
        assert seam.packets[keyed:] == [entry]
        assert host.arq._inflight is packet
        assert bytes(host.arq._outbuf) == queued
    host.on_rx_event(cs_event(arq.CS_ACK, Protocol.PACTOR2))
    assert not host.arq.upgrade_unanswered and host.arq.state is arq.State.CONNECTED


def test_p2_entry_ends_on_an_empty_channel_and_not_in_pactor1():
    host, seam = granted()
    for _ in range(arq.ENTRY_PEER_QUIET_CYCLES):
        assert host.protocol is Protocol.PACTOR2 and host.arq.state is arq.State.CONNECTED
        host.arq.note_entry_window_observed()
        host.tick()
    assert host.arq.state is arq.State.DISCONNECTED
    assert not host.arq.said_goodbye


def test_unmeasured_windows_never_end_the_p2_entry():
    host, _ = granted()
    for _ in range(2 * arq.P1_LINK_TIMEOUT_CYCLES):
        host.tick()
    assert host.protocol is Protocol.PACTOR2 and host.arq.state is arq.State.CONNECTED


def test_a_peer_answering_the_p2_entry_in_pactor1_is_followed_there():
    host, _ = granted()
    for _ in range(arq.UPGRADE_SILENCE_CYCLES):
        assert host.protocol is Protocol.PACTOR2
        host.on_rx_event(cs_event(pactor1.CS_ACK_A, Protocol.PACTOR1))
        host.tick()
    assert host.protocol is Protocol.PACTOR1 and host.arq.state is arq.State.CONNECTED


def test_p2_ack_confirms_the_entry_and_ends_the_upgrade_budget():
    host, _ = granted()
    repeat(host)
    host.on_rx_event(cs_event(arq.CS_ACK, Protocol.PACTOR2))
    assert host.protocol is Protocol.PACTOR2
    assert not host.arq.upgrade_unanswered
    assert not host.arq._upgrade_granted


def test_abort_and_reconnect_reset_grant_provenance():
    host, _ = granted()
    assert host.arq._upgrade_granted
    host.arq.on_host_abort()
    assert not host.arq._upgrade_granted


def test_native_p2_keyings_are_reported_even_after_fallback():
    grid = onair._MasterGrid(0, round(1.25 * onair.FS), 0,
                            packet_n=round(.960 * onair.FS),
                            cs_n=round(.120 * onair.FS),
                            d_max_n=onair._d_max_n(1.25, .04))
    assert 'NO ENTRY PACKET WAS KEYED' in grid.entry_verdict()
    for cycle in range(6, 10):
        grid.cycles = grid.keyed_slot = cycle
        grid.keying(Protocol.PACTOR2, extent_n=round(.833 * onair.FS))
    grid.keying(Protocol.PACTOR1)
    verdict = grid.entry_verdict()
    assert 'PACTOR-2 WAS KEYED: 4 burst(s), first in cycle 6' in verdict
    assert 'NO ENTRY PACKET' not in verdict
    assert 'entry-position diagnostic does not apply' in verdict
