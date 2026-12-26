# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Closing a caller on either side of the first PACTOR-1 key."""

import pytest

from hfmodem.shrike import onair, pactor1, ptc, spec, station_runtime
from hfmodem.tests.shrike.p3_arq_support import cs_event
from hfmodem.tests.shrike.test_p2_policy import grant


def caller(tmp_path, level):
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, drive=.3)
    tx._tx = lambda *args, **kwargs: None
    host = ptc.PtcHost(tx, mycall='W9SSJ')
    tx.attach(host)
    host.settings['MYLEVEL'] = str(level)
    station_runtime._apply_level(host, tx)
    host.p4_after_first_ack = level == 4
    host.arq.on_host_connect('W9SSJ', 'N0CALL')
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    return host, tx


@pytest.mark.parametrize('level', [2, 3, 4])
def test_close_before_first_key_needs_an_ordinary_ack(tmp_path, level):
    host, tx = caller(tmp_path, level)
    a = host.arq
    a.on_host_data(b'73 from the caller.\r')
    a.on_host_disconnect()
    host.tick()
    assert tx.p1_announcement_sent == 0
    assert a._inflight.payload == b'1w9ssj\r73 from the c'
    host.on_rx_event(cs_event(pactor1.CS_ACK_B))
    host.tick()
    assert tx.p1_announcement_sent == 0
    assert a._inflight.payload == b'aller.\r'
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    host.tick()
    assert a.said_goodbye and tx.p1_announcement_sent == 0
    host.on_rx_event(cs_event(pactor1.CS_ACK_B))
    assert a.goodbye_acked


@pytest.mark.parametrize('level, bits', [(2, 1), (3, 3), (4, 2)])
def test_close_keeps_the_keyed_block_until_ack(tmp_path, level, bits):
    host, tx = caller(tmp_path, level)
    a = host.arq
    host.tick()
    packet = a._inflight
    assert tx.p1_announcement_sent == bits
    a.on_host_data(b'73')
    a.on_host_disconnect()
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    host.tick()
    assert a._inflight is packet and tx.p1_seq == [1, 1]
    assert tx.p1_announcement_sent == packet.p1_keyed.announcement == bits
    host.on_rx_event(cs_event(pactor1.CS_ACK_B))
    host.tick()
    assert a._inflight.payload == b'73' and tx.p1_announcement_sent == 0


@pytest.mark.parametrize('level, word, p4_opening', [
    (2, pactor1.CS_6A9, False),
    (3, pactor1.CS_6A9, False), (3, pactor1.CS_59A, False),
    (4, pactor1.CS_6A9, True), (4, pactor1.CS_59A, True),
    (4, pactor1.CS_6A9, False), (4, pactor1.CS_59A, False),
])
def test_grant_for_keyed_callsign_cannot_ack_closing_text(tmp_path, level, word, p4_opening):
    host, tx = caller(tmp_path, level)
    host.p4_after_first_ack = p4_opening
    a = host.arq
    host.tick()
    a.on_host_data(b'73')
    a.on_host_disconnect()
    host.on_rx_event(grant(word))
    host.tick()
    assert host.protocol is spec.Protocol.PACTOR1 and not host._grant_taken
    assert tx.p1_seq == [1, 2] and tx.p1_announcement_sent == 0
    assert a.tx_acked_bytes == len(b'1w9ssj\r')
    packet = a._inflight
    assert packet.payload == b'73'
    host.on_rx_event(grant(word))
    host.tick()
    assert a._inflight is packet and tx.p1_seq == [1, 2, 2]
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    host.tick()
    assert a.said_goodbye


def test_grant_answers_the_whole_opening_block_but_not_its_suffix(tmp_path):
    host, tx = caller(tmp_path, 3)
    a = host.arq
    a.on_host_data(b'73 from the caller.\r')
    host.tick()
    packet = a._inflight
    assert packet.payload == b'1w9ssj\r73 from the c'
    a.on_host_disconnect()
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    host.tick()
    assert a._inflight is packet and tx.p1_announcement_sent == 3
    host.on_rx_event(grant(pactor1.CS_59A))
    host.tick()
    assert a.tx_acked_bytes == len(packet.payload)
    assert tx.p1_seq == [1, 1, 2] and tx.p1_announcement_sent == 0
    host.on_rx_event(grant(pactor1.CS_59A))
    host.tick()
    assert a._inflight.payload == b'aller.\r'
    assert a.tx_acked_bytes == len(packet.payload)
