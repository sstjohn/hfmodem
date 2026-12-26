# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import onair, pactor1, ptc
from hfmodem.tests.shrike.test_p1_speed_down import Peer, _cs, _packet, irs_at_200


@pytest.mark.parametrize("miss_repeat", [False, True])
def test_a_late_200_baud_read_leaves_the_next_slot_for_the_shorter_copy(tmp_path, miss_repeat):
    host, keys = irs_at_200()
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040, tr_switch_s=.070)
    tx.attach(host)
    host.peer = tx
    tx.send_p1_cs = keys.cs.append
    heard = bytearray()
    host.deliver = heard.extend
    rx = onair._SessionRx(host)
    data = b'ABCDEFGHIJKLMNOPQRST'
    audio = pactor1.packet_signal(data, 200, packet_count=1)
    host.tick()
    assert keys.cs == [pactor1.CS_ACK_A]
    tx.tx_end = len(audio) + round(.12 * onair.FS)
    assert onair._scan_previous_window(rx, audio, 0, sending=False, flowing=False)
    assert heard == data
    assert keys.cs == [pactor1.CS_ACK_A]
    assert host.arq.rx_seq == 0

    if miss_repeat:
        host.tick()
        assert keys.cs.pop() == pactor1.CS_ACK_A
        rx.new_cycle()
    short = pactor1.packet_signal(data[:8], 100, packet_count=1)
    onair._scan_frame(rx, short, tx.tx_end, tracked_only=True)
    host.tick()
    assert keys.cs == [pactor1.CS_ACK_A, pactor1.CS_ACK_B]
    assert host.arq.rx_seq == 1 and heard == data
    _packet(host, 2, data[8:16], baud=100)
    host.tick()
    assert host.arq.rx_seq == 2 and heard == data
    _packet(host, 3, data[16:] + b'next', baud=100)
    host.tick()
    assert heard == data + b'next'


@pytest.mark.parametrize("full", [True, False])
def test_only_requests_after_the_first_key_count_toward_the_100_baud_recut(full):
    peer = Peer()
    host = ptc.PtcHost(peer=peer, mycall="W9SSJ")
    host.stay_in_pactor1 = True
    host.arq.on_host_connect("W9SSJ", "KB5LZK")
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    data = b'ABCDEFGHIJKLMNOPQ'
    stream = b'1w9ssj\r' + data
    if full:
        host.arq.on_host_data(data)
    assert not peer.frames
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.tick()
    first = stream[:20] if full else b'1w9ssj\r'
    if not full:
        host.arq.on_host_data(data)
    for _ in range(ptc.P1_HISPEED_RETRIES):
        assert peer.frames[-1] == (1, 200, first)
        host.on_rx_event(_cs(pactor1.CS_ACK_A))
        host.tick()
    assert peer.frames[-1] == (1, 100, stream[:8])
    host.on_rx_event(_cs(pactor1.CS_ACK_B))
    host.tick()
    assert peer.frames[-1] == (2, 100, stream[8:16])
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.tick()
    assert peer.frames[-1] == (3, 100, stream[16:])
