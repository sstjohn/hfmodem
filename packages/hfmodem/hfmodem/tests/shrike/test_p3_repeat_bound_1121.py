# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A held repeat word must stay connected, including beyond the old 36 bound.

The historical K4MSU 11-21 sequence reaches SL1 through CS5 and CS6, and its
first CS1 after that CS6 acknowledges seq=1 (P3-ISSDOWN-1218). The words
held after it ask for seq=2 again. Valid repeat requests prove a working
reverse channel; they must never manufacture QRT.
"""
import pytest

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Sender, control

IDLE_1 = spec.status_byte(1, spec.DataType.PMC_ENGLISH)
IDLE_2 = spec.status_byte(2, spec.DataType.PMC_ENGLISH)
IDLE_3 = spec.status_byte(3, spec.DataType.PMC_ENGLISH)


def scene(sl=4, *, replay=True, **cfg):
    seam = Sender()
    seam.send_long_packet = seam.send_packet
    host = PtcHost(peer=seam, mycall='W9SSJ')
    a = host.arq
    a.role, a.dxcall = arq.ISS, 'K4MSU'
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    for name, value in cfg.items():
        setattr(a.cfg, name, value)
    a._sl = a._peer_sl = a._established_sl = sl
    a._over_offered = True
    if replay:
        a.cfg.long_cycle = a.cycle_long = True
        a._inflight = arq._Packet(spec.status_byte(0, spec.DataType.PMC_ENGLISH), b'', sl)
        a._next_seq = 1
        for cs in (2, 2, 5, 5, 5):
            cycle(host, cs)
        # P3-DESC-1217: keep the recorded prefix, then explicitly extend
        # its CS5 train to the eleventh request so this floor-repeat scene
        # still starts at SL1. The extra eight controls are synthetic.
        for _ in range(8):
            cycle(host, 5)
        cycle(host, 6)
        assert not a.cycle_long and a.speed_level == 1
        # Class B P3-ISSDOWN-1218: a stock IRS answers the packet after its
        # CS6 with CS1; K4MSU then held CS1 over every duplicate of seq=1.
        cycle(host, 1)
        assert seam.frames[-1][1] == IDLE_2
    else:
        a.cfg.long_cycle = a.cycle_long = False
        a._inflight = arq._Packet(IDLE_1, b'', sl)
        a._next_seq = 2
        a._sent(seam.send_packet(sl, b'', IDLE_1))
        assert seam.frames[-1][1] == IDLE_1
    return host, seam


def cycle(host, cs):
    """One cycle as the driver runs it: the peer's codeword, then the tick."""
    control(host, cs)
    ticks = 3 if host.arq.cycle_long else 1
    host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)


def copies(seam, status):
    return sum(1 for _, s, _ in seam.frames if s == status)


def qrt_keyed(seam):
    return any(s & spec.STATUS_QRT for _, s, _ in seam.frames)


def hold(host, cs, n):
    for _ in range(n):
        cycle(host, cs)


@pytest.mark.parametrize('maxerr', [None, 100, 255])
@pytest.mark.parametrize('legacy_bound', [False, True])
def test_k4msu_held_cs1_never_closes(maxerr, legacy_bound):
    host, seam = scene(host_error_limit=maxerr, p3_repeat_bound=legacy_bound)
    hold(host, 1, 80)
    assert copies(seam, IDLE_2) == 81
    assert host.arq.state == arq.State.CONNECTED and host.arq.role == arq.ISS
    assert not host.arq._qrt_pending and not qrt_keyed(seam)


def test_queued_bytes_stay_pending_past_old_bound():
    host, seam = scene()
    message = b'FA HELD BEHIND COUNTER 1'
    host.arq.on_host_data(message)
    hold(host, 1, 80)
    assert bytes(host.arq._outbuf) == message
    assert host.arq._buffer_raw == len(message)
    assert host.arq.payload_ledger.confirmed == 0
    assert not host.arq._qrt_pending and not qrt_keyed(seam)


def test_ack_after_eighty_repeats_still_advances_counter():
    host, seam = scene()
    hold(host, 1, 80)
    cycle(host, 2)
    assert host.arq.tx_seq == 3 and seam.frames[-1][1] == IDLE_3
    assert not host.arq._qrt_pending and host.arq.state == arq.State.CONNECTED


def test_established_idle_descends_and_remains_connected_at_floor():
    host, seam = scene(sl=3, replay=False)
    hold(host, 1, 5)
    assert host.arq.speed_level == 3
    cycle(host, 1)
    # Class B P3-DESC-1217: six held words do not command a stock descent.
    assert host.arq.speed_level == 3
    cycle(host, 5)
    assert host.arq.speed_level == 2
    hold(host, 2, 6)  # Restarted phase holds CS2 as the repeat word.
    assert host.arq.speed_level == 2
    cycle(host, 5)
    # P3-DESC-1217: ordinary repeat words do not clear the CS5 episode.
    assert host.arq.speed_level == 2
    hold(host, 5, 4)  # Sixth CS5, after four held requests, reaches the floor.
    assert host.arq.speed_level == 1
    hold(host, 2, 80)
    assert not host.arq._qrt_pending and not qrt_keyed(seam)
    assert host.arq.tx_seq == 1


def test_cs5_at_floor_never_closes():
    host, seam = scene(sl=1, replay=False)
    for i in range(80):
        # P3-DESC-1217: CS1 repeats initially; after CS5, CS2 repeats.
        cycle(host, 5 if i % 2 else 1 if i == 0 else 2)
    assert host.arq.speed_level == 1 and copies(seam, IDLE_1) == 81
    assert not host.arq._qrt_pending and not qrt_keyed(seam)


def test_pactor2_does_not_gain_established_stall_descent():
    host, seam = scene(replay=False)
    host.protocol = spec.Protocol.PACTOR2
    original_level = host.arq.speed_level
    for _ in range(80):
        host.arq.on_rx_cs(arq.CS_REQUEST)
    assert host.arq.speed_level == original_level
    assert not host.arq._qrt_pending and host.arq.state == arq.State.CONNECTED


def test_silence_still_has_an_independent_timeout():
    host, seam = scene(host_error_limit=30)
    hold(host, 1, 80)
    assert not host.arq._qrt_pending
    for _ in range(40):
        host.tick()
    assert host.arq._qrt_pending or host.arq.state != arq.State.CONNECTED
