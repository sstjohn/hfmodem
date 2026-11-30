# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A PACTOR-3 ISS ends a link after 36 unacknowledged copies of one counter.

K4MSU 80 m 2026-11-21 04:09Z: CS2, CS2, CS5 x3 walked our empty idle seq=0
from SL4 to SL1, CS6 moved us to seq=1 on the short cycle at 109.72 s, and the
gateway then answered CS1 to 64 copies of seq=1 until the operator stopped the
arm at 189.7 s. Every stock ISS held off the same way stopped after 34-37
copies of one packet; at 36 this link ends 35 s earlier, at 154.7 s.
"""
import pytest

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Sender, control

IDLE_1 = spec.status_byte(1, spec.DataType.PMC_ENGLISH)
IDLE_2 = spec.status_byte(2, spec.DataType.PMC_ENGLISH)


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
        for cs in (2, 2, 5, 5, 5, 6):
            cycle(host, cs)
        assert not a.cycle_long and a.speed_level == 1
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


@pytest.mark.parametrize('maxerr', [None, 100])
def test_k4msu_held_cs1_ends_the_link_after_36_copies(maxerr):
    host, seam = scene(host_error_limit=maxerr)
    a = host.arq
    hold(host, 1, 35)
    assert copies(seam, IDLE_1) == 36 and not a._qrt_pending
    cycle(host, 1)
    assert copies(seam, IDLE_1) == 36
    assert a._qrt_pending and qrt_keyed(seam)
    assert any('36 copies of counter 1 unacknowledged' in line
               for line in host.log_lines)
    hold(host, 1, 28)
    assert copies(seam, IDLE_1) == 36


def test_bytes_queued_behind_the_held_counter_stay_unconfirmed():
    host, seam = scene()
    a = host.arq
    a.on_host_data(b'FA HELD BEHIND COUNTER 1')
    hold(host, 1, 36)
    assert a._qrt_pending and qrt_keyed(seam)
    assert a.transfer_unconfirmed is not None
    assert a.transfer_unconfirmed['counter'] == 1
    assert a.transfer_unconfirmed['suffix'] == b'FA HELD BEHIND COUNTER 1'
    assert a.payload_ledger.confirmed == 0


def test_thirty_five_copies_then_an_ack_continue():
    host, seam = scene()
    a = host.arq
    hold(host, 1, 34)
    assert copies(seam, IDLE_1) == 35
    cycle(host, 2)
    assert a.tx_seq == 2 and seam.frames[-1][1] == IDLE_2
    assert not a._qrt_pending and a.state == arq.State.CONNECTED


def test_an_ack_mid_run_starts_the_count_again():
    host, seam = scene()
    a = host.arq
    hold(host, 1, 20)
    cycle(host, 2)
    hold(host, 2, 35)
    assert copies(seam, IDLE_2) == 36 and not a._qrt_pending
    cycle(host, 2)
    assert a._qrt_pending


def test_a_real_gear_change_starts_the_count_again():
    host, seam = scene(sl=3, replay=False)
    a = host.arq
    hold(host, 1, 30)
    cycle(host, 5)
    assert a.speed_level == 2
    hold(host, 1, 35)
    assert not a._qrt_pending
    cycle(host, 1)
    assert a._qrt_pending


def test_a_cs5_at_the_sl1_floor_still_counts():
    host, seam = scene(sl=1, replay=False)
    a = host.arq
    for i in range(35):
        cycle(host, 5 if i % 2 else 1)
    assert a.speed_level == 1 and copies(seam, IDLE_1) == 36
    assert not a._qrt_pending
    cycle(host, 5)
    assert a._qrt_pending


def test_maxerror_255_is_endless():
    host, seam = scene(host_error_limit=255)
    hold(host, 1, 64)
    assert copies(seam, IDLE_1) == 65 and not host.arq._qrt_pending


def test_switched_off_the_counter_repeats_as_before():
    host, seam = scene(p3_repeat_bound=False)
    hold(host, 1, 64)
    assert copies(seam, IDLE_1) == 65 and not host.arq._qrt_pending


def test_pactor2_is_not_bounded():
    host, seam = scene(replay=False)
    host.protocol = spec.Protocol.PACTOR2
    for _ in range(64):
        host.arq.on_rx_cs(arq.CS_REQUEST)
    assert not host.arq._qrt_pending and host.arq.state == arq.State.CONNECTED


def silent(host, n):
    for _ in range(n):
        ticks = 3 if host.arq.cycle_long else 1
        host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)


def test_a_fade_spends_the_silence_budget_not_the_bound():
    host, seam = scene()
    a = host.arq
    hold(host, 1, 20)
    silent(host, 8)
    assert a.state == arq.State.CONNECTED and a._inflight.copies == 20
    hold(host, 1, 15)
    assert not a._qrt_pending
    cycle(host, 1)
    assert a._qrt_pending
    assert any('36 copies of counter 1 unacknowledged' in line
               for line in host.log_lines)


def test_a_held_field_is_retained_whole():
    host, seam = scene(sl=2, replay=False)
    a = host.arq
    a._inflight.payload = b'FA FIELD UNDER SEQ 1'   # fits SL2's 23-byte field
    a.on_host_data(b'AND THE QUEUE BEHIND IT')
    hold(host, 1, 36)
    assert a._qrt_pending and qrt_keyed(seam)
    kept = a.transfer_unconfirmed
    assert kept['counter'] == 1
    assert kept['field'] == b'FA FIELD UNDER SEQ 1'
    assert kept['suffix'] == b'AND THE QUEUE BEHIND IT'
    assert a.payload_ledger.confirmed == 0


def test_parity_cs4s_on_an_even_counter_count_toward_the_bound():
    host, seam = scene(sl=2, replay=False, p3_cs4_parity=True)
    a = host.arq
    cycle(host, 2)
    assert a.tx_seq == 2
    hold(host, 2, 33)
    cycle(host, 4)
    cycle(host, 4)
    assert a.tx_seq == 2 and a._inflight.cs4_repeats == 2
    assert a._inflight.copies == 35 and not a._qrt_pending
    cycle(host, 2)
    assert a._qrt_pending


def test_a_maxtry_return_starts_the_count_again():
    host, seam = scene(sl=2, replay=False)
    a = host.arq
    hold(host, 1, 10)
    a.on_host_data(b'FA QUEUED BEHIND COUNTER 1')
    cycle(host, 4)
    assert a.speed_level == 3 and a._inflight.trial_from == 2
    a._on_nak(False)
    a._on_nak(False)
    assert a.speed_level == 2 and a.tx_seq == 2 and a._inflight.copies == 0
    for _ in range(35):
        a._on_nak(False)
    assert not a._qrt_pending
    a._on_nak(False)
    assert a._qrt_pending
