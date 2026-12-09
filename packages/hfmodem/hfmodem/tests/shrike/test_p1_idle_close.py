# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""An idle ACK after host D still retires that idle before QRT.

Level-1 repeats the last CS to request a block again; CS3, not that REQUEST,
is break-in. The SCS QRTs in test_p1qrt follow counter 2 with counter 3.
Replacing an idle with QRT at the same counter makes their ACKs identical:
an idle ACK between D and QRT consumes the toggle and hides the final ACK.
"""

import pytest

from hfmodem.shrike import pactor1, rxfront, spec
from hfmodem.shrike.arq import ISS, State
from hfmodem.shrike.p1arq import AckPhase
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.test_p1qrt import _Wire, _deliver


def _idle_pair(counter, baud):
    tx, rx = _Wire(), _Wire()
    caller = PtcHost(peer=tx, mycall="W9SSJ")
    called = PtcHost(peer=rx, mycall="VE3KPG")
    caller.stay_in_pactor1 = called.stay_in_pactor1 = True
    called.arq.on_host_listen(True)
    called.arq.on_rx_connect("W9SSJ", "VE3KPG")
    caller.arq.on_host_connect("W9SSJ", "VE3KPG")
    # Fix the negotiated rate; both endpoints still use the real P1 CS mapping.
    rx.out.clear()
    answer = pactor1.CS_SPEED if baud == 100 else pactor1.CS_ACK_A
    caller.on_rx_event(rxfront.Event(0, "cs", "", protocol="PACTOR-1", cs=answer))
    called.p1_baud = baud
    called._p1_field(baud)
    if answer == pactor1.CS_SPEED:
        called.arq.p1_receive.opening = AckPhase(1, pactor1.CS_ACK_A)
    for _ in range(8):
        caller.arq.on_cycle()
        packet = caller.arq._inflight
        _deliver(tx, called)
        called.arq.on_cycle()
        if not packet.payload and packet.seq == counter:
            assert packet.sent_sl is not None
            return caller, called, tx, rx, packet
        _deliver(rx, caller)
    raise AssertionError("no idle at requested counter")


@pytest.mark.parametrize("counter", range(4))
@pytest.mark.parametrize("baud", [100, 200])
def test_idle_ack_after_disconnect_cannot_consume_the_qrt_ack(counter, baud):
    caller, called, tx, rx, idle = _idle_pair(counter, baud)
    idle_ack = rx.out[0]
    caller.arq.on_host_disconnect()
    _deliver(rx, caller)
    if caller.arq._inflight is None:
        caller.arq.on_cycle()
    qrt = caller.arq._inflight
    assert qrt.status & spec.STATUS_QRT and qrt.seq == (idle.seq + 1) % 4
    # A duplicate idle ACK requests this QRT again. It neither settles the
    # goodbye nor hands the link over, and does not consume its future ACK.
    caller.on_rx_event(idle_ack)
    assert not caller.arq.goodbye_acked and caller.arq.role == ISS
    assert caller.arq._inflight is qrt
    _deliver(tx, called)
    called.arq.on_cycle()
    _deliver(rx, caller)
    assert caller.arq.goodbye_acked
    assert caller.arq.state == State.DISCONNECTED
    assert [seq for seq, is_qrt in tx.packets if is_qrt] == [(counter + 1) % 4] * 2


@pytest.mark.parametrize("counter", range(4))
@pytest.mark.parametrize("baud", [100, 200])
def test_an_unacknowledged_idle_can_still_be_replaced_by_qrt(counter, baud):
    caller, called, tx, rx, idle = _idle_pair(counter, baud)
    idle_ack = rx.out[0].cs
    rx.out.clear()  # Lost idle ACK. Its counter has not been retired locally.
    caller.arq.on_host_disconnect()
    # The previous block's CS is a REQUEST, not an ACK for the displaced idle.
    caller.on_rx_event(rxfront.Event(
        0, "cs", "", protocol="PACTOR-1", cs=idle_ack ^ 1))
    caller.arq.on_cycle()
    assert tx.packets[-1] == (counter, True)
    assert not caller.arq.goodbye_acked and caller.arq.role == ISS
    _deliver(tx, called)
    called.arq.on_cycle()
    _deliver(rx, caller)
    assert caller.arq.goodbye_acked


@pytest.mark.parametrize("previous", [pactor1.CS_ACK_A, pactor1.CS_ACK_B])
def test_displaced_empty_breakin_keeps_its_absolute_cs1_answer(previous):
    from hfmodem.tests.shrike.test_p1counter import _called_by_a_gateway

    host, _ = _called_by_a_gateway()
    host.stay_in_pactor1 = True
    host.arq.clear_unsent()
    host._p1_tx.settle(3, previous)
    host.arq.on_host_breakin()
    host.arq._breakin_armed = True
    host.arq.on_cycle()
    idle = host.arq._inflight
    assert idle.breakin and idle.seq == 0 and not idle.payload
    host.arq.on_host_disconnect()
    host.on_rx_event(rxfront.Event(0, "cs", "", protocol="PACTOR-1",
                                  cs=pactor1.CS_ACK_A))
    qrt = host.arq._inflight
    assert qrt is not None and qrt.status & spec.STATUS_QRT and qrt.seq == 1
    host.on_rx_event(rxfront.Event(0, "cs", "", protocol="PACTOR-1",
                                  cs=pactor1.CS_ACK_B))
    assert host.arq.goodbye_acked


@pytest.mark.parametrize("answering", [False, True], ids=["caller", "callee"])
@pytest.mark.parametrize("baud", [100, 200])
@pytest.mark.parametrize("previous", [pactor1.CS_ACK_A, pactor1.CS_ACK_B])
@pytest.mark.parametrize("response", [pactor1.CS_ACK_A, pactor1.CS_ACK_B])
def test_displaced_breakin_request_seeds_the_replacement_qrt_answer(
        answering, baud, previous, response):
    from hfmodem.shrike.arq import CS_BREAKIN
    from hfmodem.tests.shrike.test_p1qrt import _Keyed

    peer = _Keyed()
    host = PtcHost(peer=peer, mycall="W9SSJ")
    host.stay_in_pactor1 = True
    if answering:
        host.arq.on_host_listen(True)
        host.arq.on_rx_connect("VE3KPG", "W9SSJ")
    else:
        host.arq.on_host_connect("W9SSJ", "VE3KPG")
        host.on_rx_event(rxfront.Event(
            0, "cs", "", protocol="PACTOR-1", cs=pactor1.CS_ACK_A))
        host.arq.on_rx_cs(CS_BREAKIN)
    host.p1_baud = baud
    host._p1_field(baud)
    host.arq.clear_unsent()
    host._p1_tx.settle(3, previous)
    host.arq.on_host_breakin()
    host.arq._breakin_armed = True
    host.arq.on_cycle()
    idle = host.arq._inflight
    assert idle.breakin and idle.seq == 0 and not idle.payload
    assert idle.sent_sl is not None
    host.arq.on_host_disconnect()
    # CS2 requests the displaced BK; QRT replaces its unretired counter 0.
    host.on_rx_event(rxfront.Event(
        0, "cs", "", protocol="PACTOR-1", cs=pactor1.CS_ACK_B))
    qrt = host.arq._inflight
    assert qrt is not None and qrt.status & spec.STATUS_QRT and qrt.seq == 0
    assert not qrt.breakin and not host.arq.goodbye_acked
    assert peer.packets[-1][1:] == (baud, 0, True)
    host.on_rx_event(rxfront.Event(
        0, "cs", "", protocol="PACTOR-1", cs=response))
    if response == pactor1.CS_ACK_B:
        # A repeated request must keep QRT in flight, then CS1 accepts it.
        assert not host.arq.goodbye_acked and host.arq.role == ISS
        assert host.arq._inflight is qrt
        assert [p[2] for p in peer.packets if p[3]] == [0, 0]
        host.on_rx_event(rxfront.Event(
            0, "cs", "", protocol="PACTOR-1", cs=pactor1.CS_ACK_A))
    assert host.arq.goodbye_acked
    assert host.arq.state == (State.LISTENING if answering else State.DISCONNECTED)



@pytest.mark.parametrize("counter", range(4))
def test_rejected_displaced_idle_resets_100_bd_qrt_wire_header(counter):
    caller, _, tx, rx, idle = _idle_pair(counter, 200)
    rx.out.clear()
    caller.arq.on_host_disconnect()
    assert caller.arq._goodbye_over is idle and caller.arq.tx_seq is None
    caller.on_rx_event(rxfront.Event(
        0, "cs", "", protocol="PACTOR-1", cs=pactor1.CS_SPEED))
    caller.arq.on_cycle()

    packet = tx.wire_packets[-1]
    assert len(packet) == 12
    assert packet[-3] & (spec.STATUS_QRT | spec.STATUS_SEQ) == spec.STATUS_QRT | counter
    assert packet[0] == pactor1.SYNC_HEADER
