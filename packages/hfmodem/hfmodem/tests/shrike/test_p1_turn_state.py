# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.shrike import p1rx, pactor1, rxfront, spec
from hfmodem.shrike.arq import IRS, ISS, REFUSED, State
from hfmodem.shrike.completion import Completion
from hfmodem.tests.shrike.test_answer_grant import _announce, _answering
from hfmodem.tests.shrike.test_p1_speed_down import _cs, _packet, irs_at_200, iss_at_200

CS1, CS2, CS3, CS4 = (pactor1.CS_ACK_A, pactor1.CS_ACK_B,
                      pactor1.CS_CHANGEOVER, pactor1.CS_SPEED)


def _grant(host):
    host.on_rx_event(rxfront.Event(0.0, "unassigned", "", protocol=spec.Protocol.PACTOR1,
                                   spare=pactor1.CS_59A))


@pytest.mark.parametrize("answer", [CS1, CS3, "breakin", "grant"])
def test_unkeyed_recut_cannot_credit_bytes(monkeypatch, answer):
    host, peer = iss_at_200()
    host.arq.on_host_data(b"important octets from the host " * 3)
    for control in (CS2, CS1):
        host.on_rx_event(_cs(control))
        host.arq.on_cycle()
    assert host.arq.tx_seq == 3
    send = peer.send_p1_packet
    monkeypatch.setattr(peer, "send_p1_packet", lambda *a, **kw: REFUSED)
    host.on_rx_event(_cs(CS4))
    host.arq.on_cycle()
    recut = host.arq._inflight
    credited = host.arq.tx_acked_bytes
    assert recut.p1_keyed is None

    if answer == "breakin":
        _packet(host, 0, b"peer", baud=100, breakin=True)
    elif answer == "grant":
        host.stay_in_pactor1 = False
        _grant(host)
    else:
        host.on_rx_event(_cs(answer))
    assert host.arq.tx_acked_bytes == credited
    if answer in (CS3, "breakin"):
        assert host.arq.role == IRS
        assert bytes(host.arq._outbuf).startswith(recut.payload)
    else:
        assert host.arq.role == ISS and host.arq._inflight is recut
        assert host.protocol is spec.Protocol.PACTOR1
        monkeypatch.setattr(peer, "send_p1_packet", send)
        host.arq.on_cycle()
        host.arq.on_cycle()
        host.on_rx_event(_cs(CS1))
        assert host.arq.tx_acked_bytes == credited + len(recut.payload)


@pytest.mark.parametrize("refuse_final_ack", [False, True])
def test_peer_goodbye_at_tail_of_previous_turn_closes_and_preserves_our_bytes(
        monkeypatch, refuse_final_ack):
    host, peer = irs_at_200()
    delivered = bytearray()
    host.deliver = delivered.extend
    _packet(host, 1, b"peer data")
    host.arq.on_cycle()
    host.arq.on_host_data(b"unconfirmed local data")
    host.arq.on_host_breakin()
    host.arq._breakin_armed = True
    host.arq.on_cycle()
    assert host.arq.role == ISS
    assert host.arq._inflight.breakin and host.arq._inflight.p1_keyed is not None
    peer.cs.clear()
    credited = host.arq.tx_acked_bytes
    status = spec.STATUS_QRT | 2
    goodbye = rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR1, baud=200,
                            packet=(0, status, pactor1.qrt_field("W9SSJ", 200), True))
    if refuse_final_ack:
        monkeypatch.setattr(peer, "send_p1_cs", lambda _: REFUSED)
    host.on_rx_event(goodbye)
    assert host.arq.tx_acked_bytes == credited
    assert delivered == b"peer data"
    if refuse_final_ack:
        assert host.arq._rx_close_pending and host.arq.state == State.DISCONNECTING
        monkeypatch.undo()
        host.on_rx_event(goodbye)
    assert peer.cs == [CS1]
    assert host.arq.state == State.DISCONNECTED
    held = host.arq.transfer_unconfirmed
    assert held["field"] + held["suffix"] == b"unconfirmed local data"


@pytest.mark.parametrize("deferred", [False, True])
def test_refused_grants_neither_spend_budget_nor_admit_entry(monkeypatch, deferred):
    from hfmodem.shrike.ptc import GRANT_BUDGET

    host, peer = _answering()
    host.p1_baud = 200
    host._p1_field(200)
    _packet(host, 1, ok=False)
    host.arq.on_cycle()
    _packet(host, 1, b"1w9ssj\r", baud=100)
    host.arq.on_cycle()
    assert peer.p1[-2:] == [CS4, CS1]

    attempts, completions = [], []

    def send(index):
        attempts.append(index)
        if not deferred:
            return REFUSED
        result = Completion()
        completions.append(result)
        return result

    monkeypatch.setattr(peer, "send_p1_cs", send)
    entry = rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR3,
                          packet=(1, 3, b"", True))
    for _ in range(GRANT_BUDGET + 1):
        _announce(host, 0x32)
        assert not host.awaiting_granted_entry() and not host._granted_entry(entry)
        if deferred:
            completions[-1].resolve(REFUSED)
            completions[-1].check()
        host.arq.on_cycle()
    assert attempts == [pactor1.CS_59A] * (GRANT_BUDGET + 1)
    assert host._grants_keyed == 0
    monkeypatch.undo()
    _announce(host, 0x32)
    assert peer.p1[-1] == pactor1.CS_59A
    assert host.awaiting_granted_entry() and host._granted_entry(entry)


def test_grant_cannot_settle_a_breakin_or_change_its_successor_ack():
    host, _ = irs_at_200()
    host.stay_in_pactor1 = False
    host.arq.on_host_data(b"outgoing user payload " * 5)
    host.arq.on_host_breakin()
    _packet(host, 1, b"last peer packet")
    host.arq.on_cycle()
    opening = host.arq._inflight
    assert opening.breakin and opening.seq == 0 and opening.p1_keyed is not None
    _grant(host)
    assert host.protocol is spec.Protocol.PACTOR1 and host.arq._inflight is opening
    host.stay_in_pactor1 = True
    host.on_rx_event(_cs(CS1))
    host.arq.on_cycle()
    successor = host.arq._inflight
    assert successor.seq == 1
    credited = host.arq.tx_acked_bytes
    host.on_rx_event(_cs(CS1))
    assert host.arq._inflight is successor and host.arq.tx_acked_bytes == credited
    host.on_rx_event(_cs(CS2))
    assert host.arq.tx_acked_bytes == credited + len(successor.payload)


@pytest.mark.parametrize("baud", [100, 200])
def test_native_qrt_decode_preserves_idle_valued_address_fill(baud):
    from hfmodem.tests.shrike.test_p1qrt import _Keyed

    field = bytearray(pactor1.qrt_field("VE3KPG", baud))
    fill = (0, 17, 18, 19) if baud == 200 else ()
    for index in fill:
        field[index] = 0x1e
    audio = pactor1.packet_signal(bytes(field), baud, packet_count=3, qrt=True)
    window = np.r_[np.zeros(4800), audio, np.zeros(4800)]
    packets = p1rx.decode_p1_packets(window)
    packet, = [p for p in packets if p.baud == baud and p.status == 0x83]
    assert packet.payload == bytes(field)
    softs = p1rx.packet_softs(window, baud=baud)
    assert softs is not None
    memory = p1rx.PacketMemory()
    assert memory.add(softs, baud) is None
    combined = memory.add(-softs, baud)
    assert combined is not None and combined.status == packet.status
    assert combined.payload == packet.payload

    host, _ = irs_at_200()
    host.peer = _Keyed()
    lines, delivered = [], bytearray()
    host.log = lines.append
    host.deliver = delivered.extend
    host.on_rx_event(rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR1,
                                   baud=baud, packet=(0, packet.status, packet.payload, True)))
    assert "QRT addressed to VE3KPG" in lines
    assert not delivered
