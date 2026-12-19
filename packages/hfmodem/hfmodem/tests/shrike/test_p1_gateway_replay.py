# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Replay the observed P1 turns at the decoded-event boundary."""

import json
from pathlib import Path

import pytest
from scipy.io import wavfile

from hfmodem.shrike import p1rx, pactor1, rxfront, spec
from hfmodem.shrike.arq import IRS, State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_p1_speed_down import Peer, irs_at_200

TRACES = json.loads((Path(__file__).parent / "fixtures" / "p1-gateway-turns.json").read_text())


def _control(host, time, word):
    if word == 0x59A:
        event = rxfront.Event(time, "unassigned", "", protocol=spec.Protocol.PACTOR1,
                              spare=pactor1.CS_59A)
    else:
        event = rxfront.Event(time, "cs", "", protocol=spec.Protocol.PACTOR1, cs=word - 1)
    host.on_rx_event(event)


def _receive(host, time, baud, status, data, *, breakin=False, crc=True):
    host.on_rx_event(rxfront.Event(
        time, "packet", "", protocol=spec.Protocol.PACTOR1, baud=baud,
        breakin=breakin, packet=(0, status, bytes.fromhex(data), crc)))


@pytest.mark.parametrize("trace", TRACES["caller"], ids=lambda trace: trace["id"])
def test_recorded_gateway_control_train(trace):
    peer = Peer()
    host = PtcHost(peer=peer, mycall="W9SSJ")
    result = trace["result"]
    host.stay_in_pactor1 = result != "grant"
    host.arq.on_host_connect("W9SSJ", trace["gateway"])
    _control(host, *trace["setup"])
    host.arq.on_cycle()
    assert peer.frames[-1] == (1, host.p1_baud, b"1w9ssj\r")

    if result == "timeout-qrt":
        # Class B / stock reference facts (12-12) §7 and standing rule, N5TW
        # 21:20Z: the old short local retry limit had no stock timeout tape.
        for _ in range(80):
            host.arq.on_cycle()
            if host.arq.said_goodbye:
                break
        assert host.arq.said_goodbye
        assert host.arq._inflight.status & spec.STATUS_QRT
        assert host.arq.tx_acked_bytes == 0
        assert all(frame[:2] == (1, 100) for frame in peer.frames[:-1])

    for time, word, *wire in trace["turn"]:
        if wire:
            if host.arq._inflight is None:
                host.arq.on_cycle()
            assert (host.arq.tx_seq, host.p1_baud) == tuple(wire)
            assert peer.frames[-1][:2] == tuple(wire)
        _control(host, time, word)
        if result != "timeout-qrt":
            host.arq.on_cycle()

    if result == "grant":
        assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
        assert host.arq.tx_seq == 2 and host.arq.tx_acked_bytes == 7
    elif result == "changeover":
        assert host.arq.role == IRS and host.arq.tx_acked_bytes == 7
        if "packet" in trace:
            _receive(host, *trace["packet"], breakin=True)
            assert peer.cs[-1] == pactor1.CS_ACK_A
    elif result == "timeout-qrt":
        assert host.arq.goodbye_acked and host.arq.state == State.DISCONNECTED
    elif result == "unanswered-qrt":
        # Class B / stock reference facts (12-12) §7: only 70 undecoded
        # cycles authorize this timeout; the former retry count was untaped.
        for _ in range(80):
            host.arq.on_cycle()
            if host.arq.state == State.DISCONNECTED:
                break
        assert host.arq.state == State.DISCONNECTED and not host.arq.goodbye_acked
        assert host.arq.tx_acked_bytes == 0
        assert {frame[:2] for frame in peer.frames} == {(1, 100), (2, 100)}
        assert peer.frames[-1][2] == pactor1.qrt_field(trace["gateway"], 100)
    elif result == "first-block-held":
        assert host.arq.tx_seq == 1 and host.p1_baud == 100 and host.arq.tx_acked_bytes == 0
    elif result == "speedup-held":
        # Recorded past here, the gateway answered our own drop to 100 Bd, which
        # a held speed-up no longer makes.
        assert host.arq.tx_seq == 3 and host.p1_baud == 200 and host.arq.tx_acked_bytes == 7
    else:
        if host.arq._inflight is None:
            host.arq.on_cycle()
        assert host.arq.tx_seq == 2
        assert host.arq.tx_acked_bytes == 7


@pytest.mark.parametrize("trace", TRACES["receiver"], ids=lambda trace: trace["id"])
def test_recorded_gateway_packets(trace):
    host, peer = irs_at_200()
    host.settings["PDUPLEX"] = "1"
    received = bytearray()
    host.deliver = received.extend
    if trace.get("reject"):
        _receive(host, 50.67, 200, 1, "", crc=False)
        host.arq.on_cycle()
        assert peer.cs.pop() == pactor1.CS_SPEED
    for time, baud, status, data, answer in trace["packets"]:
        _receive(host, time, baud, status, data)
        assert peer.cs[-1] == answer - 1
        host.arq.on_cycle()
    assert received == bytes.fromhex(trace["data"])
    if trace.get("closed"):
        assert host.arq.state == State.DISCONNECTED


def test_ws8eoc_timeout_goodbye_words_decode_from_recording():
    trace = next(row for row in TRACES["caller"] if row["result"] == "timeout-qrt")
    source = evidence.CAPTURES / trace["record"]
    if not source.is_file():
        pytest.skip(f"source recording is unavailable: {source}")
    fs, pcm = wavfile.read(source, mmap=True)
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    for time, word, *_ in [trace["setup"], *trace["turn"]]:
        start = round((time - .105) * fs)
        window = pcm[start:start + round(.450 * fs)]
        found = p1rx.cs_anchored(window, .105, fs)
        assert found is not None and (found.index, found.errors) == (word - 1, 0)


def test_kb5lzk_m07_declines_speedup_then_holds_the_same_counter():
    host, peer = irs_at_200()
    host.arq.on_host_data(b"local data awaiting the peer " * 3)
    host.arq.on_host_breakin()
    _receive(host, 140.27, 100, 1, "")
    host.arq.on_cycle()
    assert host.arq._inflight.breakin
    for time, word, seq, baud in [
        (141.52, 2, 0, 100), (142.77, 2, 0, 100), (144.02, 2, 0, 100),
        (145.27, 1, 1, 100), (146.52, 1, 1, 100), (147.77, 2, 2, 100),
        (149.02, 4, 3, 200), (150.27, 4, 3, 200), (151.52, 1, 3, 100),
        (152.77, 1, 3, 100), (154.02, 1, 3, 100), (155.27, 1, 3, 100),
    ]:
        _control(host, time, word)
        host.arq.on_cycle()
        assert (host.arq.tx_seq, host.p1_baud) == (seq, baud)
        assert peer.frames[-1][:2] == (seq, baud)


def test_kb5lzk_e08_retries_counter_zero_break_in_then_signs_off():
    """KB5LZK answered our counter-zero break-in with CS2, a repeat request,
    and then CS1. That break-in carried QRT when this was flown, and the
    gateway let it close the link; no SCS station on tape ever closes that
    way, so the goodbye is now the ordinary QRT packet after it. The CS2
    answering that packet is not on the recording."""
    host, peer = irs_at_200()
    _receive(host, 260.80, 200, 1, "46510d")
    host.arq.on_cycle()
    _receive(host, 262.05, 200, 2, "")
    host.arq.on_cycle()
    host.arq.on_host_disconnect()
    host.arq.on_cycle()
    breakin = host.arq._inflight
    assert breakin.seq == 0 and breakin.breakin
    assert not breakin.status & spec.STATUS_QRT
    _control(host, 264.88, 2)
    host.arq.on_cycle()
    assert host.arq._inflight is breakin
    assert peer.frames[-1] == peer.frames[-2]
    _control(host, 266.13, 1)
    host.arq.on_cycle()
    goodbye = host.arq._inflight
    assert goodbye.seq == 1 and not goodbye.breakin
    assert goodbye.status & spec.STATUS_QRT and host.arq.said_goodbye
    assert peer.frames[-1] == (1, 200, pactor1.qrt_field("KB5LZK", 200))
    _control(host, 267.38, 2)
    assert host.arq.goodbye_acked and host.arq.state == State.DISCONNECTED
