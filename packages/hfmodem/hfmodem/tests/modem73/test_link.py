# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest

from hfmodem.modem73 import MODES, Modem, Receiver, signature
from hfmodem.modem73.access import _word
from hfmodem.modem73.link import Reassembly


def test_access():
    assert _word(0x1234) == 0x123426
    x = signature(0x1234)
    assert len(x) == 31200
    rx = Receiver()
    assert not rx.feed(x)
    assert rx.last_station == 0x1234
    assert rx.busy_until == pytest.approx(1.99, abs=.01)
    rx.feed(np.zeros(96000))
    assert not rx.busy


@pytest.mark.parametrize("key,length,actual", [
    ("O17", 30, "O144"), ("O17", 31, "O16"), ("O17", 127, "O17"),
    ("R0", 30, "R12"), ("R0", 31, "R5"), ("R0", 171, "R0"), ("R3", 12, "R8"),
])
def test_auto(key, length, actual):
    modem = Modem("N0CALL", key)
    (mode, data), = modem.frames(bytes(length))
    assert mode == actual
    assert int.from_bytes(data[:2], "big") == length


def test_fragmented_bursts():
    modem = Modem("", "M0", fragment=True, identifier=123)
    packet = bytes(range(29))
    modem._number = 0xffff
    first, last = modem.frames(packet[:20])
    assert first == ("M0", b"\x00\x13\xf3\xff\xff\x00\x03"+packet[:14])
    assert last == ("M0", b"\x00\x0b\xf3\xff\xff\x01\x00"+packet[14:20])
    assert modem._number == 0
    a, b = modem.bursts(packet)
    assert len(a) == 40800+9600+2*MODES["M0"].samples
    assert len(b) == 40800+MODES["M0"].samples
    assert not modem.feed(a)
    result, = modem.feed(b)
    assert result.payload == packet
    assert result.call is None
    with pytest.raises(ValueError):
        modem.send(bytes(14*255+1))
    with pytest.raises(ValueError):
        Modem("", "M0").send(packet)


def test_reassembly():
    rx = Reassembly()
    first = b"\xf3\x00\x01\x00\x03a"
    last = b"\xf3\x00\x01\x01\x00b"
    assert rx.accept(last, 0) is None
    assert rx.accept(last, 1) is None
    assert rx.accept(first, 2) == b"ab"
    assert rx.accept(first, 3) is None
    assert rx.accept(last, 124) is None
    assert rx.accept(last+b"c", 125) is None
    assert rx.accept(first, 126) == b"abc"
    assert rx.accept(b"\xf3\x00\x01\x04\x03", 127) == b"\xf3\x00\x01\x04\x03"


@pytest.mark.parametrize("key,body,call,probe,report", [
    ("O17", b"M73:K1ABC:PROBE:QPSK 1/2 N", "N0CALL", "request", None),
    ("R12", b"M73:K1ABC:SNR:-3.2", "K1ABC", "report", -3.2),
    ("R12", b"M73:K1ABC:SNR:nan", "K1ABC", None, None),
    ("O17", b"\xc0\xdb\x00", "N0CALL", None, None),
])
def test_packets_and_probes(key, body, call, probe, report):
    modem = Modem("N0CALL", key, identifier=0x1234)
    x = modem.send(body)
    packet, = modem.feed(x)
    assert packet.payload == body
    assert (packet.call, packet.probe, packet.report) == (call, probe, report)
