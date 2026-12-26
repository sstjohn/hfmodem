# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import pytest

from hfmodem.osprey import frames as f
from hfmodem.osprey.blocks import BadBlock, Reader, Writer, checksum, pieces, recover
from hfmodem.osprey.profile import LADDERS, MODES


@pytest.mark.parametrize("name,hexadecimal,crc", [
    ("W1AW", "99000360", 0x46ac), ("N0CALL", "5c329ea14c", 0xf679),
    ("K1ABC-7", "4827beebf720", 0x471f), ("A", "0690", 0xb915), ("W9XYZ-15", "9a869deb75b2", 0x06ce)])
def test_address(name, hexadecimal, crc):
    assert f.encode_call(name).hex() == hexadecimal
    assert f.decode_call(bytes.fromhex(hexadecimal)) == name
    assert f.check(name.encode()) == crc


def test_setup():
    pair = "N0CALL", "W1AW"
    assert f.check(b"123456789") == 0x29b1
    assert f.seed(42, 0x1234, 24, *pair) == 0x97a3
    assert f.seed(42, 0x1234, 23, *pair) == 0x8440
    assert f.call(*pair, 42, 2300).hex() == "c22aac465c329ea14c0000000000"
    assert f.call(*pair, 43, 500, True).hex() == "d12bac465c329ea14c0000000000"
    assert f.accept(*pair, 42, 2300, 0x1234, 3, 4.3).hex() == "c2aa79f6ac463412038400000000"
    assert f.accept(*pair, 42, 500, 0xbeef, 0, -9.6, True).hex() == "c1aa79f6ac46efbe087600000000"
    assert f.cq(pair[0], 2300).hex() == "a25c329ea14c0000000000000000"
    assert f.disconnect(42, 4.3).hex() == "0004002a00008400000000000000"
    assert f.Data(0, 0, ()).pack(18)[2:].hex() == "000000000000ff8e44b291216f2c98e4"


def test_control():
    msg = f.Control(0, True, 5, False, 4, 6, 7.4, 3, 14, (17, 0, 96)+(127,)*5, 9, 3, 2, 5, 1, True, True, 2)
    assert msg.pack().hex() == "2a8d3e220307ffffffff096f251e"
    assert f.Control.read(msg.pack(), LADDERS[2300]) == replace(msg, snr=7)
    for bad in (dict(rung=7), dict(count=15), dict(gap=96), dict(needs=(97,)*8)):
        with pytest.raises(ValueError):
            f.Control.read(replace(msg, **bad).pack(), LADDERS[500])


def test_pieces():
    original = tuple(bytes(range(i, i+24)) for i in range(0, 72, 24))
    encoded = pieces(original, 3, 3)
    assert [part.hex() for part in encoded] == [
        "d9a5215d3448ccb0d6aa2e523b47c3bf562aaed2bbc7433f",
        "18e4fd01cf332ad616eaf30fc13d24d838c4dd21ef130af6",
        "a1dc5b264835b2cf96eb6c117f0285f8dea32459374acdb0"]
    assert pieces(original, 255, 1)[0].hex() == "1c67ea91ed961b60fb800d760a71fc87cfb439423e45c8b3"
    assert recover(3, dict(enumerate(encoded, 3))) == bytes(range(72))
    assert int.from_bytes(checksum(0x97a3, 0, 1, b"HELLO"), "little") == 0xec55bebb


def test_window():
    tx, rx = Writer(123, 24), Reader(123)
    for i in range(260):
        raw = bytes([i % 256])*100
        tx.queue.extend(raw)
        parts, = tx.round(MODES["DATAC3"], 1)
        data = f.Data(i % 16, i % 16, parts)
        assert f.Data.read(data.pack(126), 24, LADDERS[500], 3) == data
        assert rx.add(parts[0]) == raw
        assert not rx.add(parts[0])
        tx.confirm(f.Control(base=rx.base % 16))
        assert not tx.pending
    with pytest.raises(BadBlock):
        rx.add(f.Segment(4, 1, 0, 0, (bytes(24),)))
