# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.ax25.kiss import AirChecksums, Parser, encode

SABM = bytes.fromhex('966282848640e09664b0b2b440613f')
UA = bytes.fromhex('966282848640609664b0b2b440e173')
DATA = bytes.fromhex('966282848640e09664b0b2b4406120f0') + b'hello from linux\r'


@pytest.mark.parametrize('port,raw,tail', [
    (8, UA, b'\xa3\xf9'), (2, DATA, b'\xb2\x32'),
    (8, SABM, b'\xa2\x0a'), (2, SABM, b'\xda\x18'),
])
def test_checked_data(port, raw, tail):
    parser = Parser(checksums=True)
    bad = encode(raw + tail[:1] + bytes([tail[1] ^ 1]), port=port)
    good = encode(raw + tail, port=port)
    wrong_type = 2 if port == 8 else 8
    stream = bad + encode(raw + tail, port=wrong_type) + good + encode(raw + tail)
    assert [f for b in stream for f in parser.feed(bytes([b]))] == [
        (0, 0, raw), (0, 0, raw + tail)]
    assert parser.dropped == 2
    assert Parser().feed(good) == [(port, 0, raw + tail)]
    assert AirChecksums().strip(raw + tail) == raw


def test_air_checks_stop_per_source_including_ssid():
    rx = AirChecksums()
    assert rx.strip(UA + b'\xa3\xf9') == UA
    other = SABM[:13] + b'\x63\x3f'
    assert rx.strip(other) == other
    checked = DATA + b'\xb2\x32'
    assert rx.strip(checked) == DATA
    assert rx.strip(SABM) == SABM
    assert rx.strip(checked) == checked
    assert rx.strip(UA + b'\xa3\xf9') == UA + b'\xa3\xf9'


def test_air_mismatch_is_data():
    rx = AirChecksums()
    bad = DATA + b'\xb2\x33'
    assert rx.strip(bad) == bad
    assert rx.strip(DATA + b'\xb2\x32') == DATA + b'\xb2\x32'


def test_checked_frame_with_escaped_payload_and_trailer():
    raw = bytes.fromhex('829898404040e09664b0b2b4406103f0') + b'hello from linux\r\xc0\xdbl'
    wire = encode(raw + b'\x8d\xdb', port=2)
    parser = Parser(checksums=True)
    assert [f for b in wire for f in parser.feed(bytes([b]))] == [(0, 0, raw)]
    assert parser.feed(encode(b'', port=8) + encode(b'x', port=2) + encode(b'abc', 1, 8)) == [
        (8, 1, b'abc')]
    assert parser.dropped == 2


@pytest.mark.parametrize("chunk", [1, 2, 7, 4096])
def test_incremental_escape_and_commands(chunk):
    payload = bytes(range(256))
    wire = b'noise' + encode(payload) + encode(b'\x0a', 1) + encode(b'two', 0, 2)
    parser = Parser()
    got = []
    for i in range(0, len(wire), chunk):
        got.extend(parser.feed(wire[i:i + chunk]))
    assert got == [(0, 0, payload), (0, 1, b'\x0a'), (2, 0, b'two')]
    assert parser.dropped == 0
    assert encode(b'\xc0\xdb') == b'\xc0\x00\xdb\xdc\xdb\xdd\xc0'


@pytest.mark.parametrize("bad", [b'\xc0\0\xdbxgarbage', b'\xc0\0\xdb', b'\xc0\0' + bytes(2049)])
def test_malformed_frame_resynchronises(bad):
    parser = Parser()
    assert parser.feed(bad + encode(b'good')) == [(0, 0, b'good')]
    assert parser.dropped == 1


def test_size_boundary():
    assert Parser().feed(encode(bytes(2048))) == [(0, 0, bytes(2048))]
    with pytest.raises(ValueError):
        encode(bytes(2049))
