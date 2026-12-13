# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from pathlib import Path

import pytest

from hfmodem.shrike import arq, p4frame, spec
from hfmodem.shrike.p4host import P4Host, P4Outbox
from hfmodem.tests.evidence import require_input
from hfmodem.winlink.lzhuf import LzhufError, crc16, decompress
from hfmodem.winlink.message import Message
from hfmodem.winlink.session import B2FSession


FIXTURES = Path(__file__).parent / 'fixtures' / 'p4-transparent-1912'


def _frame(data, status=0):
    encoded = p4frame.encode_field(data, p4frame.Status.from_byte(status))
    frame = p4frame.decode_field(encoded, data_bytes=len(data))
    assert frame is not None
    return frame


def _queued():
    link = arq.PactorArq(arq.ArqIO())
    link.state = arq.State.CONNECTED
    return link, P4Outbox(link)


def _blocks(source):
    pos, data = 9, bytearray()
    # The recorded field opens with the last title byte and the FBB offset.
    assert source[:9] == b'E\x00000000\x00'
    while pos + 2 <= len(source) and source[pos] == 2:
        size = source[pos + 1] or 256
        assert pos + 2 + size <= len(source)
        data += source[pos + 2:pos + 2 + size]
        pos += 2 + size
    assert source[pos:pos + 1] == b'\x04'
    assert pos + 2 == len(source)
    assert (sum(data) + source[pos + 1]) & 255 == 0
    return bytes(data)


def test_recorded_s2_control_bytes():
    record = json.loads(require_input(FIXTURES / 's2-body.json').read_text())
    receiver = P4Host()
    wire, source = bytearray(), bytearray()
    for row in record['frames']:
        field = bytes.fromhex(row['payload_hex'])
        frame = _frame(field, row['status'])
        assert frame.status.source_mode == 0
        wire += field.rstrip(b'\x1e')
        source += receiver.accept(frame, counted=True)

    assert len(wire) == 453
    assert len(source) == 446
    assert [i for i, byte in enumerate(source) if byte == 0x1c] == [20, 41, 225]
    assert [i for i, byte in enumerate(source) if byte == 0x1d] == [43, 59]
    assert [i for i, byte in enumerate(source) if byte == 0x1e] == [30, 193]
    blob = _blocks(source)
    assert len(blob) == 431
    assert blob[:2] == b'\x43\xf2'
    assert crc16(blob[2:]) == 0xf243
    message = decompress(blob)
    assert len(message) == 567
    assert b'Subject: NO PHONE\r\n' in message
    link, outbox = _queued()
    assert link.on_host_data(bytes(source))
    for row in record['frames']:
        field = bytes.fromhex(row['payload_hex'])
        assert outbox.transfer(len(field)) == field.rstrip(b'\x1e')
        outbox.commit()
    assert not outbox.queued
    assert link.payload_ledger.confirmed == 446
    with pytest.raises(AssertionError):
        _blocks(wire)
    with pytest.raises(LzhufError, match='CRC mismatch'):
        decompress(bytes(wire[11:267]))


def test_short_body_p4_round_trip():
    message = Message.parse(require_input(FIXTURES / 'short-test.b2f').read_bytes())
    session = B2FSession('W9SSJ', outbox=[message])
    body = bytearray()
    session._send_body(session._out[0], 0, body)
    assert message.mid == 'L2IGZZ32BX6G'
    assert len(body) == 194
    assert body[:2] == b'\x01\x1c'
    assert body.count(0x1c) == 2
    assert body.count(0x1d) == body.count(0x1e) == 0

    link, outbox = _queued()
    assert link.on_host_data(bytes(body))
    receiver = P4Host()
    wire, delivered = bytearray(), bytearray()
    counter = 0
    while outbox.queued:
        size = 31 if counter == 0 else 40
        payload = outbox.transfer(size)
        assert payload
        wire += payload
        delivered += receiver.accept(_frame(payload.ljust(size, b'\x1e'), counter & 3),
                                     counted=True)
        outbox.commit()
        counter += 1

    # S2's recorded binary body requires supervisor pairs on the P4 wire.
    assert len(wire) == 196
    assert wire == body.replace(b'\x1c', b'\x1c|')
    assert delivered == body
    assert link.payload_ledger.confirmed == 194
    assert link.payload_ledger.pending == 0


def test_p4_control_bytes_round_trip():
    data = b'A\x1cB\x1dC\x1e'
    link, outbox = _queued()
    assert link.on_host_data(data)
    payload = outbox.transfer()
    assert payload == b'A\x1c|B\x1c}C\x1c~'
    receiver = P4Host()
    assert receiver.accept(_frame(payload.ljust(31, b'\x1e'))) == data


@pytest.mark.parametrize('protocol,level', [
    (spec.Protocol.PACTOR1, arq.P1_SPEED_LEVEL),
    (spec.Protocol.PACTOR3, 3),
], ids=['p1', 'p3'])
def test_legacy_control_bytes(protocol, level):
    class IO(arq.ArqIO):
        def __init__(self):
            self.received = bytearray()

        def deliver(self, data):
            self.received += data

    io = IO()
    link = arq.PactorArq(io)
    link.state = arq.State.CONNECTED
    data = b'A\x1cB\x1dC\x1e'
    assert link.on_host_data(data)
    wire = bytes(link._outbuf)
    assert wire == b'A\x1c|B\x1c}C\x1c~'
    link._accept_field(level, wire + b'\x1e' * 4, 0, protocol)
    assert io.received == data
