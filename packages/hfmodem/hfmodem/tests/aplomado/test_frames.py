# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hashlib import sha256
import zlib

import pytest

from hfmodem.core import cbor
from hfmodem.aplomado import frames as f, messages as m

FRAMES = {
    'connect': '32017d00000112348606b8aa152a501c8606b8aa152a5004a464676561726247316570726f746f6f6f686632383030'
          '2d6c322d76332e3264636f6d7082647a737464647a6c696264636170738364636861746466696c656371736f',
    'conn_ack': '32027d00000112348606b8aa152a50048606b8aa152a501ca66761636b5f7365710163736e720c6365766d2d687265'
          '635f6765617262473264636f6d7082647a737464647a6c696264636170738364636861746466696c656371736f',
    'data_chat': '32031001000212348606b8aa152a501c8606b8aa152a50040000000048454c4c4f',
    'data_burst': '320a0002000312348606b8aa152a501c8606b8aa152a500402000b00046ed302000000000046495253542050415254'
          '208780792e02040000000b4c4153549049435e',
    'sack_data': '32040000000912348606b8aa152a50048606b8aa152a501c00020001d10018e4',
    'sack_missing_first': '32040000000a12348606b8aa152a50048606b8aa152a501c0003000250020e00',
    'sack_repeat_rv1': '32040000000b12348606b8aa152a50048606b8aa152a501c000300004a00fd00',
    'disconnect': '32080800000c12348606b8aa152a501c8606b8aa152a5004a16269646e4445204e3043414c4c2d3720534b',
    'qsy_request': '320b0000000d12348606b8aa152a501c8606b8aa152a5004a4637169640167667265715f687a1a00d7ddb86c66616c'
          '6c6261636b5f736563181e666e6172726f77f4',
    'qsy_accept': '320c0000000e12348606b8aa152a50048606b8aa152a501ca46371696401626f6bf565737461676566616363657074'
          '67667265715f687a1a00d7ddb8',
    'cq': '3206080000148606b8aa152a501c4c73c719428580014351204351204445204e3043414c4c2d37',
    'contact_exchange': '32060c0a00158606b8aa152a501c8606b8aa152a5004a3616d02617866353939204354617322',
    'group_chat': '3206080100168606b8aa152a501ca999f0662ce9000148454c4c4f20414c4c',
}


@pytest.mark.parametrize('name', FRAMES)
def test_frames(name):
    wire = bytes.fromhex(FRAMES[name])
    frame = f.decode(wire)
    assert frame.encode() == wire
    for n in range(22):
        with pytest.raises(ValueError):
            f.decode(wire[:n])


def test_contents():
    def frame(name):
        return f.decode(bytes.fromhex(FRAMES[name]))

    call = frame('connect')
    assert (call.src, call.dst, call.session) == ('N0CALL-7', 'N0CALL-1', 0x1234)
    assert call.body == dict(gear='G1', proto=f.PROTOCOL, comp=['zstd', 'zlib'], caps=['chat', 'file', 'qso'])
    assert call._replace(body=dict(reversed(call.body.items()))).encode() == call.encode()
    assert frame('data_chat').body == f.Part(1, 16, 0, b'HELLO')
    assert frame('sack_data').body == f.Ack(2, 1, True, 0, 'G2', 0, 12, -14)
    assert frame('sack_missing_first').body == f.Ack(3, 2, False, 0, 'G2', 2, 7)
    assert frame('sack_repeat_rv1').body == f.Ack(3, 0, False, 1, 'G1', 0, -1.5)
    assert frame('group_chat').dst == '#TEST'
    assert frame('cq').dst == 'CQ'
    assert frame('contact_exchange').body == m.datagram(10, dict(s=-3, m=2, x='599 CT', n=''))
    assert frame('qsy_request').body['freq_hz'] == 14147000


def test_short():
    ack = f.Ack(77, 7, True, 0, 'N1H', 3, 9.5, -14.25)
    for robust, value in enumerate(('a81234004d3c074f399b0f40', 'ac1234004d3c074f39626e86')):
        wire = bytes.fromhex(value)
        assert ack.short(0x1234, robust) == wire[:9]
        assert f.read_short(wire, 0x1234) == ack
        with pytest.raises(ValueError):
            f.read_short(wire, 1)


def test_reports():
    for narrow in (False, True):
        for gear in 'G0 G1 G1H G2 G3 G4 G5 G6 G7 N0 N1 N1H N2 N2H N3 N4 N5'.split():
            ack = f.Ack(7, 0, False, 2, gear, 0, 12.25, -14.75)
            frame = f.Frame(f.ACK, 'A', 'B', 1, 2, ack.flags(narrow), 0, ack)
            assert f.decode(frame.encode()).body == ack._replace(snr=12, evm=-15)
    raw = bytes.fromhex('a263736e72f93c006365766dfa47c35000')
    assert f.fields(raw) == dict(snr=1, evm=100000)
    with pytest.raises(ValueError):
        cbor.decode(raw)


def test_recover_parts():
    burst = bytearray.fromhex(FRAMES['data_burst'])
    assert f.decode(burst).body == (f.Part(2, 0, 0, b'FIRST PART '), f.Part(2, 4, 11, b'LAST'))
    burst[-1] ^= 1
    with pytest.raises(ValueError):
        f.decode(burst)
    assert f.decode(burst, damaged=True).body == (f.Part(2, 0, 0, b'FIRST PART '), None)
    burst[3] ^= 1
    with pytest.raises(ValueError):
        f.decode(burst, damaged=True)


def test_compression():
    assert f.compress(b'a' * 23, f.COMP)[0] == 0
    assert f.compress(bytes(range(64)), f.COMP)[0] == 0
    for method in f.COMP:
        code, packed = f.compress(bytes(f.LIMIT), [method])
        assert code == (1 if method == 'zstd' else 2)
        assert f.expand(code, packed) == bytes(f.LIMIT)
        for bad in (packed[:-1], packed + b'!'):
            with pytest.raises(ValueError):
                f.expand(code, bad)
        with pytest.raises(ValueError):
            f.expand(code, packed, f.LIMIT - 1)
    frame = f.Frame(f.DATAGRAM, 'A', 'B', 1, 0, 10, 1, zlib.compress(b'hello'))
    assert m.message(frame) == 'hello'


def test_file_and_bulletin():
    text = b'line\n' * 10000
    raw = m.file_transfer('log', text)
    assert m.read_file(raw) == ('log', text)
    with pytest.raises(ValueError):
        m.read_file(raw[:-1])
    digest = sha256(text).digest()[:8]
    bid = int.from_bytes(f.checksum(b'Anews' + digest))
    header = dict(op='hdr', bid=bid, title='news', size=len(text), nblk=2, bsz=64, comp=2, sha8=digest)
    reader = m.Bulletins()
    packed = zlib.compress(text)
    for i in (1, 0):
        block = dict(op='blk', orig='A', bid=bid, idx=i, nblk=2, data=packed[i*64:i*64+64])
        assert reader.take('B', block) is None
    assert reader.take('A', header) == ('A', 'news', text.decode())
