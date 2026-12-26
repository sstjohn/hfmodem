# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from random import Random
import zlib

import pytest

from hfmodem.goshawk import dictionary as d
from hfmodem.goshawk.transfer import _piece

VECTOR = bytes.fromhex('f3005a9c0fa930c20d1dc341113f380400')
HELLO = b'Hello from W1AW. ' * 9


@pytest.fixture(scope='module')
def peer():
    dots, starts = d._dots(d.PICTURE.read_bytes())
    data = bytearray(d.SIZE)
    for dot, offsets in zip(dots.tolist(), starts.tolist()):
        for p in offsets:
            if p >= 0:
                for j, rank in enumerate(dot):
                    if rank != 80:
                        assert data[p+j] in (0, d.ALPHABET[rank])
                        data[p+j] = d.ALPHABET[rank]
    assert 0 not in data
    coords, at, *_ = d.load()
    assert d.LETTERS[coords[at]].tobytes() == data
    return bytes(data)


def test_picture(peer):
    picture = d.PICTURE.read_bytes()
    assert (b'tEXtComment\0These are values a station must use to interoperate with Data2G.\n'
            b'The author of this file claims no copyright over them.') in picture
    cells, pixels = d.layout()
    assert sorted(cells) == list(range(81)) and cells[0] == 40
    assert sorted(pixels) == list(range(81**2)) and pixels[0] == 3280
    dots, starts = d._dots(picture)
    exact = (dots != 80).all(axis=1)
    assert (starts[~exact] >= 0).sum() == 60
    assert {d.LETTERS[dot].tobytes() for dot in dots[exact]} == {
        peer[i:i+3] for i in range(len(peer)-2)}


def test_damaged_picture():
    data = d.PICTURE.read_bytes()
    header = b'IHDR' + (728).to_bytes(4, 'big') + data[20:29]
    wrong_size = data[:12] + header + zlib.crc32(header).to_bytes(4, 'big') + data[33:]
    for i in (0, 12, 20, 51, len(data)//2, len(data)-1):
        with pytest.raises(ValueError, match='Damaged'):
            d._dots(data[:i]+bytes([data[i] ^ 1])+data[i+1:])
    for bad in (data[:-1], data+b'x', b'', wrong_size):
        with pytest.raises(ValueError, match='Damaged'):
            d._dots(bad)


def test_follow_both_ways(peer):
    dots, starts = d._dots(d.PICTURE.read_bytes())
    matches = {d.LETTERS[dot].tobytes(): offsets.tolist()
               for dot, offsets in zip(dots, starts) if 80 not in dot}
    for data in (peer[:87], peer[-76:], b'\0'+peer[496:789]+b'\xff', HELLO):
        expected = bytearray([1])*d.SIZE
        for i in range(len(data)-2):
            for p in matches.get(data[i:i+3], ()):
                if p < 0:
                    continue
                for step, j in ((-1, -1), (1, 0)):
                    while (0 <= i+j < len(data) and 0 <= p+j < d.SIZE
                           and data[i+j] == peer[p+j]):
                        expected[p+j] = data[i+j]
                        j += step
        assert d._partial(data, 1) == expected


def test_section_13(peer):
    assert zlib.decompressobj(-15, zdict=peer).decompress(VECTOR) == HELLO
    assert d.expand(VECTOR + bytes(32)) == HELLO
    fragment = peer[2345:2410]
    packed = d.shrink(fragment)
    assert len(packed) < 10
    assert zlib.decompressobj(-15, zdict=peer).decompress(packed) == fragment


def test_position_tags_and_repeats(peer):
    for i, (low, tag) in enumerate(zip(d._LOW, d._TAG, strict=True)):
        assert low != tag
        assert low + 256*((tag-low) % 256 - 1) == i
    encoder = zlib.compressobj(wbits=-15, zdict=peer)
    packed = encoder.compress(peer*16) + encoder.flush()
    assert d.expand(packed) == peer*16


@pytest.mark.parametrize('bad', [b'', b'\x07', VECTOR[:-1], VECTOR+b'\0\1', VECTOR*2])
def test_damaged_stream(bad):
    with pytest.raises(ValueError, match='Invalid Data2G deflate'):
        d.expand(bad)


@pytest.mark.parametrize('history', [b'', b'\0The weather is fine.\xff', b'previous record\0'*300])
def test_zlib_peer(peer, history):
    rng = Random(41)
    preset = peer + history[-4096:]
    samples = [b'', b'\0'*65536, b'\xff'*65536, bytes(range(256)), rng.randbytes(4096),
               b'\xff\0'+peer[-127:]+history[:12], peer[254:520]*40, history[-300:]*5]
    for n in (1, 4, 75, 1000, 4096):
        samples.append(bytes(rng.choices(d.ALPHABET, k=n)))
        samples.append(bytes(rng.choices(range(250), k=n)))
    for _ in range(12):
        samples.append(b' '.join(peer[i:i+rng.randrange(3, 20)]
                                 for i in rng.choices(range(4096), k=50)))
    for data in samples:
        encoder = zlib.compressobj(9, wbits=-15, zdict=preset)
        packed = encoder.compress(data) + encoder.flush()
        assert d.expand(packed, history) == data
        sent = d.shrink(data, history)
        if len(set(data+history[-4096:])) == 256:
            assert sent is None
        else:
            decoder = zlib.decompressobj(-15, zdict=preset)
            assert decoder.decompress(sent) == data
            assert decoder.eof and not decoder.unused_data


def test_no_filler():
    for data, history in ((bytes(range(256))*4, b''), (bytes(1000), bytes(range(1, 256)))):
        assert d.shrink(data, history) is None
        piece = _piece(data, 64, True, history)
        assert not piece.compressed
        assert piece.payload == piece.raw == data[:64]
