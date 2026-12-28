# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hashlib import sha256

import numpy as np
import pytest

from hfmodem.goshawk.opening import generate, pilot
from hfmodem.goshawk.framing import Header, matrix, rotation, address, word, gray
from hfmodem.goshawk.wave import FRONT, PILOT, Burst, Block
from hfmodem.goshawk.modes import CONTROL, MODES, labels
from hfmodem.goshawk.codec import encode
from .test_codes import digest, numbers

CALL = bytes.fromhex('1584b0523700000dab3e9b3c8b0012348a000000')


def test_opening():
    fronts, n4 = generate()
    assert fronts == FRONT
    tones = bytes(t for band in (1200, 500, 2400, 'T32') for t in fronts[band])
    assert sha256(tones).hexdigest() == '6d62e56214111e1fd4641a87ef94a36afb96d3de196710edce46d6be429947e8'
    assert sha256(np.array(n4, '<u2').tobytes()).hexdigest() == (
        'cac05f10fdf9d83bbbbee0a054e3e90e6c70ef1b9659074a675b009bd345b5b4')
    np.testing.assert_allclose(PILOT[200], np.exp(2j*np.pi*np.array(n4)/1024))
    phases = pilot(4, 71, 64)
    np.testing.assert_allclose(phases, n4, rtol=0, atol=.25)
    np.testing.assert_allclose(phases, pilot(4, 71, 128), rtol=0, atol=1e-6)


def test_headers():
    assert [word(i) & 63 for i in (0, 1, 320, 1023)] == [20, 23, 5, 37]
    assert [[address(c, w) for w in (6, 5, 3)] for c in ('W1AW', 'W1AW-7', 'N0CALL')] == [
        [18,18,2], [16,16,0], [53,21,5]]
    assert [digest(np.packbits(matrix(b))) for b in (1200, 500, 2400, 'tone')] == [
        'ae2ea974d75c6a86', '89153d38909e2861', '5b2ce4946aaacba1', 'df6b8da186837978']
    assert numbers(matrix('reserved')) == '167a7a02096d4480'
    for rec, count, value, hexstr in [
        (9,1,0x5005,'be19aa88a09f106442fab80e3a4f69dff8e1b48b0cd321a9'),
        (18,12,0xa2eb,'2d1b3d38d89a239812a63b686c60513a462017c3e3cfd015'),
        (17,3,0x4086,'b45da7a9367d4817b7dd7bceefae23846a1fdaa068f40475fbfa184d0f2a809515ac86964008cb8f82ac5be73c769263'),
        (31,1,0x4823,'07e0557b1657e4950c180db6a94770aa44e97d08ecc83fa4e7'),
        (52,2,0x205d,'1c8d2e9c59ea8eec9002ba32afbe4f778021132b243b3a3285')]:
        h = Header(MODES[rec], count)
        assert h.value == value
        assert np.packbits(h.symbols().view(float) > 0).tobytes().hex() == hexstr
    assert numbers(Header(MODES[3], 0).symbols()) == 'd381ddbba98077ec'
    h = Header(MODES[7], 2)
    assert h.value == 0x1097
    assert numbers(h.symbols()) == '1eee2123702c4295'


def test_rotation():
    for j, c, rows, expected in [
        (2, 24, 20, '5324d403e814207c'),
        (12, 24, 20, '81fb0e04237dadac'),
        (40, 48, 40, '9b924601bf5c6c3d'),
        (4, 10, 24, '8196a09c04c73351'),
        (5, 24, 40, 'b393978842a0fa3d')]:
        assert numbers(rotation(j, c, rows)) == expected


@pytest.mark.parametrize('rec,lengths', [
    (9, [15744, 24960, 80256]),
    (48, [11136, 15744, 43392]),
    (49, [7680, 8832, 15744]),
    (11, [11136, 15744, 43392]),
    (23, [8832, 11136, 24960]),
    (31, [18240, 29760, 98880]),
    (50, [11328, 15936, 43584]),
    (51, [15936, 25152, 80448]),
    (40, [34368, 62016, 227904]),
])
def test_lengths(rec, lengths):
    assert [Header(MODES[rec], n).samples for n in (1,2,8)] == lengths


def test_200_carrier_power():
    tx = Burst(MODES[40], (Block(bytes(22)),), front=False)
    wave = tx.render()
    symbols = wave[160+1344:-160].reshape(-1, 192)[:, 32:]
    cells = np.fft.rfft(symbols, axis=1)/80
    np.testing.assert_allclose(abs(cells[:12, 26:36]), 1., atol=1e-12)
    np.testing.assert_allclose(abs(cells[12:, 29:33]), np.sqrt(10/4), atol=1e-12)
    np.testing.assert_allclose(np.mean(symbols**2, axis=1), 5., atol=1e-12)


def test_tone_lengths():
    for rec, lengths in [(3, [5.2,14.8,20]), (4,[4,10.4,14.4]), (0,[6.4,19.2,25.6]), (8,[2.24,5.312,6.464])]:
        assert [Header(MODES[rec], n, d).samples/8000 for n,d in [(0,False),(1,False),(1,True)]] == lengths


@pytest.mark.parametrize('rec,length,data_digest', [
    (3, 160000, '9deb82e54cab2d2c'),
    (4, 115200, '044609e14fc37e1a'),
])
def test_doubled_tone_words(rec, length, data_digest, monkeypatch):
    from hfmodem.goshawk import wave
    control = Block(bytes.fromhex('c0c0002d 010100 1100'), 0x9463b480)
    data = Block(b'\x05hello', 0x79db37a0)
    tx = Burst(MODES[rec], (control, data), double=True)
    render = wave.tone_wave

    def check(header, words):
        assert [digest(np.packbits(w)) for w in words] == [
            'e67aa03a547a1fb2', '47dfddf822a15d0c', data_digest]
        return render(header, words)

    monkeypatch.setattr(wave, 'tone_wave', check)
    assert len(tx.render()) == length


def test_connect():
    block = Block(CALL, 0xc0c0c0)
    b = Burst(MODES[9], (block,), 'N0CALL-1', front=False)
    assert b.header.value == 0xf0a1
    wave = b.render()
    assert len(wave) == 13184
    np.testing.assert_allclose(wave[[160,200,1000,1600,2000,3000,7000,12000]],
                               [-2.4389,2.4237,2.4237,1.8343,-2.8284,.4409,-.8635,-1.3280], atol=.00006)
    assert np.mean(wave[160:-160]**2)**.5 == pytest.approx(3.44, abs=.01)
    b = Burst(MODES[3], (block,), 'N0CALL-1')
    assert len(b.render()) == 41600
    assert numbers(b.header.symbols()) == '8e6ac61fd707ecf1'
    assert numbers(gray(labels(encode(CONTROL, CALL, block.mask), 4))) == '5df23cf33a067345'
