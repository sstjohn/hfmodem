# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import hashlib

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.kahu import draft, fec, link, mfsk, ofdm


def _numbers(text):
    return np.fromstring(text, dtype=np.uint8, sep=' ')


def _measured_mfsk_bins(audio, r1_symbols):
    phase = np.unwrap(np.angle(hilbert(audio)))
    bins = []
    starts = [1344 * index for index in range(16)]
    windows = [(start + 384, start + 1344, 48, 50) for start in starts]
    start = 16 * 1344
    size, count, spacing = (672, 32, draft.RATE / 672) if r1_symbols else (1344, 48, 50)
    symbols = (len(audio) - start - 48) // size
    windows += [(start + index * size + (96 if r1_symbols else 384),
                 start + (index + 1) * size, count, spacing)
                for index in range(symbols)]
    for first, last, count, spacing in windows:
        frequency = np.mean(np.diff(phase[first:last])) * draft.RATE / (2 * np.pi)
        bins.append(round((frequency - draft.CENTRE_HZ) / spacing + (count - 1) / 2))
    return np.array(bins)


def test_conventions():
    assert [f'{int(draft.m64(value)):016x}' for value in range(4)] == [
        'e220a8397b1dcdaf', '910a2dec89025cc1', '975835de1c9756ce', '1d0b14e4db018fed']
    assert draft.golden(352) == 219
    assert draft.golden(205, True) == 127
    assert draft.crc16(b'123456789') == 0x29B1
    assert draft.crc32(b'123456789') == 0xCBF43926


def test_frame_and_tiny_values():
    frame = link.pack(link.Frame(3, link.TURN_FLAG, 0x123456, b'ION'))
    assert frame.hex() == '030156341203494f4e000000000000000000000000000000000000008a6b948e'
    assert link.tiny_ack(link.Ack(3, 0x2d, 12, turn=True)) == (1, 0x64b7)
    assert (2, link.answer(link.Answer(-9, compression=True, slice=2, capabilities=15))) == (2, 0x7d0f)
    assert (link.POLL, 0) == (3, 0x0000)
    assert (link.TURN, (round(-7) + 24) | 1 << 6) == (4, 0x0051)
    assert (link.DISCONNECT, 0) == (6, 0x0000)
    assert (link.DISCONNECT_ACK, 0) == (7, 0x0000)


@pytest.mark.parametrize(('modulation', 'cells', 'digest'), [
    ('QPSK', 396, 'b743e804a9f7b963f84548c8c3905181b825af98d383bd9f872c85afa9d69fb7'),
    ('8PSK', 264, 'ac56874c090c2a365df3a740b2c51877f08483d6549cf2add424e8b61ae693fd'),
    ('16QAM', 220, 'ffb3049c2dbca33b50c784bbdcb982226f3153e146d41e9c4d2227969e4aca2b'),
    ('64QAM', 132, '3cc2afc15d1741d8cabc12c3c7e5c21afb0839a61d8d4856baa952b2185e61e9'),
])
def test_ofdm_labels(modulation, cells, digest):
    bits = np.array([((13 * index + 5) >> 2) & 1 for index in range(731)], np.uint8)
    labels = ofdm.data_labels(bits, modulation)
    assert len(labels) == cells
    assert hashlib.sha256(labels).hexdigest() == digest


def test_mfsk_values():
    source = (11 * np.arange(205) + 7) % 32
    assert hashlib.sha256(mfsk.data_values(source)).hexdigest() == (
        'd24db01f978aba04d868550394365cb4aa9329e948e42cf9a3537491946d5a8b')


def test_r1_complete_tone_vector():
    from hfmodem.kahu.transmit import Burst, seconds, wave

    preamble = _numbers('1 7 25 28 37 13 43 31 46 40 22 19 10 34 4 16')
    header = _numbers('''
        27 18 12 14 25 15 1 23 7 9 29 0 15 2 0 24
        1 8 7 20 30 14 10 1 23 25 30 19 11 6 26 4
        28 9 7 17 6 13 8 9 5 7 10 7 30 20 1 11
        6 30 22 19 3 27 26 6 29 21 19 21 31 19 14 25
    ''')
    data = _numbers('''
        3 20 21 25 24 21 3 21 23 16 18 17 27 19 13 13
        0 5 26 13 24 6 18 8 1 26 27 15 2 12 24 9
        15 13 1 29 28 24 26 11 19 14 24 17 2 29 10 11
        25 1 8 2 30 17 28 14 7 27 0 21 17 17 29 7
        9 29 28 29 4 24 11 14 4 10 13 9 27 13 29 3
        25 13 17 17 7 3 10 16 28 21 0 17 11 20 0 19
        4 26 18 2 22 20 5 19 21 15 27 20 16 12 10 1
        0 5 24 8 5 30 11 9 17 23 22 1 5 14 27 30
        18 21 6 29 3 0 27 26 6 18 5 7 20 14 8 15
        7 21 29 14 18 20 0 3 3 30 0 18 5 0 15 30
        9 4 25 29 11 28 20 23 15 18 7 24 23 29 11 28
        6 4 30 18 5 16 25 24 25 22 13 19 5 30 29 13
        18 16 2 2 25 22 4 4 9 3 10 0 27
    ''')
    frame = bytes.fromhex('030156341203494f4e000000000000000000000000000000000000008a6b948e')
    header_values = mfsk.header_values('R1', 0x25a1, data_bits=1025)
    symbols = fec.gf_encode(fec.frame_symbols(frame), '1/4')
    data_values = mfsk.data_values(symbols)
    assert np.array_equal(mfsk.preamble(), preamble)
    assert seconds(Burst(1, 0x25a1, None, (frame,))) == 4.215
    assert draft.crc16(bytes.fromhex('25a100008401'), 0x6a39) == 0x4cc9
    assert np.array_equal(mfsk.bins(header_values, 0, 32), header)
    assert np.array_equal(mfsk.bins(data_values, 64, 32), data)
    assert np.array_equal(_measured_mfsk_bins(
        wave(Burst(1, 0x25a1, None, (frame,))), True),
        np.r_[preamble, header, data])
    assert data[-1] == 27
    assert 1500 + (27 - 15.5) * (1000 / 14) == pytest.approx(2321.4285714285716)


def test_r0_complete_tone_vector():
    from hfmodem.kahu.transmit import Burst, seconds, wave

    preamble = _numbers('1 7 25 28 37 13 43 31 46 40 22 19 10 34 4 16')
    header = _numbers('''
        40 42 2 17 11 14 20 9 17 45 30 4 41 46 37 8
        0 31 9 4 35 14 7 29 46 5 18 47 11 27 28 42
        26 2 17 41 39 22 16 25 5 15 19 25 11 31 32 6
    ''')
    assert draft.crc16(bytes.fromhex('15ae64b7')) == 0x956d
    values = mfsk.header_values('R0', 0x15ae, extra=0x64b7)
    assert np.array_equal(mfsk.bins(values, 0, 48), header)
    assert np.array_equal(_measured_mfsk_bins(
        wave(Burst(0, 0x15ae, 0x64b7, ())), False),
        np.r_[preamble, header])
    assert seconds(Burst(0, 0x15ae, 0x64b7, ())) == 1.793
    assert header[-1] == 6
    assert 1500 + (6 - 23.5) * 50 == 625


@pytest.mark.parametrize(('rate', 'digest'), [
    ('1/4', '1e9c17dffd7f68655f5405a97d6f2d6ef8dee7cf682c0f91bae26b73af19b1a6'),
    ('1/3', '1004802d46f7027a263a6bbaea1a34b0d311f7ee48ea38b630691aa94f81034a'),
    ('1/2', '95ff697c817caf4fd9241e7924fd9eeb4912c919f0e6317729eecbd35273388e'),
    ('2/3', '045689f7aa809484d8a4e65ed4e194dcffcc3bf9527e98dbb151c0126d7c433f'),
    ('3/4', '9773586a7461cf9d75c67651a618532de0b4a65dedae103e0a5a1ade08ddb35d'),
    ('5/6', '913adc97f8ef2ab8f3e4ffda27e7e48c9e82cbb1a129e06cfe2f1c3965414896'),
])
def test_binary_code(rate, digest):
    information = np.array([((7 * index + 3) % 11) % 2 for index in range(1440)], np.uint8)
    coded = fec.binary_code().encode(information, rate)
    assert hashlib.sha256(np.packbits(coded)).hexdigest() == digest


def test_short_code():
    information = np.array([((5 * index + 1) % 7) % 2 for index in range(256)], np.uint8)
    coded = fec.binary_code(16).encode(information)
    assert hashlib.sha256(np.packbits(coded)).hexdigest() == (
        'a3e5cb1315a645d581b2072db0b93ce8fe44aa6515c9643b1cadb8b3b5a7ed84')


@pytest.mark.parametrize(('rate', 'digest'), [
    ('1/4', '592f2bdadeb47350ee32a446470826b862725fe83c0fbec6efcf554c3a94b94a'),
    ('1/3', 'c7fc68fe85d0220b25144ff47a61f4b9aea57ff269d535d01ca20f5b92ca96b7'),
    ('1/2', '0068fe02ed0633b30ae314384e622065d11f4c1dccbf8ce8c1b02333dd1ba0d7'),
    ('2/3', '1389f796022ecb6cb04e594ea53b168ff02045b13866df716d19a159a229e385'),
])
def test_gf_code(rate, digest):
    bits = np.array([((5 * index + 1) % 7) % 2 for index in range(256)], np.uint8)
    placed = np.zeros(260, np.uint8)
    placed[(53 * np.arange(256)) % 260] = bits
    information = (placed.reshape(-1, 5) @ (1 << np.arange(4, -1, -1))).astype(np.uint8)
    assert information.tolist() == [
        20, 18, 9, 4, 18, 11, 13, 20, 18, 9, 4, 18, 9, 13, 22, 18,
        9, 4, 18, 9, 5, 22, 26, 9, 4, 18, 9, 5, 22, 26, 8, 4,
        18, 9, 4, 22, 27, 9, 4, 18, 9, 0, 18, 27, 13, 4, 18, 9,
        4, 18, 27, 13,
    ]
    assert hashlib.sha256(fec.gf_encode(information, rate)).hexdigest() == digest


def test_release_lengths(monkeypatch):
    from hfmodem.kahu import transmit
    from hfmodem.kahu.transmit import Burst, wave

    assert len(wave(Burst(9, 14, 0, ()))) == 13056
    assert len(wave(Burst(7, 14, 0, ()))) == 16416
    assert len(wave(Burst(5, 14, 0, ()))) == 52848
    frame = bytes(180)
    monkeypatch.setattr(transmit, '_ofdm_coded_bits', lambda burst: np.zeros(4320, np.uint8))
    assert len(wave(Burst(9, 0, None, (frame,)))) == 66048
    assert len(wave(Burst(7, 0, None, (frame,)))) == 71616
    assert len(wave(Burst(5, 0, None, (frame,)))) == 280944


def test_soft_gf_decoder():
    information = (7 * np.arange(52) + 3) % 32
    word = fec.gf_encode(information, '1/4')
    likelihood = np.zeros((len(word), 32))
    likelihood[np.arange(len(word)), word] = 5
    likelihood[np.arange(8), word[:8] ^ 1] = 6
    assert np.array_equal(fec.gf_decode_soft(likelihood, '1/4'), information)


def test_gf_sum_product_matches_xor_convolution():
    random = np.random.default_rng(0x32)
    left = random.random(32)
    right = random.random(32)
    expected = np.sum(left[:, None] * right[np.arange(32)[:, None]
                                           ^ np.arange(32)[None, :]], axis=0)
    expected /= expected.sum()
    assert fec._sum_product(left, right) == pytest.approx(expected, abs=1e-15)


def test_harq_spans():
    assert fec.harq_span(1728, '1/2') == (1728, 192)
    assert fec.harq_span(5760, '1/3') == (0, 4320)


def test_burst_spans_and_control():
    from hfmodem.kahu.transmit import Burst, _ofdm_coded_bits

    frame = bytes(180)
    whole = _ofdm_coded_bits(Burst(9, 6, None, (frame,)))
    partial = _ofdm_coded_bits(Burst(9, 6, None, (frame,), ((5750, 20),)))
    mother = fec.binary_code().encode_word(np.zeros(1440, np.uint8)).reshape(66, 90)[2:].ravel()
    assert len(whole) == draft.CODED_BITS[draft.LEVELS[9].rate]
    assert np.array_equal(partial, mother[np.arange(5750, 5770) % 5760])

    control = _ofdm_coded_bits(Burst(9, 15, None, (), control=bytes(32)))
    assert len(control) == 1024


@pytest.mark.parametrize('numerology', ['Normal', 'Long', 'Slice'])
def test_a_header_only_burst_keeps_the_user_word_where_a_data_burst_has_it(monkeypatch, numerology):
    extra, user = 0x64b7, 0x15ae
    for key in ((numerology, True), (numerology, False)):
        monkeypatch.setitem(ofdm._HEADER_XOR, key, 0)
    tiny = ofdm.header_bits(numerology, 0, 0, user, False, 0, extra=extra)
    data = ofdm.header_bits(numerology, extra >> 14, extra >> 4 & 0x3ff, user,
                            extra >> 3 & 1, extra >> 1 & 3, extra & 1)
    assert np.array_equal(tiny[:len(data)], data)
