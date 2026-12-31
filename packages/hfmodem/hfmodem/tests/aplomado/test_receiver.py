# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import hilbert, resample, resample_poly

from hfmodem.brubru.waveform import audio, composite
from hfmodem.aplomado import fec, wave
from hfmodem.aplomado.air import Header, Beacon
from hfmodem.aplomado.format import GEARS, crc24, pack, unpack
from hfmodem.aplomado.receiver import Receiver

V = json.loads(Path(__file__).with_name('vectors.json').read_bytes())


def chunks(rx, x, size=1979):
    return [h for i in range(0, len(x), size) for h in rx.feed(x[i:i+size])]


@pytest.mark.parametrize('gear', GEARS)
def test_all_gears(gear):
    g = GEARS[gear]
    payload = np.random.default_rng(77).bytes(39)
    rv = 3 if g.bits % 2 else 0
    hz = 1250 if g.bits <= 3 else 1750
    x = wave.burst('W9SSJ-7', gear, rv, 65535, payload, hz=hz)
    rx = Receiver()
    first = 18917
    result, = chunks(rx, np.pad(x, (first, 0)))
    assert result.header == Header('W9SSJ-7', gear, rv, 65535, len(payload), g.blocks(len(payload), rv))
    assert result.payload == payload and result.damaged is None
    assert result.narrow == g.narrow
    assert result.hz == pytest.approx(hz, abs=.2)
    skirt = 12*(120 if g.narrow else 20)
    assert abs(result.start - first - skirt) <= 2
    assert abs(result.end - first - len(x) + skirt) <= 32
    assert not rx.carrier


def test_link_vectors_back_to_back():
    frames = [bytes.fromhex(v) for v in V['frames'].values()]
    samples = []
    for frame in frames:
        source = 6 if frame[1] == 6 else 8
        call = 'N0CALL-7' if frame[source+7] == 28 else 'N0CALL-1'
        samples.append(wave.burst(call, 'G2', 0, int.from_bytes(frame[4:6], 'big'), frame))
    assert [h.payload for h in Receiver().feed(np.concatenate(samples))] == frames


@pytest.mark.parametrize('rate', [8000, 12000, 44100])
def test_input_rate(rate):
    x = wave.burst('A', 'G7', 0, 22, b'hello', hz=1320)
    h, = chunks(Receiver(rate), resample_poly(np.pad(x, (7632, 0)), rate, 48000), 673)
    assert h.payload == b'hello'
    assert abs(h.start - 7872) <= 2


@pytest.mark.parametrize('gear,ppm', [('N5', -100), ('G7', 100)])
def test_clock_and_drift(gear, ppm):
    data = np.random.default_rng(532).bytes(1700)
    x = resample_poly(wave.burst('A', gear, 0, 5, data), 1, 5)
    t = np.arange(len(x))/9600
    y = (hilbert(x)*np.exp(1j*np.pi*t*t*.5)).real
    y = resample(y, round(len(y)*(1 + ppm/1e6)))
    h, = chunks(Receiver(9600), y)
    assert h.payload == data


def test_echo():
    data = np.random.default_rng(17).bytes(800)
    x = resample_poly(wave.burst('A', 'G4', 0, 5, data), 1, 5)
    echo = np.pad(hilbert(x)[:-19], (19, 0))*np.exp(2j*np.pi*.6*np.arange(len(x))/9600)
    h, = Receiver(9600).feed(x + .6*echo.real)
    assert h.payload == data


def test_carrier_and_beacons():
    rx = Receiver(narrow=(600., 1150., 1700., 2250.))
    def beacon(narrow, hz, grid):
        return wave.beacon('VP9/N0CALL', 253, 9, 42, grid, narrow=narrow, hz=hz)
    x = beacon(False, 1500., 'FN31')
    assert rx.feed(x[:12000]) == []
    assert rx.carrier
    wide, = rx.feed(x[12000:])
    assert wide.header == Beacon('VP9/N0CALL', 253, 9, 42, 'FN31')
    assert not rx.carrier
    a, b = sorted(rx.feed(beacon(True, 600., '') + beacon(True, 2250., 'FN31pr')), key=lambda h: h.hz)
    assert a.header.grid == '' and b.header.grid == 'FN31pr'
    assert a.narrow and b.narrow
    assert not rx.carrier


@pytest.mark.parametrize('robust', [False, True])
def test_short_acks(robust):
    raw = bytes.fromhex(V['short_sack'][robust]['frame'])
    x = wave.short_ack(raw[:9], robust=robust, hz=1610.)
    rx = Receiver()
    assert not rx.feed(x)
    rx.session(0x1235, 1500.)
    assert not rx.feed(x)
    rx.session(0x1234, 1400.)
    assert not rx.feed(x)
    rx.session(0x1234, 1500.)
    ack, = chunks(rx, x)
    assert ack.header is None and ack.payload == raw and ack.narrow
    rx.session(None)
    assert not rx.feed(x)


@pytest.mark.parametrize('rv', [1, 2, 3])
def test_join(rv):
    rx = Receiver()
    data = bytes(range(30))
    def send(seq, rv):
        return wave.burst('W9SSJ', 'G6', rv, seq, data)
    first = send(10, 0)
    first[22000:] += np.random.default_rng(0).normal(0, .5, len(first)-22000)
    damaged, = rx.feed(first)
    assert damaged.payload is None and len(damaged.damaged) == len(data)
    if rv != 3:
        other, = rx.feed(send(11, rv))
        assert other.payload is None and other.damaged is None
    repeat, = rx.feed(send(10, rv))
    assert repeat.payload == data and repeat.damaged is None


def test_check_matrix_and_soft_correction():
    for code in V['ldpc'].values():
        expected = bytes.fromhex(code['info'])
        k = 8*len(expected)
        for versions in ([(), (1,), (2,), (1, 2)] if k != 144 else [()]):
            sent = code['codeword'] + ''.join(code[f'rv{i}'] for i in versions)
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(sent), np.uint8))
            var, _, start = fec._graph(k, versions)
            assert not np.bitwise_xor.reduceat(bits[var], start).any()
            soft = 8. - 16.*bits
            soft[::53] *= -.2
            assert fec.decode(k, soft, versions) == expected


def test_bad_fields_and_crc():
    base = pack(Header('A', 'G1', 0, 1, 30, 12), False)
    assert unpack(base, True) is None
    assert unpack(base[:-1] + bytes([base[-1] ^ 1]), False) is None
    for at, value in ((0, 0), (1, 15), (9, 1), (10, 0), (10, 6)):
        bad = bytearray(base[:15])
        bad[at] = value
        assert unpack(bad + crc24(bad), False) is None


def test_silence_noise_and_unrelated_signal():
    rng = np.random.default_rng(84)
    rx = Receiver(9600)
    x = audio(composite(rng.integers(0, 8, (100, 8)), 1))
    assert rx.feed([]) == []
    assert not chunks(rx, np.r_[np.zeros(20000), rng.normal(size=30000), x, np.zeros(40000)])
    assert not rx.carrier


def test_two_modes_in_the_same_samples():
    wide = wave.burst('A', 'G1', 0, 12, b'wide')
    both = wave.burst('B', 'N1', 0, 56, b'narrow', hz=600.)
    both[:len(wide)] += wide
    assert [h.payload for h in chunks(Receiver(narrow=(600.,)), both)] == [b'wide', b'narrow']


def test_two_unread_headers_on_one_carrier():
    head = Header('W9SSJ', 'G2', 0, 5, 4, 3)
    order = np.random.default_rng(9).permutation(576)
    rx = Receiver()
    for turn in range(2):
        z = wave.train(head, False, b'abcd')
        blocks = z[288:1056].reshape(6, 128)
        damaged = order[turn*225:(turn+1)*225]
        blocks[damaged//96, damaged%96] *= -.4
        x = wave.modulate(z, False, 1500.)
        assert Receiver().feed(x) == []
        result = rx.feed(x)
        assert [h.payload for h in result] == ([b'abcd'] if turn else [])


def test_extensions_before_the_codeword():
    data = bytes(range(30))
    rx = Receiver()
    for rv in (2, 1):
        h, = rx.feed(wave.burst('A', 'G6', rv, 8, data))
        assert h.payload is h.damaged is None
    x = wave.burst('A', 'G6', 3, 8, data)
    x[22000:] += np.random.default_rng(999).normal(0, .5, len(x)-22000)
    assert Receiver().feed(x)[0].payload is None
    assert rx.feed(x)[0].payload == data


def test_overlapping_tuning_windows_match_independent_searches():
    from hfmodem.aplomado import demod
    centres = (1150., 1500., 1700., 1700., 600.)
    rng = np.random.default_rng(12)
    for hz in (1310., 1570., 1860.):
        x = resample_poly(wave.beacon('A', 1, 0, 20, '', narrow=True, hz=hz), 1, 5)
        window = x[:demod.WINDOW * 24] + rng.normal(0., .3, demod.WINDOW * 24)
        separate = [v for c in centres for v in demod.search(window, True, (c,))]
        assert len(separate) >= 2
        np.testing.assert_allclose(list(demod.search(window, True, centres)), separate, atol=1e-5)


@pytest.mark.parametrize('gear,seed', [('N2', 0), ('N4', 5), ('N5', 2), ('G6', 0), ('G7', 5)])
def test_poor_channel(gear, seed):
    from .sweep import LEVEL, RATE, samples
    for profile, _, x, payload in samples(gear, [LEVEL[gear]+6], seed):
        if profile == 3:
            result, = Receiver(RATE).feed(x)
            assert result.payload == payload and result.damaged is None


def test_preamble_crosses_last_delay_bin():
    from .sweep import RATE, samples
    for profile, _, x, payload in samples('G2', [10], 36):
        if profile == 1:
            result, = Receiver(RATE).feed(x)
            assert result.payload == payload


def test_narrow_prefix_defers_only_until_full_search():
    rx = Receiver(narrow=(600.,))
    rx.session(10, 510.)
    rng = np.random.default_rng(85)
    for _ in range(120):
        assert not rx.feed(rng.normal(size=2400))
        assert not rx.carrier
    x = wave.burst('A', 'N1', 0, 1, b'hello', hz=510.)
    assert not rx.feed(x[:16800])
    assert rx.carrier
    assert not rx.feed(np.zeros(4 * 48000))
    assert not rx.carrier
