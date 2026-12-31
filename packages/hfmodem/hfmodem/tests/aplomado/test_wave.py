# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path
from zlib import crc32

import numpy as np
import pytest
from scipy.signal import welch

from hfmodem.core.crc import crc16
from hfmodem.aplomado import fec, wave
from hfmodem.aplomado.air import Beacon, Header
from hfmodem.aplomado.format import GEARS, address, crc24, grid_code, pack, unpack

V = json.loads(Path(__file__).with_name('vectors.json').read_bytes())


def packed(bits):
    return np.packbits(bits).tobytes().hex()


def test_fields():
    v = V['crc']
    b = v['input'].encode()
    assert crc16(b, 'ccitt-false') == int(v['crc16'], 16)
    assert crc24(b).hex() == v['crc24']
    assert crc32(b) == int(v['crc32'], 16)
    for group, key in enumerate(('address', 'group_address')):
        for name, value in V[key].items():
            assert address(name.lstrip('#'), group) == int(value, 16)
    for grid, value in V['grid'].items():
        assert grid_code('' if grid == 'none' else grid) == int(value, 16)


def test_sequences():
    for rv in range(4):
        assert packed(fec.filler(rv)[:64]) == V['filler'][f'rv{rv}']
    for key, values in V['order_first_8'].items():
        size, tag = map(int, key[1:].split('_tag'))
        assert fec.order(size, tag)[:8].tolist() == values
    for narrow, name in enumerate(('wide', 'narrow')):
        bits = (wave.preamble(narrow) * (-1j)**(np.arange(256) % 4)).real < 0
        assert packed(bits) == V['preamble_bits'][name]


def test_codes():
    for code in V['ldpc'].values():
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(code['info']), np.uint8))
        for rv, key in enumerate(('codeword', 'rv1', 'rv2')):
            if key in code:
                assert packed(fec.encode(bits[None], rv)) == code[key]


def check_symbols(z, expected):
    np.testing.assert_allclose(np.stack((z.real, z.imag), axis=1), expected, atol=1e-6)


@pytest.mark.parametrize('v', V['bursts'])
def test_gears(v):
    gear, rv, data = v['gear'], v['rv'], bytes.fromhex(v['payload'])
    g = GEARS[gear]
    head = Header(v['call'], gear, rv, v['seq'], len(data), g.blocks(len(data), rv))
    assert head.blocks == v['payload_blocks']
    assert pack(head, g.narrow).hex() == v['header']
    assert unpack(bytes.fromhex(v['header']), g.narrow) == head
    assert packed(wave.header_bits(head, g.narrow)) == v['header_coded_sent']
    bits = wave.payload_bits(g, rv, data)
    assert len(bits) == v['payload_bit_count']
    assert packed(bits) == v['payload_bits_sent_padded']
    z = wave.train(head, g.narrow, data)
    assert len(z) == v['symbols']
    first = v['payload_starts_at_symbol']
    assert first == wave.FRONT[g.narrow]
    check_symbols(z[first:first+6], v['first_payload_symbols'])
    assert wave.seconds(gear, rv, len(data)) == pytest.approx(v['audio_seconds'], abs=5e-7)


def test_beacon_and_acknowledgements():
    b = V['beacon_burst']
    head = Beacon(b['call'], b['seq'], b['caps'], b['dbm'], b['grid'])
    assert pack(head, b['narrow']).hex() == b['header']
    assert unpack(bytes.fromhex(b['header']), b['narrow']) == head
    assert len(wave.train(head, b['narrow'])) == b['symbols']
    for robust, v in enumerate(V['short_sack']):
        raw = bytes.fromhex(v['frame'])
        assert crc24(raw[:9]) == raw[9:]
        z = wave.acknowledgement(raw[:9], robust)
        assert len(z) == v['symbols']
        check_symbols(z[272:278], v['first_data_symbols'])


def test_samples():
    for v in V['audio']:
        x = wave.burst('N0CALL-7', v['gear'], 0, 42, b'THE QUICK BROWN FOX 0123456789', hz=v['carrier_hz'])
        assert x.dtype == np.float32
        assert len(x) == v['samples']
        assert v['rate_hz'] == 48000
        assert abs(x).max() == pytest.approx(10**(-1.5/20))
        y = x[v['from']:v['from']+32] * 10**((v['peak_dbfs'] + 1.5)/20)
        np.testing.assert_allclose(y, v['excerpt'], atol=1e-6)


@pytest.mark.parametrize('gear', GEARS)
def test_capacity(gear):
    length = wave.capacity(gear, 255)
    assert GEARS[gear].blocks(length, 0) <= 255
    with pytest.raises(ValueError):
        wave.seconds(gear, 0, length + 1)


@pytest.mark.parametrize('gear,limit', [('G7', 2800), ('N5', 500)])
def test_width(gear, limit):
    x = wave.burst('A', gear, 0, 1, np.random.default_rng(2).bytes(1800))
    f, power = welch(x, fs=48000, nperseg=8192, detrend=False)
    band = f[power > power[abs(f-1500) < limit*.4].mean() * 10**(-2.6)]
    assert np.ptp(band) < limit
