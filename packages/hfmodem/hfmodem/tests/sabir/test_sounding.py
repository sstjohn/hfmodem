# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.bateleur import sim
from hfmodem.sabir import sounding
from hfmodem.sabir.arq import wire
from hfmodem.sabir.floor.mfsk import FloorModem

ASK = wire.Probe(wire.CALL, 'W1AW', 'K6XYZ', 0b111)


def over(snr_db, preset, seed, probe=ASK, freq_hz=7.):
    audio = np.concatenate([np.zeros(24000), sounding.render(probe), np.zeros(24000)])
    heard = sim.channel(resample_poly(audio, 1, 5), snr_db=snr_db, preset=preset, freq_hz=freq_hz, seed=seed)
    return sounding.hear(resample_poly(heard, 5, 1))


@pytest.mark.parametrize('probe', [
    ASK, wire.Probe(wire.ANSWER, 'K6XYZ/P', 'VE3ABC-15', 0xFFFF, -12, 3),
    wire.Probe(wire.ANSWER, 'A', 'B', 0, 40, 1, width_hz=2300), wire.Probe(wire.MOVE, 'W1AW', 'K6XYZ', 2, dial_hz=29_600_000)])
def test_a_probe_reads_back(probe):
    assert wire.Probe.unpack(probe.pack()) == probe
    assert wire.Control.unpack(probe.pack()) == probe


@pytest.mark.parametrize('byte, value', [(1, 0x21), (1, 0x10), (1, 0x14), (17, 4), (19, 1), (2, 0xFF)])
def test_another_version_or_a_field_out_of_range_is_not_a_probe(byte, value):
    from hfmodem.sabir.frame.codec import crc16
    body = bytearray(ASK.pack()[:-2])
    body[byte] = value
    assert wire.Probe.unpack(bytes(body) + crc16(bytes(body)).to_bytes(2, 'big')) is None


@pytest.mark.parametrize('call', ['', 'W1ABC/MOBILE', 'W1 AW', 'w1aw', ' W1AW', 'W1_W'])
def test_what_is_no_callsign_is_not_packed(call):
    with pytest.raises(ValueError):
        wire.pack_call(call)


@pytest.mark.parametrize('snr_db', [-8, 0, 10])
def test_the_measured_signal_is_the_channels(snr_db):
    for seed in range(3):
        probe, path, _ = over(snr_db, 'awgn', seed)
        assert probe == ASK
        assert path.snr_db == pytest.approx(snr_db, abs=1.5) and path.fading == sounding.STEADY


def test_slow_and_fast_fading_are_told_apart():
    kinds = {preset: [over(10, preset, seed)[1].fading for seed in range(8)] for preset in ('moderate', '2ms-5hz')}
    assert kinds['moderate'].count(sounding.SLOW) >= 6
    assert kinds['2ms-5hz'].count(sounding.FAST) >= 7


def test_a_weak_probe_reads_and_noise_does_not():
    assert sum(over(-11, 'awgn', seed) is not None for seed in range(8)) >= 7
    rng = np.random.default_rng(1)
    assert all(sounding.hear(rng.normal(size=6 * 48000)) is None for _ in range(8))


def test_a_presence_beacon_is_not_a_probe():
    beacon = wire.Beacon.build(0, 'W1AW')
    assert sounding.hear(sounding.Phy.to_audio(FloorModem().transmit(beacon.pack()))) is None
