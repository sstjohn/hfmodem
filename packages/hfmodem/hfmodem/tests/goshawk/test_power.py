# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy.signal import fftconvolve, hilbert, welch

from hfmodem.goshawk.modes import MODES
from hfmodem.goshawk.receive import receive
from hfmodem.goshawk.station_runtime import _passband, modulate
from .test_receive import matches, trial


@pytest.mark.parametrize('rec', sorted(MODES))
def test_transmitted_burst(rec):
    mode = MODES[rec]
    tx = trial(mode)
    wave = modulate(tx)
    assert len(wave) == tx.header.samples
    assert .85-1e-6 <= float(abs(wave).max()) <= .85
    hz, power = welch(wave, fs=8000, nperseg=400, nfft=16384)
    occupied = hz[power >= power.max()*10**(-26/10)]
    assert occupied[-1]-occupied[0] < 2800
    if not mode.frames:
        original = fftconvolve(tx.render(), _passband(mode.width), mode='same')
        np.testing.assert_allclose(wave, .85*original/abs(original).max(), atol=1e-7)
        return
    peak = abs(hilbert(wave.astype(float))).max()
    loss = 20*np.log10(peak/wave.std())
    assert loss < {2: 9.5, 4: 10.8, 6: 11.8, 8: 12.5}[mode.q]
    if rec in (48, 49, 9, 10, 30, 31, 50, 51, 40):
        assert loss < 7
    check_band(wave, tx.header.band)
    if mode.band == 200:
        data = wave[4064+12*192:-160]
        check_band(data*np.hanning(len(data)), 200)
    assert matches(tx, wave)


def check_band(wave, band):
    power = abs(np.fft.rfft(wave))**2
    hz = np.fft.rfftfreq(len(wave), 1/8000)
    outside = abs(hz-1525) > band/2+75
    assert power[outside].sum() < 1e-5*power.sum()


def test_four_carrier_pilot_noise():
    tx = trial(MODES[40])
    wave = modulate(tx)
    rng = np.random.default_rng(2026)
    noise = rng.normal(0, wave.std()*np.sqrt(4/3), len(wave))
    weak = receive(wave+noise)
    strong = receive(wave+noise/4)
    assert weak.header == strong.header == tx.header
    assert 1 < np.median(abs(weak.soft[0])) < 60
    assert np.median(abs(strong.soft[0])) > 2*np.median(abs(weak.soft[0]))


@pytest.mark.parametrize('rec', [51, 40])
def test_low_rate_200_level(rec):
    wave = modulate(trial(MODES[rec])).astype(float)
    peak = abs(hilbert(wave)).max()
    head = wave[4064:6368]
    data = wave[6368:-160]
    assert 20*np.log10(data.std()/peak) > -6.1
    assert abs(20*np.log10(data.std()/head.std())) < .5


@pytest.mark.parametrize('rec', sorted(r for r, m in MODES.items() if m.frames))
def test_opening_level(rec):
    mode = MODES[rec]
    wave = modulate(trial(mode)).astype(float)
    peak = abs(hilbert(wave)).max()
    assert 20*np.log10(peak/wave[:2560].std()) < 3.7
    preamble = wave[2720:4064].std()
    wide = mode.band >= 1200
    frames = wave[4064+192*(5 if wide else 12):-352].reshape(-1, 1152)
    if wide:
        frames = np.delete(frames, 2, axis=0)  # Exclude the second header.
    level = 20*np.log10(preamble/frames.std())
    if mode.q in (6, 8):
        assert abs(level) < .5
    else:
        assert 1 < level < 5.5
        assert 20*np.log10(peak/preamble) < 5
