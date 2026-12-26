# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Data2G tuning tolerance on generated, fixed-seed signals."""
from argparse import ArgumentParser

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.goshawk.modes import MODES
from hfmodem.goshawk.receive import receive
from hfmodem.goshawk.station_runtime import modulate
from hfmodem.goshawk.wave import Burst
from .test_receive import channel, matches, trial


OFFSETS = np.arange(-28, 29)/4
WIDTH_TRIALS = (40, 31, 9, 11)


@pytest.mark.parametrize('rec', sorted(MODES))
def test_offset_sweep(rec):
    # Sweep each OFDM width, and probe both sides of the gap at every speed.
    sweep(rec, OFFSETS if rec in (40, 50, 9, 11) else (-3, 3))


def sweep(rec, offsets):
    tx = trial(MODES[rec])
    if tx.mode.frames:
        tx = Burst(tx.mode, tx.blocks[:1])
    wave = hilbert(modulate(tx).astype(float))
    t = 2j*np.pi*np.arange(len(wave))/8000
    noise = np.random.default_rng(rec).normal(0, wave.real.std()*np.sqrt(4/3000), len(wave)+800)
    for hz in offsets:
        samples = noise.copy()
        samples[317:317+len(wave)] += (wave*np.exp(hz*t)).real
        assert matches(tx, samples), hz


@pytest.mark.parametrize('rec', [40, 50, 9, 11])
@pytest.mark.parametrize('hz', [-7, -3, 3, 7])
def test_off_tune_level(rec, hz):
    tx = trial(MODES[rec])
    rx = receive(channel(modulate(tx), 30, rec, hz=hz, ppm=0, fade=False))
    assert rx and rx.header == tx.header
    assert rx.offset == pytest.approx(hz, abs=.1)
    assert rx.snr == pytest.approx(30, abs=1.5)


def thresholds(rec, seed, offsets):
    """Quarter-dB decoding thresholds with paired noise in the signal band."""
    tx = trial(MODES[rec])
    wave = modulate(tx).astype(float)
    rng = np.random.default_rng(seed)
    signal = hilbert(np.pad(wave, (int(rng.integers(200, 1400)), 320)))
    noise = hilbert(rng.normal(0, wave.std()*np.sqrt(4/3), len(signal)))
    t = 2j*np.pi*np.arange(len(signal))/8000

    def reads(db):
        return matches(tx, x+y*10**(-db/20))

    x, y = signal.real, noise.real
    lo, hi = -24, 24
    while hi-lo > .25:
        mid = np.floor(2*(lo+hi))/4
        if reads(mid):
            hi = mid
        else:
            lo = mid
    # Shift noise with the signal so that a different noise realization
    # in the FFT bins doesn't mask changes in sensitivity.
    for hz in offsets:
        phase = np.exp(hz*t)
        x, y = (signal*phase).real, (noise*phase).real
        db = hi
        if reads(db):
            while db > -24 and reads(db-.25):
                db -= .25
        else:
            while db < 24 and not reads(db):
                db += .25
        assert -24 < db < 24
        yield db


@pytest.mark.parametrize('rec', WIDTH_TRIALS)
def test_offset_sensitivity(rec):
    levels = np.array(list(thresholds(rec, 1, [0, -7, -3, 3, 7])))
    assert max(abs(levels-levels[0])) <= .5


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sensitivity', action='store_true')
    if parser.parse_args().sensitivity:
        for rec in WIDTH_TRIALS:
            trials = [list(thresholds(rec, seed, OFFSETS)) for seed in range(1, 6)]
            levels = np.median(trials, axis=0)
            print(rec, levels, flush=True)
            assert max(abs(levels-levels[OFFSETS == 0])) <= .5
    else:
        for rec in sorted(MODES):
            sweep(rec, OFFSETS)
            print(rec, 'passed', len(OFFSETS), flush=True)
