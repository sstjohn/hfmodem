# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.bateleur import fsk
from hfmodem.brubru import rx, tx, waveform
from hfmodem.tests.brubru.vectors import frames_for


@pytest.mark.parametrize('length', [12 * waveform.SPS, 28 * waveform.SPS + 7, rx.Receiver.WINDOW])
def test_one_transform_gives_every_centre_and_sideband(length):
    audio = np.random.default_rng(length).normal(0, 1, length)
    centres = (1487.5, 1500., 1512.5)
    for centre, d in zip(centres, waveform.differentials_at(audio, centres), strict=True):
        for inverted, got in ((False, d), (True, waveform.mirrored(d))):
            want = waveform.differentials(waveform.matched(audio, centre, inverted))
            np.testing.assert_allclose(got, want, atol=1e-6)


def test_offline_reception_beside_louder_fsk():
    frames = frames_for(75)
    burst, = tx.transmit(frames)
    assert waveform.RATE == fsk.FS
    neighbour = fsk.transmit(bytes(range(256)), fsk.FskMode(300, 200, 2300))
    mixed = 0.2 * burst.audio + neighbour[fsk.FS:fsk.FS + len(burst.audio)]
    assert [list(d.frames) for d in rx.receive(mixed)] == [frames]


def test_offline_reception_on_simultaneous_and_repeated_channels():
    frames = frames_for(45)
    burst, = tx.transmit(frames, level=1)
    analytic = hilbert(burst.audio)
    t = np.arange(len(analytic)) / waveform.RATE
    low = (analytic * np.exp(-2j * np.pi * 983 * t)).real
    high = (analytic.conj() * np.exp(2j * np.pi * 5511 * t)).real
    lead = np.zeros(4 * waveform.RATE - 7 * waveform.SPS)
    heard = rx.receive(np.concatenate([lead, low + high, low]))
    assert [list(d.frames) for d in heard] == [frames] * 3
    channels = sorted(heard, key=lambda d: d.centre)
    assert [d.centre for d in channels] == pytest.approx([517, 517, 4011], abs=1)
    assert [d.inverted for d in channels] == [False, False, True]
    assert heard[-1].ref - heard[0].ref == pytest.approx(len(low), abs=5)


def test_offline_ten_minutes_of_noise_between_calls_on_different_channels():
    frames = frames_for(21)
    burst, = tx.transmit(frames)
    t = np.arange(len(burst.audio)) / waveform.RATE
    shifted = (hilbert(burst.audio) * np.exp(2j * np.pi * 950 * t)).real
    noise = np.random.default_rng(9).normal(size=600 * waveform.RATE)
    heard = rx.receive(np.concatenate([burst.audio, noise, shifted]))
    assert [list(d.frames) for d in heard] == [frames, frames]
    assert [d.centre for d in heard] == pytest.approx([1500, 2450], abs=1)
    assert heard[1].ref - heard[0].ref == pytest.approx(len(burst.audio) + len(noise), abs=5)
