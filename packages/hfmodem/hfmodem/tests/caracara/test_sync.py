# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Overs found in a recording, with no help on time or tuning."""
import numpy as np
import pytest

from hfmodem.caracara.sync import SPARE, overs
from hfmodem.caracara.waveform import END_SYMBOLS, RATE, SYMBOL, modulate

FRAMES = 150


def over(seed=0, lead=5000, tune=0., snr=None, drift=0.):
    """A made-up over, its carrier values, and the recording it is in; SNR is in 3 kHz."""
    draw = np.random.default_rng(seed)
    values = draw.normal(size=(2 * FRAMES, 14, 2)) @ np.array([1, 1j]) * .13
    signal = modulate(values)
    if drift:
        at = np.arange(int(len(signal) * (1 + drift))) / (1 + drift)
        signal = np.interp(at, np.arange(len(signal)), signal)
    x = np.concatenate([np.zeros(lead), signal, np.zeros(12000)])
    x = x * np.exp(2j * np.pi * tune * np.arange(len(x)) / RATE)
    if snr is not None:
        noise = np.sqrt(np.mean(np.abs(signal) ** 2) * RATE / 3000 * 10 ** (-snr / 10) / 2)
        x = x + noise * (draw.normal(size=(len(x), 2)) @ np.array([1, 1j]))
    return values, x


def test_a_clean_over_is_read_exactly_where_it_is():
    values, x = over()
    [found] = overs(x)
    assert found.ended
    first = int(np.argmin(np.abs(found.starts - 5000)))
    assert np.all(np.abs(found.starts[first:] - 5000 - SYMBOL * np.arange(2 * FRAMES)) <= 3)
    turned = found.symbols[first:, SPARE:-SPARE]
    match = np.abs(np.sum(turned * values.conj(), 1)) / np.linalg.norm(turned, axis=1) / np.linalg.norm(values, axis=1)
    assert np.median(match) > .97


@pytest.mark.parametrize('tune', [-80., -31., 12., 75.])
def test_an_over_in_noise_is_timed_and_tuned(tune):
    _, x = over(seed=3, lead=7777, tune=tune, snr=0, drift=8e-5)
    [found] = overs(x)
    assert np.all(np.abs(found.offset - tune) < 6)
    late = (found.starts - 7777 + SYMBOL / 2) % (SYMBOL * (1 + 8e-5)) - SYMBOL / 2
    assert np.percentile(np.abs(late), 90) < 8
    assert abs(found.starts[-1] - 7777 - (2 * FRAMES - 1) * SYMBOL) < 8 * SYMBOL


def test_noise_louder_beside_an_over_leaves_it_within_reach():
    _, x = over(seed=5, lead=16000)
    noise = np.fft.fft(np.random.default_rng(6).normal(size=(len(x), 2)) @ np.array([1, 1j]))
    hz = np.fft.fftfreq(len(x), 1 / RATE)
    noise = np.fft.ifft(np.where((hz > 1900) & (hz < 2300), noise, 0))
    [found] = overs(x + noise * np.std(x[16000:40000]) / np.std(noise))
    assert found.ended
    assert abs(np.median(found.offset)) < 2.1 * RATE / 128


def test_two_overs_are_told_apart():
    a, b = over(seed=1, tune=20.)[1], over(seed=2, tune=-15.)[1]
    first, second = overs(np.concatenate([a, b]))
    assert first.ended and second.ended
    assert abs(np.median(first.offset) - 20) < 2 and abs(np.median(second.offset) + 15) < 2


def test_noise_and_a_steady_carrier_are_not_overs():
    draw = np.random.default_rng(4)
    noise = draw.normal(size=(RATE * 120, 2)) @ np.array([1, 1j])
    assert overs(noise) == []
    assert overs(noise[:RATE * 30] * .1 + np.exp(2j * np.pi * 1500 * np.arange(RATE * 30) / RATE)) == []
    assert overs(np.zeros(100)) == []


def test_the_end_symbols_follow_the_last_frame():
    signal = modulate(np.zeros((2, 28)))
    assert len(signal) == (4 + END_SYMBOLS) * SYMBOL
    assert not signal[:4 * SYMBOL].any()
    assert np.allclose(signal[-SYMBOL:-SYMBOL + 32], signal[-32:])
