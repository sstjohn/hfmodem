# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""OFDM symbols with a 4 ms prefix and four samples of overlap."""
from __future__ import annotations

import numpy as np
from scipy.fft import fft
from scipy.linalg import cho_factor, cho_solve
from scipy.signal import lfilter

from .waveform import PREFIX

_RAMP = .5 - .5 * np.cos(np.pi * np.arange(4) / 4)


def reduce_peaks(symbols, useful, carriers, *, pilots=None, peak_db=1.):
    """Alternate time limiting and projection onto the occupied bins and any fixed pilots."""
    def scale(x):
        level = np.sqrt((abs(x) ** 2).mean(1, keepdims=True))
        x = np.ascontiguousarray(x / np.maximum(level, 1e-15))
        if pilots is not None:
            cells, values = pilots
            x.reshape(len(values), -1)[:, cells] = values
        return x

    x = scale(symbols)
    bins = np.zeros((len(x), 4 * useful), complex)
    for _ in range(4):
        bins[:, carriers] = x
        wave = np.fft.ifft(bins)
        peak = 10 ** (peak_db / 20) * np.sqrt((abs(wave) ** 2).mean(1, keepdims=True))
        wave *= np.minimum(1, peak / np.maximum(abs(wave), 1e-15))
        x = scale(np.fft.fft(wave)[:, carriers])
    return x


def modulate(symbols, useful, carriers, band):
    """Real 8 kHz samples, including the last four samples and the filter tail."""
    return Modulator(useful, carriers, band).take(symbols, final=True)


class Modulator:
    def __init__(self, useful, carriers, band):
        self.useful, self.carriers, self.band = useful, carriers, band
        self.tail = np.zeros(4)
        self.state = np.zeros(len(band) - 1)

    def take(self, symbols, *, final=False):
        bins = np.zeros((len(symbols), self.useful), complex)
        bins[:, self.carriers] = symbols
        wave = np.fft.ifft(bins, norm='forward').real / np.sqrt(len(self.carriers))
        symbols = np.c_[wave[:, -PREFIX:], wave]
        symbols[:, :4] *= _RAMP
        tail = wave[:, :4] * (1 - _RAMP)
        symbols[1:, :4] += tail[:-1]
        symbols[0, :4] += self.tail
        self.tail = tail[-1]
        x = symbols.ravel()
        if final:
            x = np.r_[x, self.tail, np.zeros(len(self.state))]
        y, self.state = lfilter(self.band, [1.], x, zi=self.state)
        return y


def snr_db(level, count, rate, useful):
    """Convert signal/noise on the occupied carriers to dB in 3 kHz."""
    return float(10 * np.log10(np.clip(level * count * rate / useful / 3000, .01, 1000)))


def fraction(power, i):
    left, middle, right = power[i - 1], power[i], power[(i + 1) % len(power)]
    return float(np.clip(.5 * (right - left) / max(2 * middle - left - right, 1e-30), -.5, .5))


def subtract_lines(x):
    """Fit a sinusoid only if one narrow line holds much of the block's power."""
    n = len(x)
    for _ in range(3):
        size = 4 * n
        spectrum = abs(fft(x, size)) ** 2
        k = spectrum.argmax()
        if spectrum[k] <= .14 * n * np.vdot(x, x).real:
            break
        tone = np.exp(2j * np.pi * (k + fraction(spectrum, k)) * np.arange(n) / size)
        x = x - tone * (np.vdot(tone, x) / n)
    return x


def doppler_width(gains, power, noise):
    """Likelihood of the measured gains under Gaussian Doppler spectra."""
    time = np.arange(len(gains)) * .12
    best, width = np.inf, 1.
    for sigma in (.06, .3, .6, 1.1, 2.):
        cov = power * np.exp(-.5 * (2 * np.pi * sigma * np.subtract.outer(time, time)) ** 2)
        factor = cho_factor(cov + noise * np.eye(len(time)))
        cost = 2 * gains.shape[1] * np.log(factor[0].diagonal()).sum()
        cost += np.vdot(gains, cho_solve(factor, gains)).real
        if cost < best:
            best, width = cost, sigma
    return width
