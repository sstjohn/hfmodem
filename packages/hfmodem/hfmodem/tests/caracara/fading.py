# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Synthetic overs with known tuning, sample times and channel gains."""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from hfmodem.caracara.waveform import RATE


def channel(draw, signal, db, delay, spread, tune, drift, lead):
    """Two equal-power paths with Gaussian Doppler spectra, spread in twice sigma."""
    time = np.arange(len(signal)) / RATE
    phase = np.exp(2j * np.pi * (tune * time + .5 * drift * time ** 2))
    echo = round(delay * 8)

    def fade():
        knots = np.arange(0, time[-1] + .02, .01)
        hz = draw.normal(0, spread / 2, 64)
        wave = np.exp(2j * np.pi * (np.outer(knots, hz) + draw.random(64)))
        return np.interp(time, knots, wave.sum(1) / np.sqrt(128))

    if delay:
        a, b = fade(), fade()
    else:
        a, b = np.ones_like(time), np.zeros_like(time)
    clean = hilbert(signal)
    delayed = np.pad(clean, (echo, 0))[:len(clean)]
    wave = ((a * clean + b * delayed) * phase).real
    sigma = np.sqrt(signal.var() * RATE / 6000 * 10 ** (-db / 10))
    samples = np.pad(wave, (lead, 3 * RATE)) + draw.normal(0, sigma, lead + len(wave) + 3 * RATE)
    return samples, phase, a, b, echo, sigma
