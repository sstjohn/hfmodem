# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Synthetic overs with known tuning, sample times and channel gains."""
from __future__ import annotations

import numpy as np
from scipy.signal import freqz

from hfmodem.caracara.mondrian.waveform import BAND, CARRIERS, RATE, ROWS, SYMBOL, USEFUL, VOICE, cells, modulate

from .fading import channel

_HZ = CARRIERS * RATE / USEFUL
_RESPONSE = freqz(BAND, worN=_HZ, fs=RATE)[1] * np.exp(2j * np.pi * _HZ * 35 / RATE)


def over(seed, db, delay=0, spread=0, *, tune=0., drift=0., count=40, lead=725):
    draw = np.random.default_rng(seed)
    values = draw.normal(size=(4 * count, 44, 2)) @ np.array([1, 1j])
    signal = modulate(cells(values, 'W9SSJ', 'EN63'))
    samples, phase, a, b, echo, sigma = channel(draw, signal, db, delay, spread, tune, drift, lead)
    at = 35 + 32 + SYMBOL * np.arange(5 * count)[:, None] + np.arange(USEFUL)
    middle = at[:, USEFUL // 2]
    path = (a[middle, None] + b[middle, None] * np.exp(-2j * np.pi * _HZ * echo / RATE)) * _RESPONSE
    bins = np.fft.fft(samples[lead + at] * phase[at].conj())[:, CARRIERS] * (2 * np.sqrt(47) / USEFUL)
    ideal = bins * path.conj() / (abs(path) ** 2 + 4 * sigma ** 2 * 47 / USEFUL)
    return samples, ideal.reshape(count, 5, 47)[:, ROWS + 1, VOICE]
