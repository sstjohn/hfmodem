# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Synthetic overs with known tuning, sample times and channel gains."""
from __future__ import annotations

import numpy as np
from scipy.signal import freqz

from hfmodem.caracara.nora.tables import VOICE
from hfmodem.caracara.nora.waveform import BAND, CARRIERS, RATE, SYMBOL, USEFUL, cells, modulate

from .fading import channel

_HZ = CARRIERS * RATE / USEFUL
_RESPONSE = freqz(BAND, worN=_HZ, fs=RATE)[1] * np.exp(2j * np.pi * _HZ * 50 / RATE)


def over(tables, seed, db, delay=0, spread=0, *, tune=0., drift=0., count=40, lead=725):
    draw = np.random.default_rng(seed)
    values = draw.normal(size=(4 * count, 19, 2)) @ np.array([1, 1j])
    pauses = np.zeros(count, bool)
    pauses[12:15] = True
    signal = modulate(cells(tables, values, 'W9SSJ', 'EN63', pauses=pauses))
    samples, phase, a, b, echo, sigma = channel(draw, signal, db, delay, spread, tune, drift, lead)
    at = 50 + 32 + SYMBOL * np.arange(3 * (count + 5))[:, None] + np.arange(USEFUL)
    middle = at[:, USEFUL // 2]
    path = (a[middle, None] + b[middle, None] * np.exp(-2j * np.pi * _HZ * echo / RATE)) * _RESPONSE
    bins = np.fft.fft(samples[lead + at] * phase[at].conj())[:, CARRIERS] * (2 * np.sqrt(29) / USEFUL)
    ideal = bins * path.conj() / (abs(path) ** 2 + 4 * sigma ** 2 * 29 / USEFUL)
    return samples, ideal.reshape(-1, 87)[:, VOICE]
