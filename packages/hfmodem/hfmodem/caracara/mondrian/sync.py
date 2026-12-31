# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Correlate both chirps on a 4 kHz clock centred on the middle carrier."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import firwin, lfilter

from ..ofdm import subtract_lines
from .waveform import FRAME, PILOTS, RATE, SYMBOL, USEFUL

STEP = 2
BASE = RATE // STEP
BLOCK = FRAME // STEP
WIDTH = SYMBOL // STEP
FFT = USEFUL // STEP
K = np.arange(-23, 24)
HOP = BLOCK // 2
_FILTER = firwin(81, 1490, fs=RATE)
DELAY = (len(_FILTER) - 1) // 2
_MIX = np.exp(-2j * np.pi * 1500 * np.arange(HOP * STEP) / RATE)
_TUNES = np.arange(-225, 226, 25)


def _references():
    bins = np.zeros((2, FFT), complex)
    bins[:, K] = PILOTS
    wave = ifft(bins)[:, np.arange(-16, FFT)]
    wave /= np.linalg.norm(wave, axis=1, keepdims=True)
    turns = np.exp(2j * np.pi * np.outer(_TUNES, np.arange(WIDTH)) / BASE)
    return fft(wave[:, None] * turns, HOP + WIDTH).conj().astype(np.complex64)


_REFS = _references()


class FrontEnd:
    def __init__(self):
        self.tail = np.zeros(len(_FILTER) - 1, complex)

    def block(self, samples):
        mixed, self.tail = lfilter(_FILTER, [1.], samples * _MIX, zi=self.tail)
        return subtract_lines(mixed[::STEP])


@dataclass(frozen=True)
class Lock:
    first: int
    offset: float
    parity: int


class Search:
    """Opposite chirps shift in opposite directions off tune. Require a common peak."""
    def __init__(self):
        self.history = [deque(maxlen=12), deque(maxlen=12)]

    def look(self, samples, first):
        power = np.r_[0., np.cumsum(abs(samples) ** 2)]
        energy = power[WIDTH:-1] - power[:HOP]
        match = ifft(fft(samples.astype(np.complex64)) * _REFS)[..., :HOP]
        score = abs(match) ** 2 / (energy + 1e-8 * power[-1] + 1e-30)
        queue = self.history[(first // HOP) % 2]
        queue.append(score)
        total = score.copy()
        recent = list(reversed(queue))
        for n, past in enumerate(recent[1:], 2):
            total += past[::-1] if n % 2 == 0 else past
            if n not in (2, 4, 8, 12):
                continue
            if total.max() < .29 + .037 * n:
                continue
            p, k, i = np.unravel_index(total.argmax(), total.shape)
            # Neither a lone chirp nor a narrow line establishes the pilot order.
            peaks = np.array([row[(p + j) % 2, k, i] for j, row in enumerate(recent[:n])])
            if max(peaks[1::2]) < .083 or max(peaks[::2]) < .083:
                continue
            even = peaks[::2].sum()
            if min(even, total[p, k, i] - even) > .07 + .009 * n:
                back = int(np.flatnonzero(peaks > .057)[-1])
                return Lock(first + int(i) - back * BLOCK, float(_TUNES[k]), int((p + back) % 2))
        return None
