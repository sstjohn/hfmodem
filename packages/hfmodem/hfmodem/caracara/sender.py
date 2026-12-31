# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Send RADE V2: speech and a line of text to samples."""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, firwin

from hfmodem.core.ldpc import AccumulatorCode

from . import speech, text
from .net import dense, recur
from .waveform import CARRIERS, FRAME_VALUES, RATE, SPACING, modulate
from .weights import load

_PEAK = 1.34            # over the average; filtering brings it back to 3 dB
_PASS = 600             # Hz each side of the middle carrier frequency, to the half-voltage points
_TAPS = 65
_BAND = firwin(_TAPS, _PASS, fs=RATE, window=('kaiser', 5)) * np.exp(
    2j * np.pi * CARRIERS.mean() * SPACING / RATE * (np.arange(_TAPS) - _TAPS // 2))


def confine(signal) -> np.ndarray:
    """Hold the envelope down and the signal inside its band. Limiting spreads it and filtering raises
    the peaks again, so each is done twice."""
    for _ in range(2):
        size = np.abs(signal)
        signal = signal * np.minimum(1, _PEAK * np.sqrt(np.mean(size ** 2)) / np.maximum(size, 1e-9))
        signal = fftconvolve(signal, _BAND, 'same')
    return signal


class Sender:
    def __init__(self, weights, code: AccumulatorCode | None = None) -> None:
        """`weights` is a mapping of arrays, or an .npz file of them. Without the text channel's `code`,
        no message is sent."""
        weights = load(weights)
        self._weights = {name: np.asarray(value, np.float32) for name, value in weights.items()}
        self._code = code
        self._layers = sum(name.startswith('tx.rnn.') and name.endswith('.weight_ih_l0') for name in self._weights)

    def send(self, samples, message: str = '') -> np.ndarray:
        """One over: speech at 16,000 samples a second, with `message` looped beside it."""
        return confine(modulate(self.values(speech.frames(samples), text.encode(message, self._code), {})))

    def values(self, features, bits, states):
        said = features / 3
        bits = 1 - 2 * np.resize(bits, len(said)).astype(np.float32)
        w = self._weights
        layers = [np.tanh(dense(w, 'tx.inp', np.c_[said, bits]))]
        for i in range(self._layers):
            layers.append(recur(w, f'tx.rnn.{i}', layers[-1], states.get(i)))
            if len(said):
                states[i] = layers[-1][-1].copy()
        values = dense(w, 'tx.out', np.concatenate(layers, 1)) * w['tx.scale']
        return values.reshape(-1, FRAME_VALUES, 2) @ np.array([1, 1j])


class Limiter:
    """One pass of confine, using the RMS up to this block. Retain the centred FIR's delay."""

    def __init__(self):
        self.power = self.count = 0
        self.history = np.zeros(_TAPS - 1, complex)
        self.skip = _TAPS // 2

    def take(self, x, final):
        size = abs(x)
        self.power += size @ size
        self.count += len(x)
        peak = _PEAK * np.sqrt(self.power / self.count)
        x = x * np.minimum(1, peak / np.maximum(size, 1e-9))
        if final:
            x = np.pad(x, (0, _TAPS // 2))
        joined = np.concatenate((self.history, x))
        self.history = joined[-(_TAPS - 1):]
        y = np.convolve(joined, _BAND, 'valid')[self.skip:]
        self.skip = 0
        return y
