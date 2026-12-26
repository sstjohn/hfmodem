# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Correlation with taps one symbol apart, at every sample.

Such a comb never mixes two sample phases of the symbol, so each phase is its
own short transform: a few hundred points in cache rather than one transform
over the whole window.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import fft, ifft, irfft, next_fast_len, rfft


def correlations(x: np.ndarray, combs, stride: int):
    """For each `taps` of `combs`, `sum(taps[k] * x[i + k * stride])` at every `i`
    whose taps all lie inside `x`; real when both are."""
    combs = [np.asarray(taps) for taps in combs]
    real = not np.iscomplexobj(x) and not any(np.iscomplexobj(taps) for taps in combs)
    rows = -(-len(x) // stride)
    n = next_fast_len(rows, real)
    phases = np.zeros((stride, n), float if real else complex)
    whole = len(x) // stride
    phases[:, :whole] = x[:whole * stride].reshape(whole, stride).T
    phases[:len(x) - whole * stride, whole:rows] = x[whole * stride:, None]
    forward, inverse = (rfft, irfft) if real else (fft, ifft)
    spectrum = forward(phases, axis=1, overwrite_x=True)
    for taps in combs:
        valid = len(x) - (len(taps) - 1) * stride
        if valid <= 0:
            yield np.zeros(0, phases.dtype)
            continue
        summed = inverse(spectrum * forward(taps.conj(), n).conj(), n, axis=1, overwrite_x=True)
        yield summed[:, :rows - len(taps) + 1].T.ravel()[:valid]


def correlate(x: np.ndarray, taps: np.ndarray, stride: int) -> np.ndarray:
    return next(correlations(x, (taps,), stride))
