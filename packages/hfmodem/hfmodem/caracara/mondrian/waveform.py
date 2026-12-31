# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Alternating pilot chirps and four data symbols every 120 ms."""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin

from .. import ofdm
from ..waveform import PREFIX, RATE
from . import text

USEFUL = 160
SYMBOL = USEFUL + PREFIX
FRAME = 5 * SYMBOL
CARRIERS = np.arange(7, 54)
VALUES = 44
BAND = firwin(71, [235, 2765], pass_zero=False, window=('kaiser', 2.4), fs=RATE)
_K = np.arange(47)
_UP = np.exp(-1j * np.pi * _K * (_K + 1) / 47)
PILOTS = np.stack([_UP, _UP.conj()])
END = _UP ** 2
ROWS = np.arange(4)[:, None]
SLOW = 5 + 3 * ROWS + 15 * np.arange(3)
BITS = (ROWS + np.arange(3)) % 3
VOICE = np.stack([np.delete(_K, row) for row in SLOW])


def cells(values, call=None, grid=None):
    """Carrier order before peak reduction, including the closing pilot and both markers."""
    values = np.asarray(values, complex)
    if values.ndim != 2 or values.shape[1] != VALUES or len(values) % 4:
        raise ValueError('expected groups of four rows of 44 complex values')
    count = len(values) // 4
    out = np.empty((count * 5 + 3, 47), complex)
    out[::5] = PILOTS[np.arange(count + 1) % 2]
    out[-2:] = END
    data = out[:-3].reshape(count, 5, 47)[:, 1:]
    power = (abs(values) ** 2).mean(1, keepdims=True)
    data[:, ROWS, VOICE] = (values / np.sqrt(np.maximum(power, 1e-30))).reshape(count, 4, VALUES)
    signs = 1. - 2 * text.encode(call, grid)
    data[:, ROWS, SLOW] = signs[np.arange(count) % text.FRAMES][:, BITS]
    return out


def modulate(symbols, *, peak_db=1.):
    x = np.array(symbols, complex, copy=True)
    data = x[:-3].reshape(-1, 5, 47)[:, 1:]
    # Bound the space used by the oversampled FFT on long overs.
    for start in range(0, len(data), 128):
        group = data[start:start + 128]
        reduced = ofdm.reduce_peaks(group.reshape(-1, 47), USEFUL, CARRIERS, peak_db=peak_db)
        group[:] = reduced.reshape(group.shape)
    return ofdm.modulate(x, USEFUL, CARRIERS, BAND)
