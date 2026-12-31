# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NORA V2 over the air, 29 carriers and three symbols every 120 ms."""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin

from .. import ofdm
from ..waveform import PREFIX, RATE
from .tables import PILOTS, VOICE, Tables
from .text import encode

USEFUL = 288
SYMBOL = USEFUL + PREFIX
FRAME = 3 * SYMBOL
SPACING = RATE / USEFUL
CARRIERS = np.arange(40, 69)
ID_SIGN = np.repeat([-1, 1, -1], 3)
BAND = firwin(101, [1026, 1974], pass_zero=False, window=('kaiser', 2.4), fs=RATE)


def cells(tables: Tables, values, call: str, grid=None, *, pauses=None) -> np.ndarray:
    """One row per frame including start and sign-off. A pause flag covers 120 ms."""
    return Frames(tables, call, grid).take(values, pauses, final=True)


class Frames:
    def __init__(self, tables, call, grid):
        self.tables = tables
        signs = 1. - 2 * encode(call, grid)[tables.ID_PERM]
        self.data = (signs[:, ::2] + 1j * signs[:, 1::2]) / np.sqrt(2)
        self.index, self.quiet, self.last = 0, 0, -84

    def take(self, values, pauses, *, final=False):
        values = np.asarray(values, complex)
        if values.ndim != 2 or values.shape[1] != 19 or len(values) % 4:
            raise ValueError('expected groups of four rows of 19 complex values')
        count = len(values) // 4
        tables = self.tables
        first = int(self.index == 0)
        out = np.zeros((first + count + 4 * final, 87), complex)
        if first:
            out[0] = tables.START
        power = (abs(values) ** 2).mean(axis=1, keepdims=True)
        out[first:first + count, VOICE] = (values / np.sqrt(np.maximum(power, 1e-30))).reshape(count, 4, 19)
        out[:, PILOTS] = tables.PILOT[(self.index + np.arange(len(out))) % 2]

        def identify(i, end):
            out[i, PILOTS] *= ID_SIGN
            out[i, tables.ID_MARK] = tables.ID_MARKS[end]
            out[i, tables.ID_DATA] = self.data[(self.index + i) % 2]

        if pauses is not None:
            for i, pause in zip(range(first, first + count), pauses, strict=True):
                self.quiet = self.quiet + 1 if pause else 0
                if self.quiet >= 3 and self.index + i - self.last >= 84:
                    identify(i, 0)
                    self.last = self.index + i
        for i in range(first + count, len(out)):
            identify(i, 1)
        self.index += len(out)
        return out


def reduce_peaks(frames) -> np.ndarray:
    """Clip at 1 dB above RMS, projecting back onto the occupied bins and fixed pilots."""
    original = np.asarray(frames).reshape(-1, 87)
    x = ofdm.reduce_peaks(original.reshape(-1, 29), USEFUL, CARRIERS, pilots=(PILOTS, original[:, PILOTS]))
    return x.reshape(-1, 87)


def modulate(frames) -> np.ndarray:
    """Real 8 kHz samples, including the last four samples and the filter tail."""
    return Modulator().take(frames, final=True)


class Modulator(ofdm.Modulator):
    def __init__(self):
        super().__init__(USEFUL, CARRIERS, BAND)

    def take(self, frames, *, final=False):
        return super().take(reduce_peaks(frames).reshape(-1, 29), final=final)
