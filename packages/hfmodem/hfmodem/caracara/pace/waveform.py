# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACE V1 at 500 symbols per second on a single 1500 Hz carrier."""
from __future__ import annotations

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import upfirdn

from hfmodem.core.pulse import rrc

from .. import station
from ..waveform import RATE
from . import text

VALUES = 14
SPS = RATE // 500
FRAME = 60 * SPS
POSITIONS = np.array([0, 20, 20, 5, 18, 7])
PILOT = np.exp(-1j * np.pi * np.arange(4) ** 2 / 4)
UP = np.exp(-1j * np.pi * np.arange(60) ** 2 / 60)
START = np.r_[UP, UP.conj()]
END = np.r_[UP.conj(), UP]
PULSE = rrc(np.arange(-40, 41) / 4, .2)
FREE = np.array([np.delete(np.arange(60), p + np.arange(4)) for p in POSITIONS])


def cells(values, call=None, grid=None, *, pauses=None, **options):
    """Flat symbol stream. Each pause flag covers four consecutive 30 ms rows."""
    return Frames(call, grid, **options).take(values, pauses, final=True)


class Frames:
    def __init__(self, call, grid, *, opening=True, closing=True, burst=False, pause_id=True,
                 pause_burst=False, closing_grid=False):
        numbers = text.numbers(call) if call else []
        ids = [text.encode(n) for n in numbers]
        pair = ids * 2 if len(ids) == 1 else ids
        square = [text.encode(text.GRID + station.pack_grid(grid))] if grid and ids else []
        self.cycle = pair + square if pause_id else []
        self.prefix = [text.burst(n) for n in reversed(numbers)] if burst or pause_burst else []
        self.pause_burst = pause_burst and bool(ids)
        self.index = self.quiet = self.turn = self.clock = 0
        self.last = -84
        self.start = [*self.prefix, START] if burst else [START]
        if opening and not burst:
            self.start.extend(self._frame(row) for row in pair)
        self.waiting = self.index + (8 * len(self.prefix) if burst else 0)
        self.closing = (square if closing_grid else []) + (pair if closing else [])

    def _frame(self, row):
        p = POSITIONS[self.index % 6]
        self.index += 1
        return np.concatenate((row[:p], PILOT, row[p:]))

    def take(self, values, pauses, *, final=False):
        values = np.asarray(values, complex)
        if values.ndim != 2 or values.shape[1] != VALUES or len(values) % 4:
            raise ValueError('expected groups of four rows of 14 complex values')
        voice = np.exp(1j * np.angle(values.reshape(-1, 4, VALUES).transpose(0, 2, 1))).reshape(-1, 56)
        if pauses is None:
            pauses = np.zeros(len(voice), bool)
        out, self.start = self.start, []
        for row, pause in zip(voice, pauses, strict=True):
            self.clock += 1
            self.quiet = self.quiet + 1 if pause else 0
            if pause and self.waiting:
                self.waiting -= 1
                continue
            if self.quiet >= 3 and self.clock - self.last >= 84:
                if self.pause_burst:
                    out.extend([END, *self.prefix, START])
                    self.index = 0
                    self.waiting = 4 + 8 * len(self.prefix) - 1
                    self.last = self.clock
                    continue
                if self.cycle:
                    row = self.cycle[self.turn % len(self.cycle)]
                    self.turn += 1
                    self.last = self.clock
            out.append(self._frame(row))
        if final:
            out.extend(self._frame(row) for row in self.closing)
            out.append(END)
        return np.concatenate(out) if out else np.empty(0, complex)


class Modulator:
    """Keep one frame either side of the output for peak reduction and pulse shaping."""

    def __init__(self):
        self.pending = np.empty(0, complex)
        self.before = 0

    def take(self, symbols, *, final=False):
        x = np.concatenate((self.pending, symbols))
        out = []
        while len(x) >= self.before + 120:
            stop = self.before + 60
            out.append(modulate(x[:stop + 60])[self.before * SPS:stop * SPS])
            x = x[self.before:]
            self.before = 60
        if final and len(x) > self.before:
            out.append(modulate(x)[self.before * SPS:])
        self.pending = x.copy()
        return np.concatenate(out) if out else np.empty(0)


def modulate(symbols, *, peak_db=1.):
    """Limit at four samples per symbol, then interpolate the occupied bins to 8 kHz."""
    wave = upfirdn(PULSE, symbols, up=4)
    size = next_fast_len(len(wave))
    wave = np.pad(wave, (0, size - len(wave)))
    edge = size * 300 // 2000
    for _ in range(12):
        peak = 10 ** (peak_db / 20) * np.sqrt(np.vdot(wave, wave).real / (4 * len(symbols)))
        wave *= np.minimum(1., peak / np.maximum(abs(wave), 1e-15))
        spectrum = fft(wave)
        spectrum[edge + 1:-edge] = 0
        wave = ifft(spectrum)
    bins = np.zeros(4 * size, complex)
    bins[:edge + 1] = spectrum[:edge + 1]
    bins[-edge:] = spectrum[-edge:]
    base = ifft(bins)[160:160 + len(symbols) * SPS]
    base /= np.sqrt(np.mean(abs(base) ** 2))
    return (base * np.exp(2j * np.pi * 1500 * np.arange(len(base)) / RATE)).real
