# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Search at 2 kHz around the middle carrier, one frame at a time."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import firwin, lfilter

from ..ofdm import fraction, subtract_lines
from .tables import PILOTS, Tables
from .waveform import FRAME, RATE, USEFUL, reduce_peaks

STEP = 4
BASE = RATE // STEP
BLOCK = FRAME // STEP
FFT = USEFUL // STEP
_FILTER = firwin(65, 840, fs=RATE)
DELAY = (len(_FILTER) - 1) // 2
_MIX = np.exp(-2j * np.pi * 1500 * np.arange(FRAME) / RATE)
_SIZE = 2 * BLOCK
_SHIFTS = np.arange(-38, 39)
_BINS = (_SHIFTS[:, None] + np.arange(_SIZE)) % _SIZE
_HZ = BASE / _SIZE


class FrontEnd:
    def __init__(self):
        self._tail = np.zeros(len(_FILTER) - 1, complex)

    def mix(self, samples):
        mixed, self._tail = lfilter(_FILTER, [1.], samples * _MIX, zi=self._tail)
        return mixed[::STEP]

    def block(self, samples):
        return subtract_lines(self.mix(samples))


def _references(t):
    cells = np.zeros((3, 87), complex)
    cells[0] = reduce_peaks(t.START)[0]
    cells[1:, PILOTS] = t.PILOT
    bins = np.zeros((3, 3, FFT), complex)
    bins[:, :, np.arange(-14, 15)] = cells.reshape(3, 3, 29)
    wave = np.pad(ifft(bins), ((0, 0), (0, 0), (8, 0))).reshape(3, BLOCK)
    return fft(wave / np.linalg.norm(wave, axis=1, keepdims=True), _SIZE).conj().astype(np.complex64)


@dataclass(frozen=True)
class Lock:
    first: int             # prefix in baseband samples
    offset: float
    parity: int
    start: bool


def _prefixes(samples):
    """The pilot comb nearly repeats 7 samples earlier and 8.33 Hz higher.
    The phase between a prefix and its copy distinguishes these peaks.
    """
    repeats = samples[FFT:] * samples[:-FFT].conj()
    profile = np.pad(repeats, (0, FFT)).reshape(-1, 80).sum(0)
    # Allow for a second path up to one prefix away.
    around = np.arange(BLOCK)[:, None] + np.arange(-4, 13)
    held = profile[around % 80].sum(1) / (np.vdot(samples, samples).real + 1e-30)
    phase = np.exp(-2j * np.pi * _SHIFTS * FFT / _SIZE)
    return (phase[:, None] * held).real


class Search:
    """Translate the input spectrum in half-frame bins and correlate all timings at once.

    A start has to stand out by itself or be confirmed by the next pilots. For late entry
    the two possible pilot orders accumulate power separately, allowing the path to fade.
    """
    def __init__(self, tables: Tables):
        self._refs = _references(tables)
        self.reset()

    def reset(self):
        self._pilots = deque(maxlen=16)
        self._total = np.zeros((2, len(_SHIFTS), BLOCK))
        self._pending = deque()

    def look(self, history, first) -> Lock | None:
        samples = history[-_SIZE:]
        shifted = fft(samples.astype(np.complex64))[_BINS]
        held = ifft(self._refs[:, None] * shifted)[..., :BLOCK]
        energy = np.r_[0., np.cumsum(abs(samples) ** 2)]
        power = energy[BLOCK:-1] - energy[:BLOCK]
        score = abs(held) ** 2 / (power + 1e-9 * energy[-1] + 1e-30)
        start, pilots = score[0], score[1:]
        k, i = np.unravel_index(start.argmax(), start.shape)
        if start[k, i] > .078:
            hz = (_SHIFTS[k] + fraction(start[:, i], k)) * _HZ
            self._pending.append((Lock(first + int(i), hz, 0, True), start[k, i], k, i))
        if (first // BLOCK) % 2:
            pilots = pilots[::-1]
        if len(self._pilots) == 16:
            self._total -= self._pilots[0]
        self._pilots.append(pilots)
        self._total += pilots
        if self._pending and first // BLOCK >= self._pending[0][0].first // BLOCK + 2:
            lock, peak, k, i = self._pending.popleft()
            parity = (lock.first // BLOCK) % 2
            support = sum(row[parity, k, i] for row in list(self._pilots)[-2:])
            if peak > .17 or (peak + support > .157 and _prefixes(history[-4 * BLOCK:])[k, i] > 0):
                return lock
        n = len(self._pilots)
        if n >= 6 and self._total.max() > (n + 8 * np.sqrt(n) + 14) / 195:
            repeats = _prefixes(history[-(n + 1) * BLOCK:])
            joint = self._total * (1 + 6 * repeats)
            p, k, i = np.unravel_index(joint.argmax(), joint.shape)
            hz = (_SHIFTS[k] + fraction(self._total[p, :, i], k)) * _HZ
            at = first - (n - 1) * BLOCK
            return Lock(at + int(i), hz, int(p ^ (at // BLOCK % 2)), False)
        return None
