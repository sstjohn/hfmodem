# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Opposite chirps for a start, moving pilots for late entry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import fftconvolve

from ..nora.sync import BASE, BLOCK
from ..ofdm import fraction
from .waveform import PILOT, POSITIONS, PULSE, START

_HZ = BASE / (2 * BLOCK)
_BINS = np.arange(-38, 39)
_TUNES = _BINS * _HZ


def _reference():
    symbols = np.zeros((2, BLOCK), complex)
    symbols[:, ::4] = START.reshape(2, 60)
    impulse = np.roll(np.pad(PULSE, (0, BLOCK - len(PULSE))), -40)
    wave = ifft(fft(symbols) * fft(impulse))
    wave /= np.linalg.norm(wave, axis=1, keepdims=True)
    return fft(wave, 2 * BLOCK).conj().astype(np.complex64)


_REFS = _reference()
_END = ifft(_REFS[::-1].conj())[:, :BLOCK].conj()
_SHIFT = (np.arange(2 * BLOCK) + _BINS[:, None]) % (2 * BLOCK)
_PULSE = np.convolve(PULSE, np.ravel(np.outer(PILOT, [1, 0, 0, 0]))[:-3])
_COARSE = np.arange(-150, 151, 50)
_FILTERS = (_PULSE.conj() * np.exp(-2j * np.pi * np.outer(_COARSE, np.arange(len(_PULSE))) / BASE))
_PHASES = 4 * POSITIONS[(np.arange(6)[:, None] + np.arange(36)) % 6]


@dataclass(frozen=True)
class Lock:
    first: int           # first ordinary frame, in 2 kHz samples
    offset: float
    phase: int
    start: bool
    confined: bool = False


def opening(x, first):
    """The two ambiguity ridges cross at a common delay and frequency."""
    a = fft(x[:2 * BLOCK].astype(np.complex64))[_SHIFT]
    b = fft(x[BLOCK:].astype(np.complex64))[_SHIFT]
    left = ifft(a * _REFS[0])[:, :BLOCK]
    right = ifft(b * _REFS[1])[:, :BLOCK]
    energy = np.r_[0., np.cumsum(abs(x) ** 2)]
    power = energy[BLOCK:] - energy[:-BLOCK]
    floor = energy[-1] * 1e-8 + 1e-30
    up = abs(left) ** 2 / (power[:BLOCK] + floor)
    down = abs(right) ** 2 / (power[BLOCK:-1] + floor)
    score = up + down
    k, i = np.unravel_index(score.argmax(), score.shape)
    if score[k, i] < .185 or min(up[k, i], down[k, i]) < .045:
        return None
    if score[k, i] < .4 * _in_band(x[i:i + 2 * BLOCK], _TUNES[k]):
        return None
    offset = _TUNES[k]
    turn = right[k, i] * left[k, i].conj() * (-1.) ** _BINS[k]
    offset += np.angle(turn) / (2 * np.pi * .12)
    return Lock(first + int(i) + 2 * BLOCK, float(offset), 0, True)


def late(x, first):
    """Fold the matched pilot powers on all six possible frame orders.

    Only test the phase slope on peaks that persist across the moving blocks.
    Each six-frame group can have its own complex gain.
    """
    n = len(x) // BLOCK - 1
    spectrum = (abs(fft(x.reshape(-1, BLOCK))) ** 2).mean(0)
    inside = np.r_[spectrum[:48], spectrum[-48:]].mean()
    outside = np.r_[spectrum[55:90], spectrum[-90:-55]].mean()
    if inside < 1.25 * outside or inside < 1e-25:
        return None
    matches = fftconvolve(x[None, :], _FILTERS[:, ::-1], axes=1)[:, 52:52 + len(x)]
    energy = abs(matches.reshape(len(_COARSE), -1, BLOCK)) ** 2
    baseline = energy.mean(2, keepdims=True)
    energy /= np.maximum(baseline, .15 * baseline.mean(1, keepdims=True) + 1e-30)
    energy = energy.reshape(len(_COARSE), -1)
    # Accumulate the six pilot positions before trying the six rotations.
    folded = energy[:, :-BLOCK].reshape(len(_COARSE), -1, 6 * BLOCK).sum(1)
    wrap = folded[:, :BLOCK] - energy[:, :BLOCK] + energy[:, -BLOCK:]
    at = _PHASES[:, :6] + np.arange(6) * BLOCK
    peaks = np.hstack((folded, wrap))[:, at[:, :, None] + np.arange(BLOCK)].sum(2)
    k, phase, delay = np.unravel_index(peaks.argmax(), peaks.shape)
    if peaks.max() >= n + 4.5 * np.sqrt(n):
        indices = np.arange(n) * BLOCK + _PHASES[phase, :n] + delay
        z = matches[k, indices]
        offsets = _COARSE[k] + np.arange(-35., 35.1, .5)
        rotated = np.exp(-2j * np.pi * np.outer(offsets, indices / BASE)) * z
        score = (abs(rotated.reshape(len(offsets), -1, 6).sum(2)) ** 2).sum(1)
        needed = 5.35 if n == 6 else 4.25 if n == 12 else 3.45
        if score.max() > needed * np.vdot(z, z).real:
            return _candidate(x, first, phase, delay, offsets, score)
    if n < 18:
        return None

    # Fast fading decorrelates a group. Combine adjacent paths and
    # compare phase only between consecutive blocks.
    profiles = peaks.reshape(len(_COARSE), -1)
    paired = profiles + .8 * np.maximum(np.roll(profiles, 4, 1), np.roll(profiles, -4, 1))
    k, phase, delay = np.unravel_index(paired.argmax(), peaks.shape)
    if paired.max() < 1.8 * n + 7 * np.sqrt(n):
        return None
    indices = np.arange(n) * BLOCK + _PHASES[phase, :n] + delay
    offsets = _COARSE[k] + np.arange(-35., 35.1, .5)
    side = matches[k, (indices[:, None] + [-4, 0, 4]) % len(x)]
    products = (side[1:] * side[:-1].conj()).sum(1)
    rate = np.diff(indices) / BASE
    score = (np.exp(-2j * np.pi * np.outer(offsets, rate)) @ products).real
    if score.max() < .3 * np.vdot(side, side).real:
        return None
    return _candidate(x, first, phase, delay, offsets, score)


def _candidate(x, first, phase, delay, offsets, score):
    j = score.argmax()
    # Sustained vowels can repeat at an OFDM lag, but an OFDM signal
    # still has carriers outside the 600 Hz passband.
    inside = _in_band(x, offsets[j])
    if inside < .43 or (inside < .97 and _prefix(x)):
        return None
    offset = offsets[j] + .5 * fraction(score, j)
    return Lock(first + int(delay), offset, int(phase), False, inside >= .97)


def _prefix(x):
    """RADE, NORA and Mondrian repeat part of each symbol at a fixed lag."""
    for length in (40, 80, 48):
        lag = length - 8
        a = x[:-length].reshape(-1, length)
        b = x[lag:-8].reshape(-1, length)
        repeat = (a.conj() * b).sum(0)
        profile = np.convolve(np.r_[repeat, repeat[:5]], np.ones(6), 'valid')
        if abs(profile).max() > .4 * 6 * np.vdot(a, a).real / length:
            return True
    return False


def _in_band(x, offset):
    bins = abs(fft(x)) ** 2
    hz = np.fft.fftfreq(len(x), 1 / BASE)
    return bins[abs(hz - offset) < 300].sum() / (bins.sum() + 1e-30)


def ending(samples, offset):
    """At the tracked clock, allow either path to carry the closing pair."""
    x = samples * np.exp(-2j * np.pi * offset * np.arange(len(samples)) / BASE)
    windows = np.lib.stride_tricks.sliding_window_view(x, 2 * BLOCK).reshape(-1, 2, BLOCK)
    score = abs((windows * _END).sum(2)) ** 2 / ((abs(windows) ** 2).sum(2) + 1e-30)
    peaks = score.max(0)
    return peaks.sum() > .12 and peaks.min() > .025 and peaks.sum() > .33 * _in_band(x, 0)
