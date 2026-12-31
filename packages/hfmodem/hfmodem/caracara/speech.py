# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Speech in and out as spectrograms: 16,000 samples a second, 100 rows a second."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

RATE, HOP = 16000, 160
MELS = 128
_SHORT = 400

# What RADE V2 carries of the voice, for each 10 ms: 18 cepstral coefficients of its band energies, its
# pitch in octaves below 500 Hz and how strongly it is voiced.
SHAPE = 18
ROW = 4 * (SHAPE + 2)
_EDGES = 4 * np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40])  # 50 Hz apart
_FRAME = 320
_SLOPE = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(_FRAME) + .5) / _FRAME) ** 2)
_COSINES = np.cos((np.arange(SHAPE)[:, None] + .5) * np.arange(SHAPE) * np.pi / SHAPE) / 3
_COSINES[:, 0] /= np.sqrt(2)

_VOICE, _TURN = 640, 1024       # the pitch is looked for in 40 ms, a turn of the transform being longer
_LOW = slice(4, 65)             # 62 to 1,000 Hz
_STEPS = 32                     # to the octave
_PERIODS = 32 * 2 ** (np.arange(3 * _STEPS + 1) / _STEPS)
_JUMP = .15 * np.minimum(np.abs(np.subtract.outer(np.arange(len(_PERIODS)), np.arange(len(_PERIODS)))) / _STEPS, 1.5)


@lru_cache(maxsize=1)
def mel_bands() -> np.ndarray:
    """Slaney's triangular bands, to 8 kHz: linear below 1 kHz, 27 to a factor of 6.4 above, each of unit area."""
    top = 15 + 27 * np.log(8) / np.log(6.4)
    at = np.linspace(0, top, MELS + 2)
    edges = np.where(at < 15, at * 200 / 3, 1000 * np.exp((at - 15) * np.log(6.4) / 27))
    hz = np.arange(_SHORT // 2 + 1) * RATE / _SHORT
    rise = (hz - edges[:-2, None]) / np.diff(edges)[:-1, None]
    fall = (edges[2:, None] - hz) / np.diff(edges)[1:, None]
    return (np.maximum(0, np.minimum(rise, fall)) * 2 / (edges[2:] - edges[:-2])[:, None]).astype(np.float32)


def _window(size: int) -> np.ndarray:
    return np.hanning(size + 1)[:-1].astype(np.float32)


def spectrum(speech) -> np.ndarray:
    """log10 mel power, as a speech recognizer takes it."""
    padded = np.pad(np.asarray(speech, np.float32), _SHORT // 2, mode='reflect')
    pieces = np.lib.stride_tricks.sliding_window_view(padded, _SHORT)[::HOP][:len(speech) // HOP]
    power = np.abs(np.fft.rfft(pieces * _window(_SHORT)).astype(np.complex64)) ** 2
    return np.log10(np.maximum(power @ mel_bands().T, 1e-10))


@lru_cache(maxsize=1)
def _bands() -> np.ndarray:
    at = np.arange(_FRAME // 2 + 1)
    peaks = np.eye(SHAPE)
    peaks[[0, -1]] *= 2         # half as wide as the rest
    return np.stack([np.interp(at, _EDGES, peak) for peak in peaks], 1)


def _shape(speech: np.ndarray) -> np.ndarray:
    speech = 32768 * np.append(speech[:1], speech[1:] - .85 * speech[:-1])
    pieces = np.lib.stride_tricks.sliding_window_view(np.pad(speech, _FRAME // 2), _FRAME)[:-1:HOP]
    level = np.log10(np.abs(np.fft.rfft(pieces * _SLOPE) / _FRAME) ** 2 @ _bands() + .01)
    top = slope = np.full(len(level), -2.)
    for band in level.T:        # a view: nothing falls 80 dB below the loudest band, or 25 dB from one to the next
        band[:] = np.maximum(np.maximum(top - 8, slope - 2.5), band)
        top, slope = np.maximum(top, band), np.maximum(slope - 2.5, band)
    shape = level @ _COSINES
    shape[:, 0] -= 4
    return shape


def _pitch(speech: np.ndarray, rows=slice(None), score=None) -> tuple[np.ndarray, np.ndarray]:
    """Octaves below 500 Hz, and how alike the voice is one period on, the period being where it is most alike."""
    early = HOP // 2
    pieces = np.lib.stride_tricks.sliding_window_view(np.pad(speech, _VOICE // 2 + early), _VOICE)[:len(speech):HOP]
    power = np.abs(np.fft.rfft(pieces[rows] * np.hanning(_VOICE + 1)[:-1], _TURN)) ** 2
    low = np.zeros_like(power)
    low[:, _LOW] = np.sqrt(power[:, _LOW])
    alike = np.fft.irfft(low, _TURN)
    alike /= alike[:, :1] + 1e-3
    below = _PERIODS.astype(int)
    grid = alike[:, below] + (alike[:, below + 1] - alike[:, below]) * (_PERIODS - below)
    if score is None:
        score = np.zeros(len(_PERIODS))
    path = []
    for row in grid:            # a leap has to be worth it
        score[:] = (score - _JUMP).max(1) + row
        score -= score.max()
        path.append(score.argmax())
    at, near = np.arange(len(grid)), np.round(_PERIODS[path]).astype(int)
    left, middle, right = alike[at, near - 1], alike[at, near], alike[at, near + 1]
    period = near + np.clip((left - right) / 2 / np.minimum(left - 2 * middle + right, -1e-9), -1, 1)
    flat = np.fft.irfft(np.cbrt(power), _TURN)
    return np.log2(period / 32), flat[at, near] / (flat[:, 0] + 1e-9)


class Analysis:
    """Carry the pitch scores and 25 ms of left context. The last hop needs 5 ms more."""

    ahead = _VOICE // 2 - HOP // 2 - HOP

    def __init__(self):
        self.history = np.empty(0)
        self.score = np.zeros(len(_PERIODS))

    def take(self, samples, hops, *, mel=False):
        start = len(self.history) // HOP
        x = np.concatenate((self.history, samples[:hops * HOP + self.ahead]))
        rows = slice(start, start + hops)
        pitch = _pitch(x, rows, self.score)
        said = np.c_[_shape(x)[rows], np.stack(pitch, 1)].astype(np.float32)
        end = (start + hops) * HOP
        self.history = x[end - 3 * HOP:end].copy()
        return (said, spectrum(x)[rows]) if mel else said


def frames(speech) -> np.ndarray:
    """What the sender takes: four rows of band shape, pitch and voicing for each 40 ms."""
    speech = np.asarray(speech, float)
    n = len(speech) // (4 * HOP)
    if not n:
        return np.empty((0, ROW), np.float32)
    speech = speech[:n * 4 * HOP]
    return np.c_[_shape(speech), np.stack(_pitch(speech), 1)].astype(np.float32).reshape(n, ROW)


def sound(log_mel, rounds: int = 60, *, prefix=None) -> np.ndarray:
    """Speech with this spectrogram, its phases found by projecting back and forth."""
    log_mel = np.asarray(log_mel, np.float32)
    bands = mel_bands()
    spread = bands.T / np.maximum(bands.T @ bands.sum(1), 1e-9)[:, None]
    size = np.sqrt(np.maximum(10 ** log_mel @ spread.T, 0))
    window, length = _window(_SHORT), len(size) * HOP + _SHORT
    at = np.arange(len(size))[:, None] * HOP + np.arange(_SHORT)
    weight = np.bincount(at.ravel(), np.tile(window ** 2, len(size)), length) + 1e-3
    draw = np.random.default_rng(0)
    now = size * np.exp(2j * np.pi * draw.random(size.shape))
    last = np.zeros_like(now)
    if prefix is not None:
        blend = .5 + .5 * np.cos(np.linspace(0, np.pi, len(prefix)))
    for _ in range(rounds):
        out = np.bincount(at.ravel(), (np.fft.irfft(now, _SHORT) * window).ravel(), length) / weight
        if prefix is not None:
            # Preserve the phase of a preceding window as the projection converges.
            joint = out[_SHORT // 2:_SHORT // 2 + len(prefix)]
            joint += blend * (prefix - joint)
        fresh = np.fft.rfft(out[at] * window)
        lead = fresh + .9 * (fresh - last)
        now, last = size * lead / (np.abs(lead) + 1e-9), fresh
    return out[_SHORT // 2:_SHORT // 2 + len(size) * HOP]
