# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The stretch of audio a slot is decoded in, transformed once and worked on in slices.

A signal is taken out of the transform as a few hundred of its bins, which make a slow
complex baseband signal; it is subtracted by putting the difference back.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import fft

#: The stream rate every spectrum is scaled to, whatever rate the audio came at.
RATE = 12000


@dataclass(frozen=True)
class Window:
    """`seconds` of audio that open `lead_s` before the slot, early for a clock that is ahead.

    `base` is the rate of the baseband signals and `per` their samples in a symbol.
    """
    seconds: float
    lead_s: float
    base: float
    per: int

    @cached_property
    def n(self) -> int:
        return round(self.seconds * RATE)

    @cached_property
    def m(self) -> int:
        return round(self.seconds * self.base)

    @property
    def bin_hz(self) -> float:
        return 1 / self.seconds

    @cached_property
    def _slice(self) -> np.ndarray:
        below = 3 * self.m // 8
        return (np.arange(self.m) + below) % self.m - below

    @cached_property
    def _smoother(self) -> np.ndarray:
        """What a gain that changes over a few symbols looks like, as a filter on a slice."""
        n = 3 * self.per
        shape = np.hanning(2 * n + 1)[1:-1]
        kernel = np.zeros(self.m)
        kernel[:len(shape)] = shape / shape.sum()
        return fft.fft(np.roll(kernel, 1 - n)).astype(np.complex64)

    def held_s(self, samples: int, rate: int, start: int) -> float:
        """How much of the window the audio fills."""
        begin = start - self.lead_s * rate
        return max(min(samples, begin + self.seconds * rate) - max(begin, 0), 0) / rate

    def spectrum(self, audio: np.ndarray, rate: int, start: int) -> np.ndarray:
        """The transform of the window about the slot that begins at sample `start`."""
        n = round(self.seconds * rate)
        begin = start - round(self.lead_s * rate)
        piece = audio[max(begin, 0):max(begin + n, 0)].astype(np.float32)
        window = np.zeros(n, dtype=np.float32)
        window[max(-begin, 0):max(-begin, 0) + len(piece)] = piece
        out = np.zeros(self.n // 2 + 1, dtype=np.complex64)
        got = fft.rfft(window)[:len(out)]
        out[:len(got)] = got * (RATE / rate)
        return out

    def baseband(self, spectrum: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each frequency's surroundings mixed down to near zero, and exactly what was mixed."""
        centre = np.round(np.asarray(hz) / self.bin_hz).astype(np.int64)
        at = centre[:, None] + self._slice
        inside = (at >= 0) & (at < len(spectrum))
        piece = np.where(inside, spectrum[np.where(inside, at, 0)], 0)
        return fft.ifft(piece, axis=1) * (self.m / self.n * 2), centre * self.bin_hz

    def take_out(self, spectrum: np.ndarray, shape: np.ndarray, hz: float, start: int) -> float:
        """Subtract a signal, in place, following its fading; return its power.

        `shape` is the signal at baseband, unit amplitude, its zero at `hz`.
        """
        base, near = self.baseband(spectrum, np.array([hz]))
        model = np.zeros(self.m, dtype=np.complex64)
        a, b = max(start, 0), min(start + len(shape), self.m)
        turns = (hz - near[0]) * np.arange(a - start, b - start) / self.base
        model[a:b] = shape[a - start:b - start] * np.exp(2j * np.pi * turns)
        cover = fft.ifft(fft.fft(np.abs(model) ** 2) * self._smoother).real
        gain = fft.ifft(fft.fft(base[0] * model.conj()) * self._smoother) / np.maximum(cover, 0.1)
        at = round(near[0] / self.bin_hz) + self._slice
        inside = (at >= 0) & (at < len(spectrum))
        spectrum[at[inside]] -= (fft.fft(gain * model) * (self.n / self.m / 2))[inside]
        return float(np.mean(np.abs(gain[a:b]) ** 2))

    def snr_db(self, spectrum: np.ndarray, power: float, hz: float, reach_hz: float,
               held_s: float) -> float:
        """A taken-out signal over the noise in 2500 Hz, by what is left around it."""
        centre, reach = round(hz / self.bin_hz), round(reach_hz / self.bin_hz)
        near = spectrum[max(centre - reach, 0):centre + reach]
        floor = max(float(np.median(near.real ** 2 + near.imag ** 2)) / np.log(2), 1e-20)
        # The smoothed gain keeps a little of the noise about the signal, and that is not signal.
        leaked = floor * 4 * self.m / self.n ** 2 * float(np.mean(np.abs(self._smoother) ** 2))
        noise = floor / (held_s * RATE) * 2500 / (RATE / 2)
        return float(10 * np.log10(max(power - leaked, leaked / 10) / 2 / noise))


def pieces(base: np.ndarray, start: np.ndarray, length: int) -> np.ndarray:
    """`length` samples of each row from each of its `start` columns, zero past the ends."""
    padded = np.concatenate([base, np.zeros((len(base), 1), dtype=base.dtype)], axis=1)
    at = start[..., None] + np.arange(length)
    at = np.where((at >= 0) & (at < base.shape[1]), at, base.shape[1])
    rows = np.arange(len(base)).reshape((-1,) + (1,) * (at.ndim - 1))
    return padded[rows, at]
