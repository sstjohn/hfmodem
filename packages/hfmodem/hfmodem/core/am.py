# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Listening filters for AM and SSB at the station page's 8 kHz rate."""
from __future__ import annotations

import numpy as np

RATE = 8000
SIZE = 640
HOP = SIZE // 4
_TIME = (np.arange(SIZE) - SIZE // 2) / RATE
_WINDOW = .5 + .5 * np.cos(2 * np.pi * _TIME * RATE / SIZE)
_HZ = np.fft.rfftfreq(SIZE, 1 / RATE)
_SEARCH = np.flatnonzero((_HZ >= 300) & (_HZ <= 2700))


def _ramp(x, start, stop):
    return np.clip((x - start) / (stop - start), 0., 1.)


class _Overlap:
    """Four Hann products overlap at each sample. Their sum is 1.5."""

    def __init__(self):
        self._input = np.zeros(0)
        self._sum = np.zeros(SIZE)
        self._ready = np.zeros(SIZE)

    def push(self, samples):
        """Return as many samples as arrived, delayed by SIZE."""
        data = np.concatenate((self._input, samples))
        parts = [self._ready]
        while len(data) >= SIZE:
            self._sum += self._frame(data[:SIZE])
            parts.append(self._sum[:HOP].copy())
            self._sum[:-HOP] = self._sum[HOP:]
            self._sum[-HOP:] = 0
            data = data[HOP:]
        self._input = data.copy()
        out = np.concatenate(parts)
        self._ready = out[len(samples):].copy()
        voice = out[:len(samples)]
        loud = abs(voice) > .75
        voice[loud] = np.sign(voice[loud]) * (.75 + .25 * np.tanh(4 * (abs(voice[loud]) - .75)))
        return voice.astype(np.float32)


class Receiver(_Overlap):
    """A carrier estimate at the centre of each overlapping window.

    Mixing each analytic window with its own reference follows phase as well as
    frequency.
    """

    def __init__(self):
        super().__init__()
        self.carrier = None
        self._lost = self._hits = self._level = self._last = 0
        self._edge = 1.
        self._gain = 1.

    def _track(self, magnitude):
        floor = max(1e-5, np.median(magnitude[_SEARCH]))
        if self.carrier is None:
            bins = _SEARCH
        else:
            bins = _SEARCH[abs(_HZ[_SEARCH] - self.carrier) <= 20]
        k = bins[magnitude[bins].argmax()]
        # Parabolic interpolation of the Hann main lobe in log amplitude.
        a, b, c = np.log(magnitude[k - 1:k + 2] + 1e-12)
        hz = _HZ[k] + .5 * RATE / SIZE * (c - a) / max(1e-9, 2*b - a - c)
        if abs(hz - _HZ[k]) > 8 or magnitude[k] < floor * (5 if self.carrier is not None else 10):
            self._hits = 0
            self._lost += 1
            if self._lost * HOP > RATE:
                self.carrier = None
                self._level = 0
            return False
        self._hits = self._hits + 1 if abs(hz - self._last) < 5 else 1
        self._last = hz
        if self.carrier is None and self._hits < 3:
            return False
        self._lost = 0
        self.carrier = hz if self.carrier is None else self.carrier + .1 * (hz - self.carrier)
        return True

    def _equalize(self, magnitude):
        # Estimate the receiver skirt from broadband noise. A flat passband
        # or a clean signal with no measurable floor needs no correction.
        middle = np.median(magnitude[(_HZ >= 500) & (_HZ < 1200)])
        shoulder = np.median(magnitude[(_HZ >= 2650) & (_HZ < 2825)])
        # Omit the hour tone itself and its neighbouring bins.
        edge = np.median(magnitude[(abs(_HZ - 3000) >= 37.5) & (abs(_HZ - 3000) <= 87.5)])
        if edge > .0001 and shoulder > 0:
            ratio = min(10., middle / edge, (middle / shoulder) ** 2.5)
            self._edge += .005 * (max(1., ratio) - self._edge)
        return self._edge ** _ramp(_HZ, 2550, 3000) ** 2

    def _frame(self, samples):
        windowed = samples * _WINDOW
        spectrum = np.fft.rfft(windowed)
        magnitude = abs(spectrum)
        if not self._track(magnitude):
            return 0
        mixer = np.exp(-2j * np.pi * self.carrier * _TIME)
        reference = windowed @ mixer
        # Limit recovery to 12 dB below the recent peak. A carrier null
        # must not bring the noise and unfaded sidebands up to full volume.
        self._level = max(abs(reference), .994 * self._level)
        scale = max(abs(reference), self._level / 4)
        offset = _HZ - self.carrier
        distance = abs(offset)
        # Where one side runs out of passband, give its weight to the other.
        lower = _ramp(self.carrier - distance, 300, 400)
        upper = _ramp(self.carrier + distance, 3100, 3025)
        weight = np.where(offset > 0, upper, lower) / np.maximum(1, lower + upper)
        weight *= _ramp(distance, 145, 245)
        weight *= self._equalize(magnitude)
        # A single slow release avoids spectral holes. The whole window
        # opens for a short tick as well as for a voiced syllable.
        band = (magnitude * weight)[weight > 0]
        noise = max(1e-9, np.median(band)) * np.sqrt(len(band)) / SIZE
        analytic = np.fft.ifft(spectrum * weight, SIZE)
        audio = (analytic * mixer * (reference.conjugate() / abs(reference))).real
        target = .5 + .5 * _ramp(abs(audio).max() / noise, 5., 8.)
        self._gain = max(target, self._gain - .1)
        return self._gain * audio * _WINDOW * (2 * .35 * _WINDOW.sum() / (1.5 * scale))


class CleanVoice(_Overlap):
    """Already demodulated SSB. Only steady narrow peaks get a deep cut."""

    band = _ramp(_HZ, 180, 300) * _ramp(_HZ, 3000, 2650)

    def __init__(self):
        super().__init__()
        self._steady = np.zeros_like(_HZ)
        self._average = np.zeros_like(_HZ)
        self._floor = None
        self._level = .02

    def _notch(self, magnitude):
        # Require a peak to stand above both shoulders for about half a second.
        self._average += .16 * (magnitude - self._average)
        shoulders = np.maximum(np.roll(self._average, 4), np.roll(self._average, -4))
        peak = (self._average > 5 * shoulders) & (magnitude > .35 * self._average)
        self._steady = np.clip(self._steady + np.where(peak, 1, -3), 0, 25)
        depth = _ramp(self._steady, 15, 25)
        return 1 - .985 * np.maximum.reduce([np.roll(depth, i) for i in range(-2, 3)])

    def _reduce(self, magnitude):
        # A floor per bin follows a quieter channel faster than a new syllable.
        if self._floor is None:
            self._floor = magnitude.copy()
        self._floor += np.where(magnitude < self._floor, .12, .025) * (magnitude - self._floor)
        ratio = magnitude / np.maximum(self._floor, 1e-8)
        return .45 + .55 * np.convolve(_ramp(ratio, 1.5, 4), [.25, .5, .25], 'same')

    def _volume(self, audio):
        # Hold the recent syllable peak through short fades. Limit makeup to 24 dB.
        self._level = max(np.max(abs(audio)), .994 * self._level)
        return .32 / max(.02, self._level)

    def _frame(self, samples):
        spectrum = np.fft.rfft(samples * _WINDOW)
        magnitude = abs(spectrum)
        spectrum *= self.band * self._notch(magnitude)
        audio = np.fft.irfft(spectrum)
        gain = self._volume(audio)
        return gain * np.fft.irfft(spectrum * self._reduce(magnitude)) * _WINDOW / 1.5
