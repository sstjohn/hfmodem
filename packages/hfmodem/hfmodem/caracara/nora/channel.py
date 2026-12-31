# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fit the path delays, tuning and Doppler width to a sliding window of pilots."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .. import ofdm
from .sync import BASE, BLOCK, FFT
from .tables import PILOTS, VOICE, Tables
from .waveform import ID_SIGN

_K = np.arange(-14, 15)
_TIMES = np.arange(3)[:, None] * 80 + 4 + np.arange(FFT)
_EARLY = np.exp(2j * np.pi * _K * 4 / FFT)
_DELAYS = np.arange(-10., 10.01, .25)
_P = PILOTS % 29
_EDGES = np.arange(17, 21)
_HISTORY = 17


def _waves(delays):
    return np.exp(-2j * np.pi * np.outer(_K, delays) / FFT)


_STEER = _waves(_DELAYS)[_P]


def _paths(pilots, noise):
    """Resolve echoes in the delay profile after projecting out the strongest path."""
    power = (abs(pilots @ _STEER.conj()) ** 2).mean(0) / 9
    main = power.argmax()
    one = _STEER[:, main]
    residual = pilots - np.outer(pilots @ one.conj(), one) / 9
    distance = abs(_DELAYS - _DELAYS[main])
    second = (abs(residual @ _STEER.conj()) ** 2).mean(0) / 9
    second[(distance < 1.6) | (distance > 8.5)] = 0
    echo = second.argmax()
    threshold = noise * (1 + 3.5 / np.sqrt(len(pilots)))
    if second[echo] > max(.04 * power[main], threshold):
        return _DELAYS[[main, echo]]
    return _DELAYS[[main]]


def _fit(values, waves):
    return values @ np.linalg.pinv(waves).T


def _estimate(pilots, gains, waves, noise, target):
    """Wiener interpolation in time and frequency, with one future frame at most."""
    power = max((abs(gains) ** 2).mean() - noise / 9, noise / 200)
    sigma = ofdm.doppler_width(gains, power, noise / 9)
    # A path rotates smoothly between symbols, including across frame boundaries.
    times = .04 * (np.arange(3 * len(pilots)) - 3 * target)
    corr = np.exp(-.5 * (2 * np.pi * sigma * np.subtract.outer(times, times)) ** 2)
    freq = power * waves @ waves.conj().T
    cov = np.kron(corr, np.ones((3, 3))) * np.tile(freq[np.ix_(_P, _P)], (len(pilots), len(pilots)))
    cross = np.kron(corr[3 * target:3 * target + 3], np.ones((29, 3))) * np.tile(freq[:, _P], (3, len(pilots)))
    cov.flat[::len(cov) + 1] += noise
    weights = cho_solve(cho_factor(cov, check_finite=False), cross.conj().T, check_finite=False).conj().T
    path = weights @ pilots.ravel()
    error = np.maximum(0., power * waves.shape[1] - (weights * cross.conj()).sum(1).real)
    return path, noise + error


@dataclass(frozen=True)
class Frame:
    sample: int             # prefix at 8 kHz
    offset: float
    snr_db: float
    values: np.ndarray
    log_snr: np.ndarray
    kind: str
    soft: np.ndarray | None
    present: bool


class Tracker:
    def __init__(self, tables: Tables, offset: float):
        self.tables = tables
        self.offset = offset
        self.shift = 0       # baseband samples from the initial lock
        self._ids = []

    def _identify(self, y, pilot, waves):
        """Compare the two marker fits, including the six inverted pilots."""
        mark = self.tables.ID_MARK
        known = np.c_[np.tile(pilot * ID_SIGN, (2, 1)), self.tables.ID_MARKS]
        cells = np.r_[PILOTS, mark]
        design = waves[cells % 29]
        held = _fit(y[cells] * known.conj(), design) @ design.T
        power = np.vdot(y[cells], y[cells]).real + 1e-30
        share = (abs(held) ** 2).sum(1) / power
        # A sign-off is sent four times. A weak repeat can still contribute its bits.
        if 2 in self._ids[-3:] and share[1] > .17:
            return 2
        return int(share.argmax()) + 1 if share.max() > .28 else 0

    def read(self, samples, parity, target, sample):
        """Samples start at the tracked prefix. The FFT starts halfway through it."""
        t = self.tables
        n = len(samples) // BLOCK
        at = _TIMES + BLOCK * np.arange(n)[:, None, None]
        tuned = samples * np.exp(-2j * np.pi * self.offset * np.arange(len(samples)) / BASE)
        bins = np.fft.fft(tuned[at], axis=-1) / FFT
        y = (bins[:, :, _K] * _EARLY).reshape(n, 87)
        sides = (abs(bins[:, :, [_EDGES, -_EDGES]]) ** 2).mean((0, 1, 3))
        floor = sides.mean() if sides.max() < 1.6 * sides.min() else sides.min()
        noise = max(floor, (abs(y) ** 2).mean() * .0001, 1e-30)
        reference = t.PILOT[(np.arange(n) + parity) % 2]
        pilots = y[:, PILOTS] * reference.conj()
        history = self._ids[-target:] if target else []
        for i, kind in enumerate(history):
            if kind:
                pilots[i] *= ID_SIGN
        delays = _paths(pilots[:target] if target else pilots, noise)
        waves = _waves(delays)
        for i in range(target, n):
            kind = self._identify(y[i], reference[i], waves)
            if kind:
                pilots[i] *= ID_SIGN
            if i == target:
                self._ids = (self._ids + [kind])[-_HISTORY:]
        gains = _fit(pilots, waves[_P])
        if n >= 3:
            turn = np.vdot(gains[:-1], gains[1:])
            correction = np.angle(turn) / (2 * np.pi * .12)
            self.offset += .55 * correction
        self.shift += int(np.clip(np.round(delays.mean()), -1, 1))
        path, variance = _estimate(pilots, gains, waves, noise, target)
        matched = path.conj() * y[target]
        snr = abs(path) ** 2 / variance
        values = (matched / (abs(path) ** 2 + variance))[VOICE]
        log_snr = np.log10(np.maximum(.01, snr[VOICE]))
        soft = None
        kind = self._ids[-1]
        if kind:
            bits = (matched / variance)[t.ID_DATA]
            soft = np.empty(108)
            soft[t.ID_PERM[(parity + target) % 2]] = np.stack([bits.real, bits.imag], axis=1).ravel()
        level = (abs(y) ** 2).mean() / noise - 1
        snr_db = ofdm.snr_db(level, 29, BASE, FFT)
        recent = (abs(gains[-5:]) ** 2).sum(1).mean()
        present = recent > (waves.shape[1] + 1.2) * noise / 9 and (abs(y[target]) ** 2).mean() > .2 * noise
        return Frame(sample, self.offset, snr_db, values, log_snr,
                     ('voice', 'id', 'end')[kind], soft, bool(present))
