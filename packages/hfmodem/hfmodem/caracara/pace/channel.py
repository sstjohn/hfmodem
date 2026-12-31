# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fractionally spaced pilot measurements and frequency-domain MMSE equalization."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import fftconvolve

from .. import ofdm
from ..nora.sync import BASE, BLOCK
from .waveform import FREE, PILOT, POSITIONS, PULSE

_LAGS = np.arange(-18, 19)
_PATTERN = np.convolve(PULSE, np.outer(PILOT, [1, 0, 0, 0]).ravel())
_AUTO = np.correlate(_PATTERN, _PATTERN, 'full') / np.vdot(_PATTERN, _PATTERN)
_DELTA = np.arange(len(_AUTO)) - len(_AUTO) // 2
_FREQ = np.r_[np.arange(-3., 3.01, .125), np.arange(-12., -3., .25), np.arange(3.25, 12.1, .25)]
_WIDTHS = np.array([.07, .3, .6, 1., 1.6])
_MIDDLE = np.arange(5, 60, 10)
_N = 96
_BINS = np.arange(-_N * 3 // 5, _N * 3 // 5 + 1)
_RRC = fft(np.roll(np.pad(PULSE, (0, 4 * _N - len(PULSE))), -40))[_BINS].real / 4
_TURN = -2j * np.pi * _BINS / (4 * _N)
_EDGE = np.r_[np.arange(44, 76), np.arange(-75, -43)].reshape(2, -1)


@dataclass(frozen=True)
class Frame:
    sample: int
    offset: float
    snr_db: float
    values: np.ndarray
    log_snr: np.ndarray
    kind: str
    present: bool


def _clock(matched):
    """The fourth moment is smallest when the constant-modulus symbols line up."""
    x = abs(matched.reshape(-1, 4)) ** 2
    power = x.mean(0)
    spread = (x ** 2).mean(0) / np.maximum(power ** 2, 1e-50)
    fundamental = np.dot(spread, [-1, -1j, 1, 1j])
    return np.angle(fundamental) * 2 / np.pi, min(1., abs(fundamental) * 1.7)


def _paths(profile, noise, clock):
    """Remove the pilot autocorrelation sidelobes before testing for an echo."""
    energy = (abs(profile) ** 2).mean(0)
    peak = 6 + energy[6:-6].argmax()
    delay = _LAGS[peak] + ofdm.fraction(energy, peak)
    wave = np.interp(_LAGS - delay, _DELTA, _AUTO)
    residual = profile - profile[:, peak, None] * wave
    other = (abs(residual) ** 2).mean(0)
    other[abs(_LAGS - delay) < 2.5] = 0.
    echo = other.argmax()
    threshold = noise / 4 * (1 + 3 / np.sqrt(len(profile))) + .2 * energy[peak] + .6 * other.mean()
    timing, trust = clock
    adjust = (timing - delay + 2) % 4 - 2
    if abs(adjust) < .85 and energy[peak] > 2 * noise:
        delay += trust * adjust
    if other[echo] > threshold:
        second = _LAGS[echo] + ofdm.fraction(other, echo)
        if abs(abs(second - delay) - 4) < 1.3:
            # Both arrivals should give the same clock on a symbol-spaced echo.
            gap = np.sign(second - delay) * 4
            delay += .3 * (second - delay - gap)
            second = delay + gap
        return np.array([delay, second])
    return np.array([delay])


def _estimate(times, gains, power, noise):
    """Choose a Doppler spectrum and phase slope jointly, using the pilot likelihood."""
    n = len(times)
    t = np.subtract.outer(times, times)
    cov = power * np.exp(-.5 * (2 * np.pi * _WIDTHS[:, None, None] * t) ** 2)
    factors = np.linalg.cholesky(cov + noise * np.eye(n))
    inverse = np.linalg.inv(factors)
    trials = gains[None, :, :] * np.exp(-2j * np.pi * np.outer(_FREQ, times))[:, :, None]
    whitened = inverse @ trials.transpose(1, 0, 2).reshape(n, -1)
    cost = (abs(whitened.reshape(len(cov), n, len(_FREQ), -1)) ** 2).sum((1, 3))
    cost += 2 * gains.shape[1] * np.log(factors.diagonal(axis1=1, axis2=2)).sum(1)[:, None]
    cost += np.minimum(.45 * _FREQ ** 2, 6.)
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    sigma = _WIDTHS[i]
    at = _MIDDLE / 500
    cross = power * np.exp(-.5 * (2 * np.pi * sigma * (at[:, None] - times)) ** 2)
    weights = cross @ inverse[i].T @ inverse[i]
    error = np.maximum(0., power - (weights * cross).sum(1))
    return _FREQ[j], weights @ trials[j], error * gains.shape[1]


def equalize(x, delays, gains, variance):
    """Overlap-save on a 96-symbol window. Combine both roll-off skirts before division."""
    response = (gains @ np.exp(delays[:, None] * _TURN)) * _RRC
    spectrum = fft(x)[_BINS] / 4
    matched = response.conj() * spectrum
    power = abs(response) ** 2
    for side in (matched, power):
        side[:, :len(_BINS) - _N] += side[:, _N:]
    snr = power[:, :_N] / variance[:, None]
    weights = matched[:, :_N] / (power[:, :_N] + variance[:, None])
    values = ifft(np.roll(weights, _BINS[0], axis=1))
    level = 1 / (1 / (1 + snr)).mean(1) - 1
    index = np.arange(60)
    return values[index // 10, index + 18], np.repeat(np.log10(np.maximum(.01, level)), 10)


# At 2 kHz, search the midpoint in eighths of a millisecond and the
# separation in half symbols. Coincident arrivals give a single path.
_SAMPLES = 4 * np.arange(-2, 6)
_DELAYS = np.array([(d - half, d + half) for half in (0, 1, 2) for d in np.arange(-6, 6.25, .25)])
# Mean change in the four matched pilots under 1 dB peak reduction.
_LIMITED = PILOT * [.97 + .095j, .81 - .15j, 1.06 + .11j, .92 - .05j]


def _models():
    """Likelihood and gain filters for one arrival or two up to a symbol apart."""
    # Sample the raised cosine at each possible timing. Include unknown neighbours
    # as interference, with independent unit-power symbols and equal path powers.
    at = (_SAMPLES[None, :, None] - _DELAYS[:, None, :]) / 4
    t = at[..., None] - np.arange(-9, 13)
    pole = abs(t) == 2.5
    pulse = np.sinc(t) * np.cos(.2 * np.pi * t) / np.where(pole, 1., 1 - (.4 * t) ** 2)
    pulse[pole] = .1
    design = pulse[..., 9:13] @ _LIMITED
    pulse[..., 9:13] = 0.
    other = pulse.reshape(len(at), len(_SAMPLES), -1)
    cov = other @ other.transpose(0, 2, 1) / 2 + .04 * np.eye(len(_SAMPLES))
    adj = design.conj().transpose(0, 2, 1)
    full = cov + design @ adj / 2
    # Light regularization keeps coincident taps finite. The Doppler
    # estimator applies its own prior to their combined gain.
    weighted = adj @ np.linalg.inv(cov)
    fit = np.linalg.solve(weighted @ design + .3 * np.eye(2), weighted)
    return np.linalg.inv(full).reshape(len(at), -1), np.linalg.slogdet(full)[1], fit


_PRECISION, _PENALTY, _FIT = _models()


def _short(x, starts, profile, signal):
    """Fit a common delay pair to the pilot history before Doppler smoothing."""
    peak = _LAGS[6 + (abs(profile[:, 6:-6]) ** 2).mean(0).argmax()]
    y = fftconvolve(x, PULSE / 4, mode='same')
    z = y[starts[:, None] + peak + _SAMPLES]
    energy = z.conj().T @ z / (signal * len(z))
    cost = _PENALTY + (_PRECISION @ energy.ravel()).real
    i = cost.argmin()
    # Prefer the wide search if no short channel beats uncorrelated samples.
    if cost[i] >= energy.trace().real:
        return None
    delays = _DELAYS[i] + peak
    gains = z @ _FIT[i].T
    if delays[0] == delays[1]:
        delays, gains = delays[:1], gains.sum(1, keepdims=True)
    return x, delays, gains


def _wide(y, starts, profile, signal, noise):
    delays = _paths(profile, noise, _clock(y[72:-72]))
    peaks = np.round(delays).astype(int)
    design = np.interp(peaks[:, None] - delays, _DELTA, _AUTO)
    gains = np.linalg.solve(design, profile[:, peaks - _LAGS[0]].T).T
    measurement = (noise + signal * (.06 if len(delays) == 1 else .38)) / 4
    if len(delays) == 2 and abs(abs(delays[1] - delays[0]) - 4) < .01:
        # Only the three interior observations are free of unknown neighbours.
        inner = np.column_stack((PILOT[1:], PILOT[:-1]))
        offset = round(min(delays))
        clean = y[starts[:, None] + offset + 4 * np.arange(1, 4)]
        fit = (clean @ np.linalg.pinv(inner).T)[:, np.argsort(delays)]
        blend = signal / (signal + 2 * noise)
        gains += blend * (fit - gains)
        measurement = (noise + .08 * signal) / 3
    return delays, gains, measurement


class Tracker:
    def __init__(self, offset):
        self.offset = offset
        self.shift = 0
        self.match = .6
        self._strong = False

    def read(self, samples, phase, target, sample, *, raw=None):
        """Samples include 18 symbols on either side of the pilot history."""
        n = (len(samples) - 144) // BLOCK
        position = POSITIONS[(phase + np.arange(n)) % 6]
        times = (np.arange(n) - target) * .12 + (position + 1.5) / 500
        t = (np.arange(len(samples)) - 72 - target * BLOCK) / BASE
        rotation = np.exp(-2j * np.pi * self.offset * t)
        x = samples * rotation
        blocks = x[72:-72].reshape(n, BLOCK)
        spectrum = abs(fft(blocks * np.hanning(BLOCK), axis=1)) ** 2 / (1.5 * BLOCK)
        sides = spectrum[:, _EDGE].mean((0, 2))
        floor = sides.min() if sides.max() > 1.5 * sides.min() else sides.mean()
        y = fftconvolve(x, PULSE / 4, mode='same')
        power = (abs(y[72:-72].reshape(n, BLOCK)) ** 2).mean(1)
        noise = max(floor, power.mean() * .0001, 1e-25)
        signal = max(power.mean() - noise, noise / 100)
        level = ofdm.snr_db(signal / noise, 1, 500, 1)
        starts = 72 + BLOCK * np.arange(n) + 4 * position
        indices = starts[:, None, None] + _LAGS[:, None] + 4 * np.arange(4)
        profile = y[indices] @ PILOT.conj() / 4
        found = (abs(profile) ** 2).mean(0).max() / max(power.mean(), 1e-25)
        self.match += (found - self.match) / 12
        # Repeated speech phases can look like interference in a single block.
        # Enter near the model's noise floor and hold through a 5 dB fade.
        self._strong = signal > (10 if self._strong else 30) * noise
        fit = _short(raw * rotation, starts, profile, signal) if self._strong and raw is not None else None
        if fit is None:
            delays, gains, measurement = _wide(y, starts, profile, signal, noise)
        else:
            x, delays, gains = fit
            measurement = (noise + signal * (.04 if len(delays) == 1 else .06)) / 4
        correction, path, error = _estimate(times, gains, signal / len(delays), measurement)
        recent = power[max(0, target - 1):target + 2].mean()
        present = recent > 1.12 * noise and recent > .025 * power.mean()
        if present:
            self.offset += (.85 if abs(correction) > 4 else .4) * correction
            self.shift += int(np.clip(np.round(delays[0] * .45), -2, 2))
        window = slice(target * BLOCK, target * BLOCK + 4 * _N)
        tuned = x[window] * np.exp(-2j * np.pi * correction * t[window])
        values, snr = equalize(tuned, delays, path, noise + error + .015 * signal)
        take = FREE[(phase + target) % 6].reshape(14, 4).T
        return Frame(sample, self.offset, level, values[take], snr[take], 'voice', bool(present))
