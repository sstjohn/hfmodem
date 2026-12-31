# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Resolve path delays on the pilots and interpolate their gains between frames."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import ofdm
from .sync import BASE, BLOCK, FFT, K, WIDTH
from .waveform import BITS, END, PILOTS, ROWS, SLOW, VOICE

_EARLY = np.exp(2j * np.pi * K * 8 / FFT)
_WINDOW = np.arange(FFT) + 8
_DELAYS = np.arange(-18., 18.01, .25)
_WAVES = np.exp(-2j * np.pi * np.outer(_DELAYS, K) / FFT)
_TRIALS = np.arange(-480, 481, 4)
_TURNS = np.exp(-2j * np.pi * np.outer(_TRIALS, _WINDOW) / BASE)
_FRACTIONS = np.arange(1, 5) / 5


@dataclass(frozen=True)
class Frame:
    sample: int
    offset: float
    snr_db: float
    values: np.ndarray
    log_snr: np.ndarray
    soft: np.ndarray
    present: bool


def _pilots(x, refs, offset):
    return np.fft.fft(x * np.exp(-2j * np.pi * offset * _WINDOW / BASE))[..., K] * _EARLY * refs.conj()


def _tune(x, refs, offset, samples):
    """Choose the frequency whose two pilot orders focus at the same delay.

    Phase between pilots gives the fine adjustment but repeats every 8 1/3 Hz.
    Resolve that ambiguity from the rotation within each pilot.
    """
    acquiring = len(x) <= 5
    near = abs(_TRIALS + offset) <= 240 if acquiring else abs(_TRIALS) <= 80
    trials = _TRIALS[near]
    pilots = _pilots(x * _TURNS[near, None], refs, offset)
    power = (abs(pilots @ _WAVES[::2].conj().T) ** 2).sum(1)
    # The phase across the cyclic prefix distinguishes neighbouring aliases.
    symbols = samples.reshape(-1, WIDTH)
    a, b = symbols[:, 2:16], symbols[:, FFT + 2:]
    repeat = 2 * np.vdot(a, b) / (np.vdot(a, a).real + np.vdot(b, b).real + 1e-20)
    support = (repeat * np.exp(-2j * np.pi * (trials + offset) * FFT / BASE)).real
    score = power * np.exp(support[:, None])
    if acquiring:
        # Peaks from different paths can meet at a spurious tuning. Prefer
        # the one that also explains the other arrival on both chirps.
        separation = abs(np.arange(power.shape[1]) - power.argmax(1)[:, None])
        echo = np.where((separation > 3) & (separation <= 33), score, 0.)
        score += echo.max(1, keepdims=True)
    k, main = np.unravel_index(score.argmax(), score.shape)
    profile = score[:, main]
    coarse = offset + trials[k]
    if 0 < k < len(trials) - 1:
        coarse += 4 * ofdm.fraction(profile, k)
    return coarse


def _paths(pilots):
    """Project out the strongest arrival before looking for a second one."""
    power = (abs(pilots @ _WAVES.conj().T) ** 2).mean(0) / len(K)
    main = power.argmax()
    wave = _WAVES[main]
    residual = pilots - np.outer(pilots @ wave.conj(), wave) / len(K)
    second = (abs(residual @ _WAVES.conj().T) ** 2).mean(0) / len(K)
    distance = abs(_DELAYS - _DELAYS[main])
    second[(distance < 1.5) | (distance > 16.75)] = 0
    echo = second.argmax()
    threshold = (abs(residual) ** 2).mean() * (1 + 5 / np.sqrt(len(pilots)))
    if second[echo] > max(.025 * power[main], threshold):
        return np.array([main, echo])
    return np.array([main])


def _interpolate(gains, noise):
    """Wiener weights for the four intervening symbols, with one pilot of lookahead."""
    power = max((abs(gains) ** 2).mean() - noise, noise / 200)
    sigma = ofdm.doppler_width(gains, power, noise)
    times = np.arange(len(gains)) - len(gains) + 2

    def covariance(at):
        return power * np.exp(-.5 * (2 * np.pi * .12 * sigma * (at[:, None] - times)) ** 2)

    cross = covariance(_FRACTIONS)
    weights = np.linalg.solve(covariance(times) + noise * np.eye(len(times)), cross.T).T
    error = np.maximum(0., power - (weights * cross).sum(1))
    return weights @ gains, error[:, None] * gains.shape[1]


class Tracker:
    def __init__(self, offset):
        self.offset = offset
        self.shift = 0
        self._waves = np.ones((1, len(K)))

    def read(self, samples, parity, sample):
        """Read the last data frame bracketed by pilots in this window."""
        times = np.arange(0, len(samples) - WIDTH + 1, BLOCK)
        refs = PILOTS[(parity + np.arange(len(times))) % 2]
        x = samples[times[:, None] + _WINDOW]
        coarse = _tune(x, refs, self.offset, samples)
        pilots = _pilots(x, refs, coarse)
        paths = _paths(pilots)
        waves = _WAVES[paths]
        gains = pilots @ np.linalg.pinv(waves)
        residual = pilots - gains @ waves
        noise = max((abs(residual) ** 2).sum() / (len(times) * (len(K) - len(paths))), 1e-20)
        level = (abs(gains) ** 2).sum(1).mean() / noise - len(paths) / len(K)
        db = ofdm.snr_db(level, len(K), BASE, FFT)
        recent = (abs(gains[-2:]) ** 2).sum() / (2 * noise)
        present = db > -12 and recent > (len(paths) + 2) / len(K)
        if not present:
            # Coast through a fade without following a noise peak.
            return Frame(sample, self.offset, db, np.zeros(VOICE.shape, complex),
                         np.full(VOICE.shape, -2.), np.zeros(3), False)

        turn = np.vdot(gains[:-1], gains[1:])
        fine = np.angle(turn * np.exp(-2j * np.pi * .12 * coarse)) / (2 * np.pi * .12)
        self.offset = float(coarse + fine)
        gains *= np.exp(-2j * np.pi * self.offset * (times - times[-2]) / BASE)[:, None]
        move = int(np.clip(np.round(_DELAYS[paths].mean()), -2, 2))
        self.shift += move
        self._waves = waves * np.exp(2j * np.pi * K * move / FFT)

        estimates, error = _interpolate(gains, noise / len(K))
        channel = estimates @ waves
        # End the FFT just before the earliest path leaves the symbol.
        later = int(np.clip(np.floor(7 + min(_DELAYS[paths])), 0, 8))
        at = np.arange(1, 5)[:, None] * WIDTH + _WINDOW + later
        tuned = samples[times[-2] + at] * np.exp(-2j * np.pi * self.offset * at / BASE)
        data = np.fft.fft(tuned)[:, K] * np.exp(2j * np.pi * K * (8 - later) / FFT)
        variance = noise + error
        matched = channel.conj() * data
        power = abs(channel) ** 2
        values = (matched / (power + variance))[ROWS, VOICE]
        snr = np.log10(np.maximum(.01, (power / variance)[ROWS, VOICE]))
        soft = np.bincount(BITS.ravel(), (matched.real / variance)[ROWS, SLOW].ravel(), minlength=3)
        return Frame(sample, self.offset, db, values, snr, soft, True)

    def ended(self, samples, parity):
        at = np.arange(3)[:, None] * WIDTH + _WINDOW
        tuned = samples[at] * np.exp(-2j * np.pi * self.offset * at / BASE)
        pilot, a, b = np.fft.fft(tuned)[:, K] * _EARLY
        path = pilot * PILOTS[parity % 2].conj()
        mark = (a + b) * END.conj()
        # The two identical markers add coherently on the tracked paths.
        pilot_gains = path @ self._waves.conj().T
        marker_gains = mark @ self._waves.conj().T
        held = np.sum(abs(marker_gains) ** 2) / len(K)
        energy = np.vdot(a, a).real + np.vdot(b, b).real
        agrees = np.vdot(pilot_gains, marker_gains).real / len(K) > .045 * energy
        repeats = np.vdot(a, b).real > .075 * energy
        return (agrees and held > .29 * energy or
                repeats and held > (.21 if agrees else .4) * energy)
