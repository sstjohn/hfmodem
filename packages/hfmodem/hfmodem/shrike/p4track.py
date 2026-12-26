# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Normal-LONG reception through a channel that moves within the packet.

The 25 trainings give 25 looks at the channel. Their common delay structure and
their rate of change are both measured from the packet, then every stretch of
data is equalized with the channel interpolated to its own time and carries its
own noise variance.
"""
from functools import lru_cache

import numpy as np

from . import p4long, p4normal, p4rx

CHIP = p4rx.SAMPLES_PER_CHIP
HALF = CHIP // 2
TRAINING = 32
BLOCKS, DATA = p4long.LAYOUT.blocks, p4long.LAYOUT.block_symbols
LOOKS = BLOCKS + 1
SPACING = TRAINING + DATA
TAPS = np.arange(-6, 7)
REACH = 6
STRETCHES = 4
DOPPLER_HZ = (0., .03, .1, .25, .5, 1.)
_PULSE = np.correlate(p4rx.RRC_TAPS, p4rx.RRC_TAPS, 'full') / np.dot(p4rx.RRC_TAPS, p4rx.RRC_TAPS)
_SEQUENCES = np.array([p4normal.training_sequence(k + 1) for k in range(LOOKS)])
# The midpoint between training centres falls halfway through a chip. Assign
# both sampling phases of that chip to the earlier training.
_NEAREST = (np.arange(p4long.LAYOUT.total_symbols) + SPACING // 2 - TRAINING // 2) // SPACING


def pulse(samples):
    at = np.abs(np.asarray(samples))
    return np.where(at <= p4rx.MATCHED_DELAY, _PULSE[np.minimum(p4rx.MATCHED_DELAY + at, _PULSE.size - 1)], 0.)


def _noise_shape(symbols):
    at = np.r_[CHIP * symbols, CHIP * symbols + HALF]
    return pulse(at[:, None] - at[None])


@lru_cache(maxsize=1)
def _looks():
    """Training rows whose neighbours are all known, and the whitener of their fit."""
    rows = np.arange(TAPS[-1], TRAINING + TAPS[0])
    design = np.stack([_SEQUENCES[:, rows - tap] for tap in TAPS], axis=2)
    inverse = np.linalg.pinv(design)
    both = np.zeros((LOOKS, 2 * len(TAPS), 2 * len(rows)), complex)
    both[:, :len(TAPS), :len(rows)] = both[:, len(TAPS):, len(rows):] = inverse
    covariance = (both @ _noise_shape(rows) @ both.conj().transpose(0, 2, 1)).mean(axis=0)
    power, axes = np.linalg.eigh(covariance)
    keep = power > power.max() * 1e-6
    power, axes = np.sqrt(power[keep]), axes[:, keep]
    return rows, design, inverse, (axes / power).conj().T, axes * power


def _follow(looks, power, times):
    """Posterior mean and variance at ``times`` under the likeliest Doppler spread."""
    at = np.arange(LOOKS) * SPACING / p4rx.CHIP_RATE
    best = None
    for spread in DOPPLER_HZ:
        rate = -2 * (np.pi * spread)**2
        gains, axes = np.linalg.eigh(np.exp(rate * (at[:, None] - at[None])**2))
        gains = np.maximum(gains, 0)
        seen = axes.T @ looks
        total = gains[:, None] * power + 1
        likelihood = -np.sum(abs(seen)**2 / total + np.log(total))
        if best is None or likelihood > best[0]:
            best = likelihood, spread, rate, axes, seen, total
    _, spread, rate, axes, seen, total = best
    if not spread:
        times = times[:1]
    reach = np.exp(rate * (times[:, None] - at[None])**2) @ axes
    mean = reach @ (seen * power / total)
    left = power - abs(reach)**2 @ (power**2 / total)
    return mean, np.maximum(left, 0)


def _training_gains(residual):
    """Limit outliers before they dominate the shared delay covariance."""
    rms = np.sqrt(np.mean(abs(residual)**2, axis=(1, 2)))
    limit = 3 * np.median(rms)
    loud = rms > limit
    if not np.any(loud):
        return None
    gains = np.ones(LOOKS)
    gains[loud] = limit / rms[loud]
    return gains


def body(matched, first_training_start):
    """A placed body's symbols and the noise of each, or None if it is incomplete."""
    start = first_training_start + p4rx.MATCHED_DELAY
    rows, design, inverse, whiten, colour = _looks()
    last = start + CHIP * (p4long.LAYOUT.total_symbols - 1) + CHIP * REACH + HALF
    if start < CHIP * REACH or last >= len(matched):
        return None
    at = start + CHIP * (SPACING * np.arange(LOOKS)[:, None] + rows)
    seen = np.stack([matched[at], matched[at + HALF]], axis=2)
    if not np.any(seen):
        return None
    fits = inverse @ seen
    residual = seen - design @ fits
    scale = _training_gains(residual)
    if scale is not None:
        # Both phases share a gain, so the linear fit scales with it.
        fits *= scale[:, None, None]
        residual *= scale[:, None, None]
        seen = seen * scale[:, None, None]
        if not np.any(seen):
            return None
    noise = float(np.sum(abs(residual)**2) / (residual.size * (1 - len(TAPS) / len(rows))))
    noise = max(noise, 1e-9 * float(np.mean(abs(seen)**2)))
    looks = np.concatenate([fits[:, :, 0], fits[:, :, 1]], axis=1) @ whiten.T / np.sqrt(noise)
    power, axes = np.linalg.eigh(looks.T @ looks.conj() / LOOKS)
    power, axes = power[::-1], axes[:, ::-1]
    floor = 1.1 * (1 + np.sqrt(power.size / LOOKS))**2
    paths = int(np.clip(np.sum(power > floor), 1, 8))
    axes = axes[:, :paths]
    middles = (np.arange(BLOCKS)[:, None] * SPACING + TRAINING / 2
               + (np.arange(STRETCHES) + .5) * DATA / STRETCHES).ravel() / p4rx.CHIP_RATE
    mean, left = _follow(looks @ axes.conj(), np.maximum(power[:paths] - 1, .05), middles)
    shape = colour @ axes * np.sqrt(noise)
    channel = mean @ shape.T
    unsure = left @ np.sum(abs(shape)**2, axis=0) / 2

    window, sent = np.arange(-REACH, REACH + 1), np.arange(-REACH - TAPS[-1], REACH - TAPS[0] + 1)
    lag = window[:, None] - sent
    inside = (lag >= TAPS[0]) & (lag <= TAPS[-1])
    tap = np.where(inside, lag - TAPS[0], 0)
    response = np.concatenate([channel[:, tap] * inside, channel[:, tap + len(TAPS)] * inside], axis=1)
    ambient = (noise * _noise_shape(window)
               + (unsure[:, None, None] + 1e-6 * noise) * np.eye(2 * window.size))
    covariance = response @ response.conj().transpose(0, 2, 1) + ambient
    now = sent.tolist().index(0)
    weights = np.linalg.solve(covariance, response[:, :, now, None])[:, :, 0]
    through = np.sum(weights.conj()[:, :, None] * response, axis=1)
    gain = through[:, now].real.copy()
    through[:, now] = 0
    spill = np.sum(abs(through)**2, axis=1) / gain**2
    hiss = np.sum(weights.conj() * (ambient @ weights[:, :, None])[:, :, 0], axis=1).real / gain**2
    at = (np.arange(BLOCKS)[:, None] * SPACING + TRAINING + np.arange(DATA)).ravel()
    samples = matched[start:start + CHIP * len(_NEAREST):HALF].reshape(-1, 2)
    if scale is not None:
        # Scale before gathering since a window can straddle a gain boundary.
        samples = samples * scale[_NEAREST, None]
    early, late = samples.T
    around = at[:, None] + window
    heard = np.concatenate([early[around], late[around]], axis=1)
    stretch = (np.zeros(at.size, int) if len(gain) == 1 else
               (np.arange(BLOCKS)[:, None] * STRETCHES + np.arange(DATA) * STRETCHES // DATA).ravel())
    symbols = np.sum(weights.conj()[stretch] * heard, axis=1) / gain[stretch]
    noise = np.maximum(hiss, 1e-6) + spill
    return symbols, noise[stretch]
