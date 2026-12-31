# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Soft decisions and noise estimates for differential PSK increments."""

import numpy as np


def noise_power(steps: np.ndarray, nearest: np.ndarray) -> float | np.ndarray:
    """Estimate cross-product noise along the last axis, one variance per carrier."""
    # Gain changes stretch a step along its radius. The tangential residual
    # estimates half the complex noise power. Weight by the product magnitude
    # so the phase scatter of weak steps has proportionally less influence.
    return 4 * np.mean(np.abs(steps) - (steps * nearest.conj()).real, axis=-1)


def phase_error(steps: np.ndarray, sent: np.ndarray, *, carriers: int = 1) -> float:
    """Equivalent complex error power per step, including corrected decisions."""
    unit = steps / np.maximum(np.abs(steps), 1e-30)
    squared = np.abs(unit - sent) ** 2
    if carriers == 1:
        return float(2 * squared.mean())

    # A tone halfway between FFT bins can randomise both. Limit the
    # worst bin and its worse neighbour, leaving separated fades intact.
    error = 2 * squared.reshape(carriers, -1).mean(axis=1)
    cap = max(0.5, 4 * np.median(error))
    worst = error.argmax()
    if error[worst] > cap:
        neighbour = max((i for i in (worst - 1, worst + 1) if 0 <= i < carriers),
                        key=error.__getitem__)
        error[worst] = cap
        error[neighbour] = min(error[neighbour], cap)
    return float(error.mean())


#: Cells either side of one whose carrier phase is read with it, longest first,
#: and how much of the phase's cell-to-cell agreement must survive at that
#: distance for the span to be used.
_SPANS = (8, 4)
_HELD = 0.5
#: Cell distances the steady turn is measured over, each refining the last.
_LAGS = (1, 4, 16)


def held_bpsk(v: np.ndarray) -> np.ndarray | None:
    """Each BPSK cell of one carrier as the log-likelihood ratio of its two
    phases, read against the carrier phase its neighbours hold, to a sign
    common to the row; None where the phase does not hold across cells.

    Squaring a cell strips its data, so the squares of neighbouring cells agree
    for as long as the channel holds its phase. A reference averaged over them
    is quieter than the single cell a differential product is read against.
    A steady turn from cell to cell, a carrier offset, is taken out first.
    """
    q = v * v
    steps = np.arange(len(v))
    turn = 0.0
    for lag in _LAGS:
        more = np.angle(np.vdot(q[:-lag], q[lag:])) / lag
        q = q * np.exp(-1j * more * steps)
        turn += more
    agree = {m: np.vdot(q[:-m], q[m:]).real / (len(q) - m) for m in (1, *_SPANS)}
    # Squares of unrelated phases agree by this much, three deviations out.
    chance = 3 * np.mean(np.abs(q)) ** 2 / np.sqrt(len(q))
    span = next((m for m in _SPANS if agree[m] >= _HELD * agree[1] > chance), None)
    if span is None:
        return None
    window = np.ones(2 * span + 1)
    phase = (np.unwrap(np.angle(np.convolve(q, window, "same"))) + turn * steps) / 2
    u = v * np.exp(-1j * phase)
    x, y = u.real, u.imag
    cells = np.convolve(np.ones(len(v)), window, "same")
    power = np.convolve(x * x - y * y, window, "same") / cells
    amplitude = np.sqrt(np.maximum(power, 0.02 * np.mean(x * x)))
    # The reference takes one of the window's cells of noise out of quadrature.
    noise = 2 * np.mean(y * y) * (2 * span + 1) / (2 * span)
    return 4 * amplitude * x / max(noise, 1e-30)


def same_sign(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The log-likelihood ratio that two bits agree, from each one's own."""
    return (np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
            + np.log1p(np.exp(-np.abs(a + b))) - np.log1p(np.exp(-np.abs(a - b))))
