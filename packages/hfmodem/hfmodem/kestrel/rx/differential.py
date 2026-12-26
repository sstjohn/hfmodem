# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Noise estimates for differential PSK increments."""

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
