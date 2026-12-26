# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Build the burst acquisition tones and four-carrier reference."""
from fractions import Fraction
from math import exp, log, tau
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .draw import Draw
else:  # Isolated builds have NumPy but not the modem's runtime dependencies.
    from draw import Draw


def fronts():
    rng = Draw(0)
    pos = np.arange(16)
    pair = np.arange(8)[:, None, None]
    lag = pos[:, None] - pos
    offsets = (31*pair + 15 + lag)*16 + 7

    def histograms(rows, r):
        # One bin per (other row, lag, tone difference). Keep only shifts -3..3.
        bins = offsets + rows[:, :, None] - rows[r]
        hits = np.bincount(bins.ravel(), minlength=8*31*16).reshape(8, 31, 16)
        hits[r, 15, 7] = 0
        keys = 17*pair + hits[:, :, 4:11]
        return np.bincount(keys.ravel(), minlength=8*17).reshape(8, 17)

    def cost(hist):
        counts = hist.sum(axis=(0, 1))
        peak = int(np.flatnonzero(counts)[-1])
        squares = int((counts * np.arange(17)**2).sum())
        return peak, int(counts[peak]), round(Fraction(10000*squares, 16**2))

    best = None
    for restart in range(1, 6):
        rows = np.array([rng.permutation(16)//2 for _ in range(8)])
        hist = np.array([histograms(rows, i) for i in range(8)])
        current = cost(hist)
        temperature = 2.
        for attempt in range(1, 3001):
            r = rng.index(8)
            row = rows[r]
            i, j = rng.index(16), rng.index(16)
            if row[i] == row[j]:
                continue
            row[i], row[j] = row[j], row[i]
            # Reversing a pair negates lag and shift, preserving the histogram.
            trial = hist.copy()
            trial[r] = trial[:, r] = histograms(rows, r)
            proposal = cost(trial)
            dh, dk, ds = (a-b for a, b in zip(proposal, current))
            # Thousandths of energy: peaks are in sixteenths, squares in 1/10000.
            change = 150000*dh + 1000*dk + ds
            accept = change <= 0
            if not accept:
                draw = rng.random()
                threshold = exp(-(change/1000)/temperature)
                if abs(draw-threshold) < 1e-10:
                    raise ArithmeticError(f'uncertain acceptance at {restart=}, {attempt=}')
                accept = draw < threshold
            if accept:
                hist, current = trial, proposal
            else:
                row[i], row[j] = row[j], row[i]
            temperature *= .999
            if best is None or current < best:
                best = current
                result = rows[:4].tolist()
    return dict(zip((1200, 500, 2400, 'T32'), result))


def pilot(n, start, iterations):
    rng = Draw(0)
    for _ in range(n*(start-1)):
        rng.random()
    phases = tau*np.array([rng.random() for _ in range(n)])
    waves = np.exp(1j*tau*np.arange(16*n)[:, None]*np.arange(n)/(16*n))

    def objective(x):
        cells = waves*np.exp(1j*x)
        signal = cells.sum(axis=1)
        power = abs(signal)**2/n
        peak = power.max()
        weights = np.exp(40*(power-peak))
        slope = -2/n * (cells*(weights*signal.conj())[:, None]).imag.sum(axis=0)
        return peak + log(weights.mean())/40, slope/weights.sum()

    inverse = np.eye(n)
    value, gradient = objective(phases)
    for _ in range(iterations):
        step = -(inverse*gradient).sum(axis=1)
        step -= step.mean()  # Power cannot determine the common phase.
        for _ in range(24):
            trial, slope = objective(phases+step)
            if trial <= value + 1e-4*(step*gradient).sum() + 1e-15:
                break
            step *= .5
        else:
            raise ArithmeticError('pilot line search failed')
        # Inverse BFGS update, skipping unresolved curvature near the minimum.
        y = slope-gradient
        curvature = (step*y).sum()
        if curvature > 1e-20:
            u = (inverse*y).sum(axis=1)
            cross = np.outer(u, step)
            inverse += ((1+(u*y).sum()/curvature)*np.outer(step, step) - cross - cross.T)/curvature
        phases += step
        value, gradient = trial, slope
    return phases*(1024/tau)


def generate():
    phases = pilot(4, 71, 64)
    rounded = np.rint(phases)
    if not np.all(abs(phases-rounded) < .25):
        raise ArithmeticError('insufficient pilot rounding margin')
    return fronts(), (rounded.astype(int) % 1024).tolist()


if __name__ == '__main__':
    front, n4 = generate()
    Path(sys.argv[1]).write_text(f'FRONT = {front!r}\nN4 = {n4!r}\n', encoding='ascii')
