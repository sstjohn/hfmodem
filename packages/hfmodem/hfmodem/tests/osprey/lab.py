# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Artificial channel fixtures only. No claim of on-air compatibility."""
import numpy as np
from scipy import signal

from hfmodem.osprey.modem import Waveform
from hfmodem.osprey.profile import MODES
from hfmodem.osprey.tables import Tables


def artificial_groups():
    rng = np.random.default_rng(617)
    for _ in range(2048):
        groups = [rng.choice(800, 5+(i < 9), replace=False).tolist() for i in range(16)]
        if len({(a+6*j) % 800 for row in groups for a in row for j in range(50)}) == 800:
            return groups
    raise AssertionError("incomplete synthetic parity coverage")


LAB = Tables(T1=artificial_groups)
WAVES = {n: Waveform(m, LAB) for n, m in MODES.items()}


def channel(samples, db, rng, hz=50, ppm=150, pad=371):
    t = np.arange(len(samples))/8000
    z = signal.hilbert(samples)
    path = z*(1+.23*np.sin(2*np.pi*.63*t))+.17*np.roll(z, 9)*np.exp(2j*np.pi*.31*t)
    x = (path*np.exp(2j*np.pi*hz*t)).real
    power = np.mean(x**2)
    x = signal.resample(x, round(len(x)*(1+ppm*1e-6)))
    x = np.pad(x, (pad, 150))
    return x+rng.normal(0, np.sqrt(power*4/3*10**(-db/10)), len(x))
