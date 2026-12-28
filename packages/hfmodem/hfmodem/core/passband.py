# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Estimate the contiguous passband in a recording of plain band noise."""


def measure(path):
    import numpy as np
    from scipy.io import wavfile
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import welch

    rate, samples = wavfile.read(path)
    if len(samples) < rate * 2:
        raise ValueError('record at least two seconds of band noise')
    if samples.ndim == 2:
        samples = samples[:, 0]
    f, power = welch(samples.astype(float), rate, nperseg=rate // 4, average='median')
    power = gaussian_filter1d(power, 20 / f[1])
    if not np.all(np.isfinite(power)) or not power.max():
        raise ValueError('no usable noise')
    peak = power.argmax()
    edges = {}
    for drop in (3, 6):
        below = power < power[peak] * 10 ** (-drop / 10)
        left, right = np.flatnonzero(below[:peak]), np.flatnonzero(below[peak:])
        if not len(left) or not len(right):
            raise ValueError(f'noise recording does not show both -{drop} dB edges')
        edges[drop] = f[left[-1] + 1], f[peak + right[0] - 1]
    return edges
