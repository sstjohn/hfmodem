# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generated PACE voice frames with a time-varying, known-channel MMSE reference."""
import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import resample_poly

from hfmodem.caracara.pace.waveform import FRAME, FREE, RATE, cells, modulate

from .fading import channel


def reference(x, a, b, echo, sigma, phase, count):
    """Use the exact oscillator and path gains, without access to transmitted data."""
    time = np.arange(len(phase)) / RATE
    base = resample_poly(2 * x * phase.conj() * np.exp(-2j * np.pi * 1500 * time), 1, 4)
    # A 240 ms window centred on each frame. Recompute the Wiener filter every 20 ms.
    frames = 4 + np.arange(count)
    start = frames * FRAME
    windows = base[start[:, None] // 4 + np.arange(-120, 360)]
    freq = np.arange(-72, 73) * 500 / 120
    roll = np.clip((abs(freq) - 200) / 100, 0., 1.)
    pulse = np.cos(np.pi / 2 * roll)
    delay = np.exp(-2j * np.pi * (freq + 1500) * echo / RATE)
    mid = start[:, None] + np.arange(80, FRAME, 160)
    path = (a[mid, None] + b[mid, None] * delay) * pulse
    data = fft(windows)[:, None, np.arange(-72, 73)] / 4
    top = data * path.conj()
    bottom = abs(path) ** 2
    for v in (top, bottom):
        v[..., :25] += v[..., 120:]
    bins = top[..., :120] / (bottom[..., :120] + sigma ** 2 / 4)
    values = ifft(np.roll(bins, -72, axis=-1))
    j = FREE[(frames - 2) % 6].reshape(count, 14, 4).transpose(0, 2, 1)
    return values[np.arange(count)[:, None, None], j // 10, j + 30]


def over(seed, db, delay=0, spread=0, *, count=80, tune=0., drift=.05, ppm=0., lead=725):
    draw = np.random.default_rng(seed)
    values = np.exp(2j * np.pi * draw.random((count * 4, 14)))
    x = modulate(cells(values, 'W9SSJ'))
    y, phase, a, b, echo, sigma = channel(draw, x, db, delay, spread, tune, drift, lead)
    ideal = reference(y[lead:lead + len(x)], a, b, echo, sigma, phase, count)
    if ppm:
        y = np.interp(np.arange(0, len(y), 1 / (1 + ppm * 1e-6)), np.arange(len(y)), y)
    return y, ideal
