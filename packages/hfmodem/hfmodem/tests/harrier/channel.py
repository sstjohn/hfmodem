# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Slots of simulated band noise with signals in them, at a set S/N in 2500 Hz."""
import numpy as np


def noise(rng, seconds, rate):
    return rng.normal(size=round(seconds * rate)).astype(np.float32)


def amplitude(snr_db, rate):
    """The peak amplitude of a tone at this S/N against unit-variance noise."""
    return np.sqrt(2 * 10 ** (snr_db / 10) * 2500 / (rate / 2))


def add(slot, signal, at_s, snr_db, rate):
    """Lay `signal` into the slot from `at_s`, cut off where the slot ends."""
    start = round(at_s * rate)
    a, b = max(start, 0), min(start + len(signal), len(slot))
    slot[a:b] += amplitude(snr_db, rate) * signal[a - start:b - start]
    return slot


def faded(rng, signal, rate, spread_hz, delay_s):
    """Two equal paths that fade independently, as in Recommendation ITU-R F.1487."""
    n = len(signal)
    freqs = np.fft.fftfreq(n, 1 / rate)
    analytic = np.fft.ifft(np.fft.fft(signal) * 2 * (freqs > 0))
    out = np.zeros(n)
    for path in range(2):
        gain = rng.normal(size=n) + 1j * rng.normal(size=n)
        shaped = np.fft.ifft(np.fft.fft(gain) * np.exp(-freqs ** 2 / (spread_hz ** 2 / 2)))
        shaped /= np.sqrt(np.mean(np.abs(shaped) ** 2) * 2)
        out += (np.roll(analytic, round(path * delay_s * rate)) * shaped).real
    return out
