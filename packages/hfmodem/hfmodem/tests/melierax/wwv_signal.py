# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A minute of WWV or WWVH, as the station would send it, and a receiver to hear it with."""
from __future__ import annotations

import datetime as dt

import numpy as np
from scipy import signal

from hfmodem.melierax import frame, programme
from hfmodem.melierax.programme import RATE

UTC = dt.timezone.utc


def symbols(minute, dut1=-1, dst=(0, 0), leap=False):
    return frame.symbols(minute, dut1=dut1, dst=dst, leap=leap)


def audio(start: dt.datetime, seconds: float, *, station="WWV", rng=None, dut1=-1, dst=(0, 0),
          leap=False) -> np.ndarray:
    """The station's own programme from `start`, with somebody talking late in each minute."""
    rng = rng or np.random.default_rng(0)
    x = programme.audio(start, seconds, station=station, hour_hz=1500, dut1=dut1, dst=dst, leap=leap)
    t = start.second + start.microsecond / 1e6 + np.arange(len(x)) / RATE
    voice = signal.sosfilt(signal.butter(2, (120, 2400), "band", fs=RATE, output="sos"),
                           rng.normal(size=len(t)))
    voice *= np.repeat(np.abs(rng.normal(size=len(t) // (RATE // 5) + 1)), RATE // 5)[:len(t)]
    quiet = (t % 1 > 0.030) & (t % 1 < 0.990)
    return x + 0.2 * voice / voice.std() * ((t % 60 > 52.5) & (t % 60 < 59.5)) * quiet


def spread(z: np.ndarray, delay_s: float, doppler_hz: float, rng) -> np.ndarray:
    """Two equal paths fading independently, unit mean power."""
    out = np.zeros(len(z), complex)
    for lag in (0, round(delay_s * RATE)):
        n = int(len(z) / RATE * 20) + 200
        sigma = 20 / (2 * np.pi * doppler_hz / 2)
        w = signal.windows.gaussian(int(8 * sigma) | 1, sigma)
        g = signal.fftconvolve(rng.normal(size=(n + len(w), 2)) @ [1, 1j], w, "valid")[:n]
        g /= np.sqrt(np.mean(np.abs(g) ** 2) * 2)
        at = np.arange(len(z)) / RATE * 20
        gain = np.interp(at, np.arange(n), g.real) + 1j * np.interp(at, np.arange(n), g.imag)
        out[lag:] += (gain * z)[:len(z) - lag]
    return out


def receive(programme: np.ndarray, *, snr_db=None, carrier_hz: float | None = 1500.0, fade=None,
            passband=(300, 2800), ppm=0.0, rng=None, fs=48000) -> np.ndarray:
    """USB audio with the carrier at `carrier_hz`, or an AM detector's for None.

    `snr_db` is the whole signal, carrier included, over the noise in 3 kHz.
    """
    rng = rng or np.random.default_rng(1)
    z = 0.5 * (1 + programme).astype(complex)
    if fade:
        z = spread(z, *fade, rng)
    if snr_db is not None:
        sigma = np.sqrt(np.mean(np.abs(z) ** 2) / 10 ** (snr_db / 10) * RATE / 3000 / 2)
        z = z + sigma * (rng.normal(size=(len(z), 2)) @ [1, 1j])
    t = np.arange(len(z)) / RATE
    if carrier_hz is None:
        x, passband = np.abs(z), (50, 2800)
    else:
        z = signal.fftconvolve(z * np.exp(2j * np.pi * carrier_hz * t),
                               signal.firwin(401, passband[1] / 2, fs=RATE)
                               * np.exp(2j * np.pi * passband[1] / 2 * (np.arange(401) - 200) / RATE), "same")
        x = z.real
    x = signal.fftconvolve(x, signal.firwin(1201, passband, pass_zero=False, fs=RATE), "same")
    x = signal.resample_poly(x, fs // RATE, 1)
    if ppm:
        n = int(len(x) * (1 + ppm * 1e-6))
        x = np.interp(np.arange(n) / (1 + ppm * 1e-6), np.arange(len(x)), x)
    return 0.2 * x / np.sqrt(np.mean(x ** 2))
