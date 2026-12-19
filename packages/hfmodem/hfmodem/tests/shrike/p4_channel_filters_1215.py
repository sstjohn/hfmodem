# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fixed FIR resources and canonical 120-sample overlap-save partitions."""
from functools import lru_cache
import hashlib
import numpy as np
from scipy import fft, signal

RATE, TILE, TAPS = 48000, 120, 3585


@lru_cache(maxsize=1)
def coefficients():
    # Analytic positive-frequency band [0,3330] Hz, Kaiser beta=8.6.
    # A closed formula avoids a filter-design optimizer or library defaults.
    n = np.arange(TAPS, dtype=float) - (TAPS-1)/2
    low = 2*1665/RATE * np.sinc(2*1665/RATE*n) * np.kaiser(TAPS, 8.6)
    low /= np.sum(low)
    h = 2 * low * np.exp(2j*np.pi*1665/RATE*n)
    h.setflags(write=False)
    return h


@lru_cache(maxsize=1)
def filter_receipt():
    h = coefficients()
    f, response = signal.freqz(h.real, worN=262144, fs=RATE)
    def integral(lo, hi):
        grid = np.r_[lo, f[(f > lo) & (f < hi)], hi]
        power = np.interp(grid, f, abs(response)**2)
        return float(np.trapezoid(power, grid))
    band2500, band3000 = integral(250, 2750), integral(0, 3000)
    return dict(id='analytic-kaiser3585/1', sample_rate_hz=RATE, taps=TAPS,
                coefficient_sha256=hashlib.sha256(h.astype('<c16').tobytes()).hexdigest(),
                coefficient_generation='2*sinc-lowpass(1665)*kaiser(3585,8.6)*exp(j*2*pi*1665*n/Fs); DC-normalized prototype',
                signal_passband_hz=[60, 3150], analytic_stopbands_hz=[[-24000, -60], [3510, 24000]],
                group_delay_samples=1792, processing_latency_samples=TILE, padding_samples=488,
                reference_integrals_hz={'2500': band2500, '3000': band3000},
                reference_bands_hz={'2500': [250, 2750], '3000': [0, 3000]},
                noise_enbw_hz=float(RATE/2 * np.sum(h.real**2)),
                snr3000_minus_snr2500_db=float(-10*np.log10(band3000/band2500)))


class Delay:
    def __init__(self, n, dtype=float):
        self.history = np.zeros(n, dtype=dtype)

    def process(self, x):
        n = len(x)
        joined = np.concatenate((self.history, x))
        out = joined[:n].copy()
        self.history = joined[n:].copy()
        return out


class AnalyticFilter:
    """Streaming overlap-save with one TILE latency, independent of call sizes."""
    def __init__(self):
        self.history = np.zeros(TAPS-1)
        self.pending = np.empty(0)
        self.ready = np.zeros(TILE, dtype=complex)
        self.nfft = fft.next_fast_len(TAPS-1+TILE)
        self.response = fft.fft(coefficients(), self.nfft, workers=1)

    def process(self, samples):
        self.pending = np.r_[self.pending, samples]
        rendered = [self.ready]
        while len(self.pending) >= TILE:
            x, self.pending = self.pending[:TILE], self.pending[TILE:]
            window = np.r_[self.history, x]
            y = fft.ifft(fft.fft(window, self.nfft, workers=1)*self.response, workers=1)
            rendered.append(y[TAPS-1:TAPS-1+TILE])
            self.history = window[-(TAPS-1):].copy()
        ready = np.concatenate(rendered)
        out, self.ready = ready[:len(samples)].copy(), ready[len(samples):].copy()
        return out
