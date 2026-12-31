# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Parallel searches in complex baseband. All offsets here count 6 kHz samples."""
from functools import cache

import numpy as np
from scipy import fft, signal

from .demod import mix
from .grid import SYNC, anchors, pilots

STEP = 1200
TAPS = signal.firwin(193, 1500, fs=48000).astype(np.float32)
DELAY = (len(TAPS)-1)//16


class Baseband:
    def __init__(self):
        self.tail = np.zeros(len(TAPS)-1, np.complex64)
        self.count = 0

    def push(self, samples):
        start = self.count % 32
        self.count += len(samples)
        carrier = np.exp(-2j*np.pi/32*np.arange(32)).astype(np.complex64)
        x = samples * np.tile(carrier, (len(samples)+start+31)//32)[start:start+len(samples)]
        x = np.concatenate((self.tail, x))
        self.tail = x[-(len(TAPS)-1):]
        skip = -start % 8
        return signal.upfirdn(TAPS, x[skip:], down=8)[24:24+max(0, (len(samples)-skip+7)//8)]


def _time(row, n):
    bins = np.zeros(n, complex)
    bins[np.arange(-len(row)//2, len(row)//2)] = row
    return fft.ifft(bins, norm="ortho")


@cache
def _bank(kind):
    if kind == "O":
        ref = np.tile(_time(SYNC, 800), 2)
        offsets = np.arange(-54, 55, 2)
    else:
        lead, sync, _ = anchors(kind)
        ref = np.concatenate([np.resize(np.roll(_time(row, 80), 40), 120)
                              for row in (lead, sync, sync, pilots(kind)[0])])
        offsets = np.arange(-56, 57, 8)
    # One complex sample per 3 kHz bandwidth suffices for coarse delay.
    ref = ref[::2].astype(np.complex64)
    ref /= np.linalg.norm(ref)
    bank = ref * mix(-offsets[:, None]*2, len(ref))
    size = fft.next_fast_len(STEP//2 + len(ref))
    return fft.fft(bank, size).conj(), offsets


def matched(x, kind):
    bank, offsets = _bank(kind)
    y = x[::2]
    n = len(y)-STEP//2+1
    power = np.concatenate(([0.], np.cumsum(abs(y)**2, dtype=float)))
    norm = (power[n:]-power[:-n]) / n
    corr = fft.ifft(bank * fft.fft(y, bank.shape[1]))[:, :len(norm)]
    # FFT roundoff leaks into the silent windows ahead of a burst.
    score = abs(corr)**2 / np.maximum(norm, max(norm.max()*1e-7, 1e-20))
    i, k = np.unravel_index(score.argmax(), score.shape)
    if score[i, k] < (22 if kind == "O" else 17):
        return None
    # Interpolate the ambiguity peak in both dimensions.
    def refine(line, j):
        if j == 0 or j+1 == len(line):
            return 0.
        a, b, c = line[j-1:j+2]
        return .5*(c-a)/max(2*b-a-c, 1e-20)
    hz = offsets[i] + refine(score[:, k], i)*(offsets[1]-offsets[0])
    timing = 2*k + round(2*refine(score[i], k))
    return timing, hz, score[i, k]


def tones(x):
    windows = np.lib.stride_tricks.sliding_window_view(x, 192)[::48]
    spectra = abs(fft.fft(windows, 384))**2
    norm = spectra.mean(axis=1)
    peaks = []
    for q in (3, 4, 5):
        m = 1 << q
        pattern = np.array([0, m-1]*4 + [m//4, 3*m//4]) - m//2
        freq = 2*pattern[:, None] + np.arange(-4, 5)
        times = np.arange(STEP//48)[:, None] + 4*np.arange(10)
        energy = spectra[times[..., None], freq]
        score = energy.sum(axis=1) / np.maximum(norm[times].mean(axis=1)[:, None], 1e-20)
        i, j = np.unravel_index(score.argmax(), score.shape)
        if score[i, j] < 52:
            continue
        # A deep selective fade can hide either extreme. A constant tone
        # also lights the opposite intervals and supplies no contrast.
        expected = energy[i, :8, j].sum()
        wrong = spectra[times[i, :8], freq[:8, j][np.arange(8) ^ 1]].sum()
        if expected < 2*wrong:
            continue
        peaks.append((q, i*48, (j-4)*15.625))
    return peaks


def refine_tones(x, q, offset, hz):
    m = 1 << q
    pattern = np.array([0, m-1]*4 + [m//4, 3*m//4]) - m//2
    times = np.arange(max(0, offset-48), min(len(x)-1920, offset+48)+1, 8)
    freq = pattern[:, None]*31.25 + hz + np.arange(-3, 4)*3.125
    carriers = mix(freq[..., None], 192)
    windows = np.lib.stride_tricks.sliding_window_view(x, 192)[times[:, None]+192*np.arange(10)]
    score = (abs(np.einsum('atn,tfn->atf', windows, carriers))**2).sum(axis=1)
    i, j = np.unravel_index(score.argmax(), score.shape)
    return times[i], hz+(j-3)*3.125
