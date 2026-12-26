# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Mercury frame synthesis at 8 kHz."""
from functools import cached_property

import numpy as np
from scipy import fft

from .coding import code
from .frames import check
from .profile import MODES, RATE
from .sequences import (CLOSE, OPEN, bookend, gray, labels, markers, permutation,
                        phase_plan, points, positions)
from .tables import TABLES


def checked(payload, seed):
    return np.unpackbits(np.frombuffer(payload+check(payload, seed).to_bytes(2), np.uint8))


def pulse():
    x = np.arange(-40, 41)/40
    return np.divide(np.sinc(x)*np.cos(np.pi*x), 1-4*x*x, out=np.full_like(x, .5), where=abs(x) != .5)


def tones(values, length):
    step = 1500/RATE+(15.5-np.asarray(values))/length
    phase = np.repeat(step, 5*length//4)
    return np.cos(2*np.pi*phase.cumsum())


def phase_signal(mode, values):
    cover, data = phase_plan(mode)
    steps = np.ones(cover.shape, complex)
    steps[data] = points(2)[values]
    symbols = steps.cumprod(axis=0)*np.exp(-1j*np.pi/8*cover)
    t = np.arange(mode.samples)
    out = np.zeros(mode.samples)
    for c, delay in enumerate((0, 25, 55)):
        impulse = np.zeros(len(t), complex)
        impulse[40+delay:40+delay+80*(8+len(steps)):80] = np.r_[np.ones(8), symbols[:, c]]
        out += (np.convolve(impulse, pulse(), "same")*np.exp(2j*np.pi*(900+600*c)/RATE*t)).real
    return out


def ofdm(mode, cells, pilots, rotation=1):
    rows = np.empty((len(cells)//(mode.carriers*(mode.rows-1)), mode.rows, mode.carriers), complex)
    rows[:, 0] = pilots
    rows[:, 1:] = points(mode.w)[cells].reshape(rows[:, 1:].shape)
    bins = np.zeros((len(rows)*mode.rows, 65), complex)
    start = 24-mode.carriers//2
    bins[:, start:start+mode.carriers] = rotation*rows.reshape(-1, mode.carriers)
    symbols = fft.irfft(bins, axis=1)
    return np.column_stack((symbols[:, 128-mode.period:], symbols)).ravel()


# Peaks at 8 kHz. At the sound card's rate the crests between those samples stand
# up to 1.2 dB higher, and 3.1 dB in the wide OFDM forms.
NARROW_LEVEL, WIDE_LEVEL = .8, .65


def filtered(signal, low, high, limit=None):
    # A cosine shoulder keeps symbol boundaries inside the station's passband.
    n = fft.next_fast_len(len(signal)+512)
    freq = fft.rfftfreq(n, 1/RATE)
    skirt = np.minimum(freq-low, high-freq)
    gain = .5-.5*np.cos(np.pi*np.clip(skirt/48, 0, 1))

    def bandpass(x):
        return fft.irfft(fft.rfft(x, n)*gain, n)[:len(x)]

    samples = bandpass(signal)
    if limit is not None:
        # Filter just the clipping error so repeated passes preserve the shoulders.
        for _ in range(12):
            if np.max(abs(samples)) <= limit*1.005:
                break
            samples -= 1.4*bandpass(samples-np.clip(samples, -limit, limit))
    return samples


def shape(signal, low, high):
    samples = filtered(signal, low, high)
    return (samples*(NARROW_LEVEL/max(abs(samples)))).astype(np.float32)


class Waveform:
    def __init__(self, mode, tables=TABLES):
        self.mode, self.tables = mode, tables
        self.payload = mode.payload

    @cached_property
    def graph(self):
        return code(self.mode.n, self.mode.k, self.tables)

    @cached_property
    def pilots(self):
        return np.array(self.tables.get("T3")[:self.mode.carriers])

    def prepare(self):
        if self.mode.blocks:
            self.tables.get("T4")
            _ = self.pilots
        return self.graph

    def labels(self, payload, seed=0):
        m = self.mode
        if len(payload) != m.payload:
            raise ValueError(f"{m.name} needs {m.payload} payload bytes")
        bits = self.graph.encode(checked(payload, seed))
        if not m.blocks:
            symbols = labels(bits[permutation(m.n)], m.w)
            if m.w == 5:
                return ((np.argsort(gray(32))[symbols]+13*np.arange(320)) % 32).astype(np.uint8)
            return symbols
        marked, slots, order = positions(m)
        cells = np.empty(m.cells, np.uint8)
        cells[slots[order]] = labels(bits, m.w)
        cells[marked] = markers(m, self.tables)
        return cells

    def modulate(self, payload, seed=0):
        m = self.mode
        values = self.labels(payload, seed)
        if m.blocks:
            cells = np.concatenate((bookend(m), values, bookend(m, True)))
            # A common 45-degree phase reduces clipping on the wide pilot rows.
            rotation = (1+1j)/np.sqrt(2) if m.carriers >= 36 else 1
            samples = ofdm(m, cells, self.pilots, rotation)
            low, high = ((84, 2856) if m.carriers == 44 else (285, 2650)
                         if m.carriers > 9 else (1080, 1920))
            crest = {2: 2.25, 4: 2.52, 6: 2.66}[m.w]
            power = np.mean(samples**2)
            limit = crest*np.sqrt(power)
            # For coherent peaks, raise the limit in 2 dB steps to a tighter error target.
            budget = .01 if m.w == 2 else .004
            while np.mean(np.maximum(abs(samples)-limit, 0)**2) > budget*power:
                limit *= 10**.1
                budget = {2: .006, 4: .002, 6: .0005}[m.w]
            span = m.rows*m.period
            parts = np.split(samples, [span, len(samples)-span])
            out = np.concatenate([filtered(part, low, high, limit) for part in parts])
            level = WIDE_LEVEL if m.carriers > 9 else NARROW_LEVEL
            return (out*(level/np.max(abs(out)))).astype(np.float32)
        if m.w == 5:
            samples = tones(np.r_[OPEN, values, CLOSE], m.carriers)
            span = 400 if m.carriers == 512 else 1160
            return shape(samples, 1500-span, 1500+span)
        return shape(phase_signal(m, values), 450, 2550)

    def receive(self, samples, seed=0):
        from .receiver import receive
        return receive(self, samples, seed)


WAVEFORMS = {name: Waveform(mode) for name, mode in MODES.items()}
