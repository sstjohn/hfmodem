# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Delay and frequency search, pilot tracking and single-carrier equalisation."""
from functools import cache
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, ndimage, signal

from .format import GEARS
from .wave import BAUD, UW, points, preamble, pulse, train, unique

RATE = 9600
WINDOW = 512
STEP = 224


def _peak(y, x):
    a, b, c = y[x-1], y[x], y[x+1]
    return .5 * (c-a) / max(2*b-a-c, 1e-20)


@cache
def _reference(narrow, length=256, size=1024):
    # Two samples per symbol, with the pulse centre at zero.
    z = signal.upfirdn(pulse(narrow, 2), preamble(narrow)[:length], up=2)
    return fft.fftshift(fft.fft(np.roll(np.pad(z, (0, size-len(z))), -24))).conj().astype('c8')


def narrow_prefix(x, hz):
    """Look for the first 80 symbols within 150 Hz of the linked carrier."""
    centre = round(hz * len(x) / RATE)
    band = fft.fft(x.astype('f4'))[np.arange(centre-176, centre+176) % len(x)]
    energy = np.vdot(band, band).real
    if energy < 1e-12:
        return False
    trials = sliding_window_view(band, 256) * _reference(True, 80, 256)
    peaks = fft.ifft(trials, overwrite_x=True)[:, 8:80]
    return abs(peaks).max()**2 > .14 * 80 * energy / 256


def search(x, narrow, centres):
    """Share the spectrum and overlapping frequency trials across tuning windows."""
    step = BAUD[narrow] / WINDOW
    span = int(np.ceil(250 / step)) + 2
    spectrum = fft.fft(x.astype('f4'))
    if not spectrum.any():
        return
    stop = 0
    previous = None
    for hz in centres:
        centre = round(hz / step)
        first, last = centre - span, centre + span + 1
        overlap = max(0, stop - first) if previous is not None and stop < last else 0
        bank = spectrum[np.arange(first+overlap-512, last+511) % len(x)]
        filtered = sliding_window_view(bank, 1024) * _reference(narrow)
        corr = fft.ifft(filtered, overwrite_x=True)[:, :513]
        if overlap:
            corr = np.vstack((previous[-overlap:], corr))
        previous, stop = corr, last
        match = _match(spectrum, centre, span, step, narrow, corr)
        if match:
            yield match


def _match(spectrum, centre, span, step, narrow, corr):
    # Normalize each delay by the power in the entire tuning window.
    reach = span + 300
    band = spectrum[np.arange(centre-reach, centre+reach) % len(spectrum)]
    y = fft.ifft(band, 2048)
    power = np.cumsum(np.r_[0., abs(y)**2], dtype=float)
    energy = power[1024::2] - power[:-1024:2]
    if energy.max() < 1e-15:
        return None
    # A correlation above threshold must clear it in at least one
    # quadrature at half power. Avoid the complex magnitudes on noise.
    parts = corr.view('f4')
    floor = .084 * 256 * max(energy.min(), energy.max() * .01)
    if max(parts.max(), -parts.min()) ** 2 < floor:
        return None
    corr = abs(corr)
    norm = np.maximum(energy, energy.max() * .01)
    scores = corr.max(axis=0)**2 / (512 * norm)
    at = int(np.argmax(scores[1:-1])) + 1
    if scores[at] < .085:
        return None
    row = int(corr[:, at].argmax())
    if row == 0 or row == 2*span:
        return None
    freq = (centre - span + row + _peak(corr[:, at], row)) * step
    offset = (at + _peak(corr[row], at)) * RATE / (2*BAUD[narrow])
    # A peak on the last delay bin can lie on the rising edge of
    # a later preamble. Its parabola may point outside the window.
    if offset > (WINDOW - 256 + 12) * RATE / BAUD[narrow]:
        return None
    return offset, freq


class BlockSet(NamedTuple):
    soft: np.ndarray
    snr: float
    evm: float
    clock: float


def _matched(x, narrow, hz):
    sps = RATE // BAUD[narrow]
    mixed = x * np.exp((-2j*np.pi*hz/RATE)*np.arange(len(x)))
    return signal.upfirdn(pulse(narrow, sps), mixed, down=sps//4)[48:]


def refine(x, offset, narrow, hz):
    """Remove residual Doppler from the phase change across the preamble."""
    scale = RATE / (4*BAUD[narrow])
    y = _matched(x, narrow, hz)
    at = round(offset / scale)
    corr = abs(sliding_window_view(y[at-3:at+1024+3], 1021)[:, ::4] @ preamble(narrow).conj())
    j = int(corr[1:-1].argmax()) + 1
    at += j - 3
    z = (y[at:at+1024:4] * preamble(narrow).conj()).reshape(4, 64).sum(1)
    phase = np.angle(np.vdot(z[:2], z[2:]))
    return (at + _peak(corr, j)) * scale, hz + phase * BAUD[narrow] / (256*np.pi)


def _sample(y, at):
    # Cubic interpolation on a four-sample grid.
    i = np.floor(at).astype(int)
    f = at - i
    a, b, c, d = (y[i + j] for j in (-1, 0, 1, 2))
    return b + f/6 * ((c-a)*3 + (f*f-1)*(3*b-3*c+d-a) + 3*f*(a-2*b+c))


def _timing(y, at, pilots, narrow):
    """Fit a common sample clock to all UWs, even when individual echoes trade places."""
    uw = unique(narrow)
    span = int(np.ceil(pilots[-1] * .00048)) + 5
    offsets = np.arange(-span, span+1)
    centre = np.rint(at + 4*pilots).astype(int)
    obs = y[centre[:, None, None] + offsets[None, :, None] + 4*np.arange(len(uw))]
    energy = abs(obs @ uw.conj())**2
    # Score straight tracks by their integrated correlation energy.
    rates = np.linspace(-.00012, .00012, 2*span+1)
    track = np.rint(4*rates[:, None]*pilots + at - round(at)).astype(int) + span
    rows = np.arange(len(pilots))
    scores = np.array([energy[rows, track + delta].sum(1) for delta in range(-2, 3)])
    bias, winner = np.unravel_index(scores.argmax(), scores.shape)
    peak = track[winner] + bias - 2
    a, b, c = [energy[rows, peak+j] for j in (-1, 0, 1)]
    delta = np.clip(.5 * (c-a) / np.maximum(2*b-a-c, 1e-20), -1, 1)
    times = centre + peak - span + delta - 4*pilots
    slope, intercept = np.polyfit(np.r_[0, pilots], np.r_[at, times], 1, w=np.sqrt(np.r_[4*b.mean(), b] + 1e-20))
    return intercept, float(np.clip(slope/4, -.00012, .00012))


@cache
def _model(narrow):
    radius = 2 if narrow else 6
    uw = unique(narrow)
    delay = np.arange(-radius, radius+1)
    # In the interior of a UW all symbols driving these taps are known.
    a = np.stack([np.roll(uw, i)[radius:-radius] for i in delay])
    return delay, a, np.linalg.pinv(a)


def _drift(z, narrow, pilots):
    """Unwrap successive frequency estimates before a block spans half a cycle."""
    uw = unique(narrow)
    gains = z[:, :len(uw)] @ uw.conj()
    steps = gains[1:] * gains[:-1].conj()
    width = pilots[1] - pilots[0]
    mid = pilots[:-1] + (width + len(uw) - 1) / 2
    turns = np.unwrap(np.angle(steps))
    slope, offset = np.polyfit(mid, turns, 1, w=abs(steps)+1e-15)
    # Resolve whole cycles per block using the carrier at preamble centre.
    offset -= 2*np.pi * round((offset + 128*slope)/(2*np.pi))
    error = steps * np.exp(-1j*(slope*mid + offset))
    if error.real.sum() < .87*abs(steps).sum() or abs(offset + 128*slope) > 1.2:
        return
    t = pilots[:, None] + np.arange(z.shape[1])
    z *= np.exp((-1j/width)*t*(offset + .5*slope*t))


def _equalize(z, narrow):
    """The half words on either end of a block make its convolution circular."""
    delay, model, inverse = _model(narrow)
    r = len(delay) // 2
    half = UW[narrow] // 2
    width = z.shape[1] - 2*half
    pilots = z[:, r:2*half-r]
    taps = pilots @ inverse
    residual = pilots - taps @ model
    noise = max(1e-15, np.sum(abs(residual)**2) / (len(z)*(pilots.shape[1] - len(delay))))
    # Smooth neighbouring channel estimates in a common phase reference.
    turns = np.angle((taps[1:] * taps[:-1].conj()).sum(1))
    phase = np.r_[0., turns.cumsum()]
    aligned = taps * np.exp(-1j*phase[:, None])
    strong = np.mean(abs(aligned)**2) * len(delay) > 30*noise
    smooth = ndimage.gaussian_filter1d(aligned, .55 if strong else 1.1, axis=0, mode='nearest')
    power = np.mean(abs(smooth)**2, axis=0)
    gain = np.maximum(0., 1 - 1.6*noise / (pilots.shape[1]*np.maximum(power, 1e-20)))
    gain[r] = 1.
    h = .5*(smooth[1:] + smooth[:-1]) * gain
    response = np.zeros((len(h), width), complex)
    response[:, delay] = h
    response = fft.fft(response)
    weight = abs(response)**2 / (abs(response)**2 + noise)
    scale = weight.mean(1).clip(1e-5, .99999)
    mmse = response.conj() / (abs(response)**2 + noise)
    block = z[:-1, half:half+width]
    fraction = (np.arange(width) + .5) / width
    angle = phase[:-1, None] + turns[:, None] * fraction
    observed = block * np.exp(-1j*angle)
    estimate = fft.fft(observed) * mmse
    if strong:
        # Subtract the variation within the block, using the first pass
        # as a soft estimate of the transmitted symbols.
        change = np.zeros_like(response)
        change[:, delay] = np.diff(smooth, axis=0) * gain
        observed -= (fraction - .5) * fft.ifft(estimate * fft.fft(change))
        estimate = fft.fft(observed) * mmse
    corrected = fft.ifft(estimate) / scale[:, None]
    snr = max(1e-6, float(np.mean(abs(response)**2) / noise))
    return corrected[:, half:-half], scale / (1-scale), 10*np.log10(snr)


@cache
def _groups(bits):
    labels = np.arange(1 << bits)
    return [(labels[labels & mask == 0], labels[labels & mask != 0])
            for mask in 1 << np.arange(bits)[::-1]]


def _demap(data, precision, bits):
    if bits == 1:
        data[:, 1::2] *= -1j
    symbols = data.ravel()
    distance = abs(symbols[:, None] - points(bits))**2
    soft = np.stack([distance[:, one].min(1) - distance[:, zero].min(1)
                     for zero, one in _groups(bits)], axis=1)
    evm = 10*np.log10(max(1e-10, distance.min(1).mean()))
    return (soft.reshape(len(data), -1) * precision[:, None]).ravel(), evm


def demodulate(x, offset, narrow, hz, first, data, blocks, bits):
    """First is the symbol index of the UW just before the run of data blocks."""
    y = _matched(x, narrow, hz)
    size = data + UW[narrow]
    pilots = first + size*np.arange(blocks+1)
    at = offset * (4*BAUD[narrow]/RATE)
    y = np.pad(y, (0, 128))
    at, clock = _timing(y, at, pilots, narrow)
    positions = pilots[:, None] + np.arange(size + UW[narrow])
    z = _sample(np.pad(y, (0, 4*size)), at + positions * (4*(1+clock)))
    if blocks >= 8:
        _drift(z, narrow, pilots)
    equal, precision, snr = _equalize(z, narrow)
    soft, evm = _demap(equal, precision, bits)
    return BlockSet(soft, float(snr), float(evm), clock)


def _paths(z, header, radius, count):
    """Learn the delay profiles of the dominant paths from the decoded header."""
    model = sliding_window_view(header, 2*radius+1)[:, ::-1]
    starts = np.arange(len(model)-count, -1, -count)[::-1]
    index = starts[:, None] + np.arange(count)
    a = model[index]
    b = z[index+radius, None]
    ah = a.conj().transpose(0, 2, 1)
    taps = np.linalg.solve(ah @ a, ah @ b)
    residual = b - a @ taps
    noise = max(1e-12, np.sum(abs(residual)**2) / (len(starts)*(count-2*radius-1)))
    # A slowly fading channel may have only one distinguishable profile.
    # Keep a second only above the noise in the fitted taps.
    _, singular, vectors = np.linalg.svd(taps[:, :, 0], full_matrices=False)
    rank = 2 if singular[1]**2 > 3*noise*(len(starts)+2*radius)/count else 1
    return vectors[:rank], noise


def retry(x, offset, hz, head, clock):
    """Track the paths separately through a fade between unique words."""
    g = GEARS[head.gear]
    narrow = g.narrow
    uw = unique(narrow)
    width = g.data + len(uw)
    header = train(head, narrow)
    first = len(header) - len(uw)
    y = _matched(x, narrow, hz)
    at = offset * 4*BAUD[narrow]/RATE
    times = at + 4*(1+clock)*np.arange(len(header) + head.blocks*width)
    z = _sample(np.pad(y, (0, 128)), times)
    radius = 4 if narrow else 10
    basis, noise = _paths(z, header, radius, 40 if narrow else 100)

    # The interior of a UW suffices to fit the gains, even when there
    # are too few known symbols to fit the full delay spread afresh.
    pilots = first + width*np.arange(head.blocks+1)
    model = sliding_window_view(uw, 2*radius+1)[:, ::-1] @ basis.T
    obs = z[pilots[:, None] + np.arange(radius, len(uw)-radius)]
    gains = obs @ np.linalg.pinv(model.T)
    taps = gains @ basis
    half = len(uw)//2
    index = pilots[:-1, None] + half + np.arange(width)
    fraction = np.arange(width) / width
    delay = np.arange(-radius, radius+1)
    mean = taps[:-1] + fraction.mean() * np.diff(taps, axis=0)
    response = np.zeros((head.blocks, width), complex)
    response[:, delay] = mean
    response = fft.fft(response)
    mmse = response.conj() / (abs(response)**2 + noise)
    scale = (response*mmse).real.mean(1).clip(1e-5, .99999)
    block = z[index]
    estimate = fft.ifft(fft.fft(block) * mmse)
    change = np.zeros_like(response)
    change[:, delay] = np.diff(taps, axis=0)
    change = fft.fft(change)
    for _ in range(2):
        estimate[:, :half] = uw[half:]
        estimate[:, -half:] = uw[:half]
        variation = (fraction - fraction.mean()) * fft.ifft(fft.fft(estimate) * change)
        estimate = fft.ifft(fft.fft(block-variation) * mmse)
    soft, _ = _demap(estimate[:, half:-half] / scale[:, None], scale/(1-scale), g.bits)
    return soft
