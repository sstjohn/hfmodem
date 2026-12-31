# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Soft decisions from 6 ksample/s complex baseband."""
from functools import cache, lru_cache

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d

from hfmodem.core.crc import crc16
from hfmodem.core.fec import viterbi_decode
from . import polar
from .format import MODES
from .grid import (CONV, MASKS, PILOTS, PUNCTURE, REVERSE, SYNC, TAIL, WALSH,
                   alphabet, bins, callsign, packing, pilots)


def mix(hz, count):
    return np.exp((-2j*np.pi/6000 * hz) * np.arange(count)).astype(np.complex64)


def quality(total, noise, bandwidth):
    ratio = (total / max(float(noise), 1e-20) - 1) * bandwidth/3000
    return float(10*np.log10(max(1e-6, ratio)))


def _decode(mode, soft):
    values = np.zeros(mode.n)
    values[mode.skip:] = soft.reshape(mode.copies, -1).sum(axis=0)
    if not values.any():
        return None
    if mode.key.startswith("O"):
        return polar.decode(values, mode.size, allow_zero=True)
    result = polar.decode(values, mode.size)
    if result is None and mode.copies == 2:
        return polar.decode(soft[mode.n:], mode.size)
    return result


def _spectra(x, hz, n, step, rows, width):
    y = x * mix(hz, len(x))
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::step][:rows]
    return fft.fft(frames)[:, np.arange(-width//2, width//2)]


def robust(x, hz, mode):
    w = mode.width
    grid = _spectra(x, hz, 80, 120, mode.rows, w)
    pilot = grid[::4] * pilots(w)[:len(grid[::4])]
    # Pilot spacing resolves the residual offset within +/-6.25 Hz.
    slope = np.angle(np.vdot(pilot[:-1], pilot[1:]))
    grid *= np.exp(-.25j * slope * np.arange(len(grid)))[:, None]
    pilot = grid[::4] * pilots(w)[:len(grid[::4])]
    power = np.mean(abs(grid)**2)
    noise = .5 * np.mean(abs(np.diff(pilot, axis=0))**2)
    snr = quality(power, noise, w*75)
    if noise > .93 * power:
        return None, snr
    # Select averaging time from the coherent part of the pilot sequence.
    steady = np.mean(abs(pilot.mean(axis=0))**2) > .48 * max(power-noise, 0)
    if steady:
        channel = gaussian_filter1d(pilot, 3, axis=0, mode="nearest")
    else:
        channel = gaussian_filter1d(pilot, .9, axis=0, mode="nearest")
    # A short delay spread occupies only a few Fourier coefficients.
    delay = fft.ifft(channel, axis=1)
    energy = np.mean(abs(delay)**2, axis=0)
    floor = np.median(energy)
    delay *= np.maximum(0, 1 - 1.6*floor/np.maximum(energy, 1e-20))
    channel = fft.fft(delay, axis=1)
    idx = np.flatnonzero(np.arange(mode.rows) % 4)
    i, f = np.divmod(idx, 4)
    h = channel[i] + (channel[np.minimum(i+1, len(channel)-1)] - channel[i]) * (f[:, None]*.25)
    points = grid[idx] * h.conj()
    soft = np.stack((points.real, points.imag), axis=-1).ravel()
    return _decode(mode, soft[:mode.n * mode.copies - mode.skip]), snr


_CARRIERS = np.arange(-160, 160)
_DELAYS = np.arange(-5, 35, .125)
_BASIS = np.exp((-2j*np.pi/800) * np.outer(_CARRIERS, _DELAYS))


def _paths(sync):
    """Fit resolvable paths to both sync symbols, allowing a fading null in either."""
    residual = sync.T
    paths = []
    for _ in range(5):
        delay = fft.ifft(residual, n=6400, axis=0, norm="forward")
        power = (abs(delay[np.arange(-40, 280)])**2).sum(axis=1)
        for path in paths:
            power[max(0, path-15):path+16] = 0
        k = int(power.argmax())
        if paths and power[k] < 10*np.sum(abs(residual)**2):
            break
        paths.append(k)
        basis = _BASIS[:, paths]
        residual = sync.T - basis @ np.linalg.lstsq(basis, sync.T, rcond=None)[0]
    return tuple(paths)


@lru_cache(128)
def _fit(paths, j):
    p, _ = bins(j)
    basis = _BASIS[:, paths]
    return np.linalg.pinv(basis[p]), basis


def _row(grid, paths, prior, j):
    p, d = bins(j)
    obs = grid[p]*PILOTS[j]
    fit, basis = _fit(paths, j%5)
    # Projection onto the measured delay spread distinguishes seed words
    # even when a path has faded since the preceding row.
    gains = (fit * obs) @ WALSH[:64].T
    score = (abs(gains)**2).sum(axis=0)
    correlation = (prior.conj() @ gains).real
    k = np.argmax(score + abs(correlation))
    seed = k if correlation[k] >= 0 else k+64
    h = gains[:, k] if seed == k else -gains[:, k]
    channel = basis @ h
    noise = np.mean(abs(obs*WALSH[seed]-channel[p])**2)
    return grid[d]*MASKS[seed], channel[d], h, noise


def metadata(x, hz):
    sync = _spectra(x, hz, 800, 800, 2, 320) * SYNC
    delta = np.angle(np.vdot(*sync)) * (7.5/(2*np.pi))
    hz += delta
    sync = _spectra(x, hz, 800, 800, 2, 320) * SYNC
    y = x[:2420] * mix(hz, 2420)
    grid = fft.fft(y[1620:2420])[_CARRIERS]
    paths = _paths(sync)
    previous = np.linalg.lstsq(_BASIS[:, paths], sync[1], rcond=None)[0]
    data, channel, h, noise = _row(grid, paths, previous, 0)
    header = polar.decode((data*channel.conj()).real, 7)
    if header:
        mode = MODES.get(f"O{header[0]}")
        value = int.from_bytes(header[1:], "little")
        if mode and (value == TAIL or 0 < value < 40**9):
            return mode, None if value == TAIL else callsign(value), hz, (paths, h)
    return None


def _metrics(y, gain, width):
    if width <= 2:
        z = y * gain.conj()
        if width == 1:
            return z.real
        return np.stack((z.real, z.imag), axis=-1).ravel()
    out = np.empty(y.size // 11 * 32 if width == 3 else y.size * width)
    for w, cells, bits in packing(width, y.size):
        labels, points = alphabet(w)
        error = abs(y[cells, None] - gain[cells, None]*points)**2
        for j, bit in enumerate(labels.T):
            out[bits[:, j]] = error[:, bit == 1].min(axis=1) - error[:, bit == 0].min(axis=1)
    return out


def ofdm(x, hz, mode, prior):
    rows = _spectra(x, hz, 800, 820, mode.rows, 320)
    # The first sample of this slice is 2440 samples after sync A.
    rows *= np.exp(-2j*np.pi*hz*2440/6000)
    y = np.empty((mode.rows, 256), complex)
    gains = np.empty_like(y)
    paths, previous = prior
    noise = 0.
    for i, row in enumerate(rows):
        y[i], gains[i], previous, error = _row(row, paths, previous, i+1)
        noise += error
    soft = _metrics(y.ravel(), gains.ravel(), mode.width)
    return _decode(mode, soft), quality(np.mean(abs(y)**2), noise/len(y), 2400)


@cache
def _gray(q):
    values = np.arange(1 << q)
    return values ^ (values >> 1), (values[:, None] >> np.arange(q)[::-1] & 1).T


def mfsk(x, hz, q):
    m = 1 << q
    energy = abs(_spectra(x, hz, 192, 192, 128, m))**2
    high = energy.max(axis=1)
    noise = (energy.sum(axis=1)-high).mean() / (m-1)
    snr = quality(high.mean(), noise, 31.25)
    if high.mean() < noise * (3.8 if q == 3 else 5.0):
        return None
    gray, labels = _gray(q)
    energy = energy[REVERSE][:, gray]
    alpha = max(0., 1/max(noise, 1e-20) - 1/max(high.mean(), 1e-20))
    prob = np.exp(energy * min(alpha, 60/max(high.max(), 1e-20)))
    soft = np.stack([np.log(prob[:, b == 0].sum(axis=1) / prob[:, b == 1].sum(axis=1))
                     for b in labels], axis=1).ravel()
    decoded = _viterbi(q, soft)
    if decoded is None:
        soft = []
        for b in labels:
            low = energy[:, b == 0].max(axis=1)
            high = energy[:, b == 1].max(axis=1)
            soft.append((low-high)/(low+high+1e-20))
        decoded = _viterbi(q, np.stack(soft, axis=1).ravel())
    if decoded:
        return *decoded, snr
    return None


def _viterbi(q, soft):
    for key in (("M2", "M3") if q == 5 else (f"M{q-3}",)):
        mode = MODES[key]
        pairs = (mode.size+2)*8 + 6
        llr = PUNCTURE.depuncture(soft[:638], pairs) if key == "M3" else soft[:2*pairs]
        bits = viterbi_decode(llr, CONV, pinned=True)
        data = np.packbits(bits).tobytes()
        if crc16(data, "ccitt-false") == 0:
            coded = CONV.encode(bits)
            if key == "M3":
                coded = PUNCTURE.apply(coded)
            if np.mean((soft[:len(coded)] < 0) != coded) <= .2:
                return mode, data[:-2]
    return None
