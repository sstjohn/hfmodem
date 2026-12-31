# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fixed-size frames at 48 ksample/s and 1500 Hz centre."""
from functools import cache

import numpy as np
from scipy import fft

from hfmodem.core.crc import crc16
from . import polar
from .format import MODES
from .grid import (CONV, MASKS, PILOTS, PUNCTURE, REVERSE, SYNC, TAIL, WALSH,
                   alphabet, anchors, bins, packing, pilots, signs, station)


def _tones(mode, data):
    data += crc16(data, "ccitt-false").to_bytes(2, "big")
    bits = CONV.encode(np.unpackbits(np.frombuffer(data, np.uint8)))
    if mode.key == "M3":
        bits = PUNCTURE.apply(bits)
    q = mode.width
    groups = np.pad(bits, (0, 128*q - len(bits))).reshape(128, q)
    values = groups[REVERSE] @ (1 << np.arange(q)[::-1])
    m = 1 << q
    return np.r_[[0, m-1]*4, m//4, 3*m//4, values ^ (values >> 1)]


def _robust(mode, coded):
    w = mode.width
    lead, sync, end = anchors(w)
    rows = np.empty((mode.rows, w), complex)
    rows[::4] = pilots(w)[:len(rows[::4])]
    data = np.arange(mode.rows) % 4 != 0
    fill = 2 * w * data.sum() - len(coded)
    pairs = np.r_[1 - 2. * coded, signs(0x43, 1, fill)].reshape(-1, 2)
    rows[data] = (pairs @ np.array([1, 1j]) / np.sqrt(2)).reshape(-1, w)
    return np.vstack((lead, sync, sync, rows, end, end))


@cache
def _masks(j):
    p, d = bins(j)
    masks = np.empty((128, 320), np.int8)
    masks[:, p], masks[:, d] = WALSH, MASKS
    return masks


def _seed(j, values):
    p, d = bins(j)
    row = np.empty(320, complex)
    row[p], row[d] = PILOTS[j], values
    candidates = _masks(j % 5) * row
    spectrum = np.zeros((128, 360), np.complex64)
    spectrum[:, 40:] = candidates * (.5 / np.sqrt(320))
    # A peak on a subgrid also occurs on the full grid. Near the
    # threshold the sequential float32 sum decides which seed wins.
    best = np.inf
    chosen = 0
    for first in range(0, 128, 16):
        group = spectrum[first:first+16]
        peaks = abs(fft.ifft(group, 1600, norm="forward")).max(axis=1)**2
        power = np.vdot(group[0], group[0]).real
        for k, peak in enumerate(peaks):
            if peak > best * power * 1.0001:
                continue
            z = np.fft.ifft(group[k], 6400, norm="forward")
            energy = z.real**2 + z.imag**2
            ratio = energy.max() / (energy.cumsum()[-1] / 6400)
            if ratio < best:
                chosen, best = first + k, ratio
                if best < 5:
                    return candidates[chosen]
    return candidates[chosen]


def _header(mode, value):
    info = bytes([int(mode.key[1:])]) + value.to_bytes(6, "little")
    return _seed(0, 1 - 2. * polar.encode(info, 256))


def symbols(mode, data, call, postamble=False):
    data = data[:mode.size].ljust(mode.size, b"\0")
    if mode.key.startswith("M"):
        return _tones(mode, data)
    coded = np.tile(polar.encode(data, mode.n)[mode.skip:], mode.copies)
    if mode.key.startswith("R"):
        return _robust(mode, coded)
    points = np.empty(mode.rows * 256, complex)
    for width, cells, bits in packing(mode.width, len(points)):
        labels = coded[bits] @ (1 << np.arange(width)[::-1])
        points[cells] = alphabet(width)[1][labels]
    rows = [signs(0x163, 1, 320), SYNC, SYNC, _header(mode, station(call))]
    rows.extend(_seed(j, row) for j, row in enumerate(points.reshape(-1, 256), 1))
    if postamble:
        rows.extend((SYNC, SYNC, _header(mode, TAIL)))
    return np.array(rows)


def _mfsk_sound(q, tones):
    freq = 48 - (1 << (q-1)) + tones
    period = np.float32(2*np.pi)
    steps = period * (freq * 31.25).astype(np.float32) / 48000
    phase = np.zeros((len(steps), 1537), np.float32)
    phase[:, 1:] = steps[:, None]
    start = 0
    for row in phase:
        row[0] = start
        np.cumsum(row, out=row)
        start = row[-1] % period
    samples = .8 * np.sin(phase[:, :-1]).ravel()
    ramp = .5 - .5*np.cos(np.arange(32)*np.pi/32)
    samples[:32] *= ramp
    samples[-32:] *= ramp[::-1]
    return samples


def _robust_sound(w, rows):
    spec = np.zeros((len(rows), 640), complex)
    spec[:, 20-w//2:20+w//2] = rows
    y = fft.ifft(spec, norm="forward").real * (.62 / np.sqrt(w))
    y = np.hstack((y[:, -320:], y)).ravel()
    y /= (1 + (y/.95)**6)**(1/6)
    lo, hi = (1050, 1950) if w == 8 else (100, 3100)
    def low(f):
        return f/24000 * np.sinc(f/24000 * np.arange(-128, 129))
    return np.convolve(y, np.hamming(257) * (low(hi)-low(lo))).clip(-.95, .95)


def _ofdm_sound(mode, rows):
    spec = np.zeros((len(rows), 6400), complex)
    spec[:, 40:360] = rows * (.5 / np.sqrt(320))
    z = fft.ifft(spec, norm="forward")
    spec = fft.fft(z / np.maximum(1, abs(z)))
    spec[:, :40] = spec[:, 360:] = 0
    y = fft.ifft(spec).real.clip(-1, 1)
    weight = .5 - .5*np.cos(np.pi * np.clip((np.arange(160)-40)/79, 0, 1))
    last = np.zeros(160)
    pieces = []
    for j, row in enumerate(y):
        if j == 0 and mode.key == "O144":
            short = row[-1920:].copy()
            short[:960] *= .5 - .5*np.cos(np.pi*np.arange(960)/960)
            pieces.append(short)
        else:
            if j not in (2, mode.rows+5):
                pieces.append(last + weight * row[-160:])
            pieces.append(row)
        last = (1-weight)*row[:160]
    return np.concatenate([*pieces, last])


def encode(key: str, data: bytes, call: str = "", *, postamble=False) -> np.ndarray:
    """One PHY frame. Pad or truncate data to the selected capacity."""
    mode = MODES[key]
    rows = symbols(mode, data, call, postamble)
    if key.startswith("M"):
        samples = _mfsk_sound(mode.width, rows)
    elif key.startswith("R"):
        samples = _robust_sound(mode.width, rows)
    else:
        samples = _ofdm_sound(mode, rows)
    return samples.astype(np.float32)
