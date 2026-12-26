# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Measure the Data2G pilots and rank-labelled constellations at 8 kHz."""
from hashlib import md5, sha256
import json
from pathlib import Path
import sys

import numpy as np

from .codec import encode
from .framing import Header, bins, ofdm, pilots, rotate
from .modes import MODES, labels, points
from .tables import RECORDINGS

BURSTS = {
    'set-a': (23, 24), 'set-b': (25, 24), 'set-c': (27, 24),
    'set-d': (28, 24), 'set-e': (29, 64),
    'set-d-500': (38, 1), 'set-e-500': (39, 2),
}


def block_crc(block):
    crc = 0
    for byte in block:
        crc ^= byte << 8
        for _ in range(8):
            crc = (crc << 1) ^ (0x18005 if crc & 0x8000 else 0)
    return crc


def samples(raw, length):
    # Mono FLAC, 1504-sample verbatim blocks. Nine low bits omitted after the preamble.
    header = bytes.fromhex('664c6143 80000022 05e005e0 000000000000 01f400f0')
    if not raw.startswith(header + length.to_bytes(4, 'big')):
        raise ValueError(f'expected an 8 kHz FLAC recording of {length} samples')
    pcm = np.empty(length, '<i2')
    offset = 42
    for i, start in enumerate(range(0, length, 1504)):
        n = min(length-start, 1504)
        full = i == 0 or length == 2464
        size = 11 + (2*n if full else 2 + 7*n//8)
        frame = raw[offset:offset+size]
        prefix = bytes.fromhex('fff87408') + bytes([i]) + (n-1).to_bytes(2, 'big')
        if (len(frame) != size or not frame.startswith(prefix) or block_crc(frame)
                or frame[8] != (2 if full else 3)):
            raise ValueError(f'damaged FLAC frame {i}')
        if full:
            pcm[start:start+n] = np.frombuffer(frame[9:-2], '>i2')
        else:
            # Wasted-bit count ends at the high bit of byte 10, then seven pad bits at the end.
            bits = np.unpackbits(np.frombuffer(frame[10:-2], 'B'))[1:-7].reshape(n, 7)
            pcm[start:start+n] = (bits @ np.array([64, 32, 16, 8, 4, 2, 1])) << 9
        offset += size
    if offset != len(raw) or md5(pcm, usedforsecurity=False).digest() != raw[26:42]:
        raise ValueError('damaged FLAC samples')
    return pcm / 32768.


def read(folder, name, length):
    path = folder / (name + '.flac')
    try:
        return samples(path.read_bytes(), length)
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path.name}: {exc}') from exc


def cells(mode, name, count):
    words = []
    for i in range(count):
        payload = b''.join(sha256(f'Data2G {name} {i} {j}'.encode()).digest()
                           for j in range((mode.size+31)//32))
        words.append(encode(mode, payload[:mode.size], position=i))
    indices = labels(np.array(words), mode.q).reshape(count, -1)
    return rotate(indices.T.ravel(), count, mode.carriers)


def preamble(x, band):
    repeats = x[384:1344].reshape(6, 160)
    tones = np.fft.rfft(repeats.mean(axis=0))[bins(band)]
    if not np.all(abs(tones) > 0):
        raise ValueError(f'{band}: missing preamble carriers')
    return np.angle(tones) * (512/np.pi)


def fit_1200(x):
    mode = MODES[18]
    header = Header(mode, 1).symbols()
    mask = pilots(1200, mode.frames)
    data = points(mode.alphabet)[cells(mode, 'pilot-1200', 1)]
    t = np.arange(-100, 101)

    def lowpass(f):
        return f/4000 * np.sinc(t*f/4000)

    def residual(p):
        pilot = np.exp(2j*np.pi*p[:24]/1024)
        frames = np.broadcast_to(pilot, mask.shape).copy()
        frames[~mask] = data
        wave = np.r_[np.zeros(160), ofdm(pilot, True), ofdm(np.vstack((header, pilot, frames[:3])))]
        limit, low, high = p[24:27]
        h = (lowpass(high)-lowpass(low))*np.hamming(201)
        h /= h @ np.cos(np.pi*(low+high)*t/8000)
        for k in p[27:]:
            spectrum = np.fft.fft(wave, 4096)
            spectrum[1:2048] *= 2
            spectrum[2049:] = 0
            envelope = abs(np.fft.ifft(spectrum)[:len(wave)])
            wave = np.convolve(wave*(limit/np.maximum(limit, envelope))**k, h, 'same')
        y = wave[:len(x)]
        return y*((y @ x)/(y @ y)) - x

    p = np.r_[preamble(x, 1200), 1.05*np.sqrt(24), 875, 2175, 1., 1.4, 1.8]
    for _ in range(6):
        err = residual(p)
        jac = np.array([(residual(p+step)-err)/1e-5 for step in np.eye(len(p))*1e-5])
        p -= np.linalg.lstsq(jac.T, err, rcond=None)[0]
    if not np.linalg.norm(residual(p)) < 10**(-70/20)*np.linalg.norm(x):
        raise ValueError('pilot-1200: limiter fit failed')
    return p[:24]


def whole(name, phases, tolerance=.1):
    rounded = np.rint(phases)
    if not np.all(abs(phases-rounded) <= tolerance):
        raise ValueError(f'{name}: pilot more than {tolerance} step from an integer')
    return rounded.astype(int) % 1024


def observations(x, name, mode, count, phases):
    c = mode.carriers
    mask = pilots(mode.band, count*mode.frames)
    start = 1504 + 192*(12 if c == 10 else 5)
    symbols = x[start:].reshape(-1, 192)
    if c > 10:
        symbols = np.delete(symbols, np.s_[12:18], axis=0)
    y = np.fft.rfft(symbols[:, 32:])[:, bins(mode.band)]/80
    gain = (y*mask).sum(axis=0) / mask.sum(axis=0) / np.exp(2j*np.pi*phases/1024)
    carrier = np.nonzero(~mask)[1]
    raw = y[~mask]
    index = cells(mode, name, count)
    if not np.all(abs(gain) > 0):
        raise ValueError(f'{name}: missing data pilots')
    return raw, carrier, index, gain


def measure_points(name, mode, observations):
    raw, carrier, index, gain = observations
    size = 1 << mode.q
    counts = np.bincount(index, minlength=size)
    if counts.min() < 40:
        raise ValueError(f'{name}: point {counts.argmin()} has fewer than 40 cells')

    def sums(groups, values):
        return np.bincount(groups, values.real) + 1j*np.bincount(groups, values.imag)

    result = sums(index, raw/gain[carrier])/counts
    for _ in range(4):
        sent = result[index]
        gain = sums(carrier, raw*sent.conj()) / np.bincount(carrier, abs(sent)**2)
        equalized = raw/gain[carrier]
        result = sums(index, equalized)/counts
    check_frames(name, mode, equalized-result[index])
    return result / np.sqrt(np.mean(abs(result)**2))


def check_frames(name, mode, errors):
    spread = np.mean(abs(errors).reshape(-1, 5*mode.carriers)**2, axis=1)
    if not np.all(spread < .2**2):
        raise ValueError(f'{name}: unreadable data frame {np.argmax(spread)}')


def recover(folder, *, reader=read, decimals=4):
    x = reader(folder, 'pilot-1200', 2464)
    phases = {'1200': whole('pilot-1200', fit_1200(x), .05).tolist()}
    sets = {}
    for name, (rec, count) in BURSTS.items():
        mode = MODES[rec]
        x = reader(folder, name, mode.samples(count, controls=0)-2560-352)
        p = whole(name, preamble(x, mode.band))
        if phases.setdefault(str(mode.band), p.tolist()) != p.tolist():
            raise ValueError(f'{name}: inconsistent pilots')
        obs = observations(x, name, mode, count, p)
        if mode.band == 2400:
            z = measure_points(name, mode, obs)
            sets[mode.alphabet] = np.column_stack((z.real, z.imag)).round(decimals).tolist()
        else:
            raw, carrier, index, gain = obs
            xy = np.asarray(sets[mode.alphabet])
            check_frames(name, mode, raw/gain[carrier] - (xy[:, 0]+1j*xy[:, 1])[index])
    return {'phases': phases, 'points': sets}


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(recover(RECORDINGS)), encoding='ascii')
