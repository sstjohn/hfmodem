# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Soft demodulation of acquired frames. Positive LLRs mean zero."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .code import interleaver
from .formats import BODY, CENTRE_BIN, GUARD, SAMPLE_RATE, SYMBOL, Format, grid
from .waveform import _tone_base, axis_levels

_EARLY_SAMPLES = 24
_DELAY_SPREAD_S = .0022
_DOPPLERS_HZ = (.12, .5, 1.6)
_BLOCK, _REACH = 12, 8


def analytic(x: np.ndarray) -> np.ndarray:
    size = 1 << int(np.ceil(np.log2(max(len(x), 2))))
    spectrum = np.fft.rfft(x, size)
    full = np.zeros(size, dtype=complex)
    full[1:size // 2] = 2 * spectrum[1:size // 2]
    return np.fft.ifft(full)[:len(x)]


def mix(x: np.ndarray, hz: float, start: int) -> np.ndarray:
    return x * np.exp(-2j * np.pi * hz * (start + np.arange(len(x))) / SAMPLE_RATE)


def carriers_of(x: np.ndarray, count: int, rows: int, at: float) -> np.ndarray:
    first = CENTRE_BIN - count // 2
    begin = int(round(at)) + GUARD - _EARLY_SAMPLES
    index = begin + SYMBOL * np.arange(rows)[:, None] + np.arange(BODY)
    spectrum = np.fft.fft(x[index], axis=1)[:, first:first + count]
    bins = np.arange(first, first + count)
    lead = _EARLY_SAMPLES + at - round(at)
    return spectrum * np.exp(2j * np.pi * bins * lead / BODY) / (BODY / 2 * np.sqrt(2 / count))


@lru_cache(maxsize=96)
def _weights(key: bytes, shape: tuple, spacing: float, lo: int, hi: int,
             doppler: float, noise: float):
    known = np.frombuffer(key, dtype=bool).reshape(shape)
    row, carrier = np.nonzero(known)
    if len(row) > 300:
        keep = np.arange(len(row)) % -(-len(row) // 300) == 0
        row, carrier = row[keep], carrier[keep]
    rows, count = shape
    over_time = np.exp(-2 * (np.pi * doppler * SYMBOL / SAMPLE_RATE * np.arange(rows)) ** 2)
    over_band = np.sinc(2 * _DELAY_SPREAD_S * spacing * np.arange(count))

    own = (over_time[np.abs(row[:, None] - row)]
           * over_band[np.abs(carrier[:, None] - carrier)])
    inverse = np.linalg.inv(own + noise * np.eye(len(row)))
    in_time = over_time[np.abs(np.arange(lo, hi)[:, None] - row)]
    in_band = over_band[np.abs(np.arange(count)[:, None] - carrier)]
    cross = (in_time[:, None, :] * in_band[None, :, :]).reshape(-1, len(row))
    weights = cross @ inverse
    error = np.clip(1 - np.einsum('ij,ij->i', weights, cross), 0, 1)
    return (row, carrier, weights.astype(np.float32), error.reshape(hi - lo, -1),
            1 / np.diag(inverse), inverse)


def interpolate(cells: np.ndarray, known: np.ndarray, value: np.ndarray, noise: float,
                spacing: float = SAMPLE_RATE / BODY):
    rows, count = cells.shape
    channel = np.empty_like(cells)
    error = np.empty(cells.shape)
    power = max(float(np.mean(np.abs(cells[known]) ** 2)) - noise, noise * 1e-3)
    residuals: list[tuple] = []
    ratio = 2. ** np.clip(round(np.log2(noise / power)), -16, 6)
    observed = np.where(known, cells / np.where(known, value, 1), 0)
    for lo in range(0, rows, _BLOCK):
        hi = min(rows, lo + _BLOCK)
        a, b = max(0, lo - _REACH), min(rows, hi + _REACH)
        best = None
        for doppler in _DOPPLERS_HZ:
            r, c, w, e, scale, inverse = _weights(
                known[a:b].tobytes(), (b - a, count), spacing, lo - a, hi - a, doppler, ratio)
            h = observed[a + r, c]
            left_out = (inverse @ h) * scale
            fit = float(np.mean(np.abs(left_out) ** 2))
            if best is None or fit < best[0]:
                best = fit, w, h, e, left_out, a + r, c, scale
        _, w, h, e, left_out, r, c, scale = best
        channel[lo:hi] = (w @ h).reshape(hi - lo, count)
        error[lo:hi] = e * power
        own = np.abs(left_out) ** 2 * np.clip(ratio / scale, .05, 1)
        inside = (r >= lo) & (r < hi)
        residuals.append((r[inside], c[inside], own[inside]))
    c = np.concatenate([x[1] for x in residuals])
    e = np.concatenate([x[2] for x in residuals])
    spread = np.exp(-.5 * ((np.arange(count)[:, None] - c[None, :]) * spacing / 60) ** 2)
    floor = float(np.mean(e))
    local = (spread @ e + 4 * floor) / (spread.sum(axis=1) + 4)
    return channel, error + local[None, :]


def axis_llr(values: np.ndarray, variance: np.ndarray, bits: int) -> np.ndarray:
    levels = axis_levels(bits)
    if bits == 1:
        return (np.sqrt(2) * values / variance)[:, None]
    metric = -(values[:, None] - levels) ** 2 / (2 * variance[:, None])
    out = np.empty((len(values), bits))
    index = np.arange(1 << bits)
    for b in range(bits):
        one = index >> (bits - 1 - b) & 1 == 1
        out[:, b] = (np.logaddexp.reduce(metric[:, ~one], axis=1)
                     - np.logaddexp.reduce(metric[:, one], axis=1))
    return out


def row_noise(cells: np.ndarray, channel: np.ndarray, error: np.ndarray, data: np.ndarray,
              bits: int) -> np.ndarray:
    levels = np.sort(axis_levels(bits // 2))
    step = levels[1] - levels[0]
    z = cells / np.where(channel == 0, 1, channel)
    miss = 0.
    for part in (z.real, z.imag):
        nearest = np.clip(np.round((part - levels[0]) / step), 0, len(levels) - 1)
        miss = miss + (part - levels[0] - nearest * step) ** 2
    count = np.maximum(data.sum(axis=1), 1)
    weight = np.abs(channel) ** 2
    own = np.where(data, miss * weight, 0).sum(axis=1) / count
    return np.maximum(error, own[:, None])


def cell_llr(cells: np.ndarray, channel: np.ndarray, noise: np.ndarray, bits: int) -> np.ndarray:
    gain = np.maximum(np.abs(channel) ** 2, 1e-20)
    symbol = cells * channel.conj() / gain
    variance = noise / gain / 2
    half = bits // 2
    return np.concatenate((axis_llr(symbol.real, variance, half),
                           axis_llr(symbol.imag, variance, half)), axis=1).ravel()


def spread_words(fmt: Format, soft: np.ndarray, words: int) -> np.ndarray:
    length = fmt.n * fmt.repeat * words
    straight = soft[interleaver(length)].reshape(words, fmt.repeat, fmt.n)
    return straight.sum(axis=1)


def group_grid(fmt: Format, words: int):
    return grid(fmt.data_carriers, -(-fmt.n * words * fmt.repeat // fmt.bits))


def tone_energy(x: np.ndarray, fmt: Format, starts: np.ndarray, hz: float) -> np.ndarray:
    body = fmt.tone_body
    skip = fmt.tone_guard // 2
    index = np.asarray(starts)[:, None] + skip + np.arange(body)
    seg = x[index] * np.exp(-2j * np.pi * hz * np.arange(body) / SAMPLE_RATE)
    base = _tone_base(fmt)
    return np.abs(np.fft.fft(seg, axis=1)[:, base:base + fmt.tones]) ** 2


def tone_llr(energy: np.ndarray, bits: int) -> np.ndarray:
    count, tones = energy.shape
    top = energy.argmax(axis=1)
    quiet = energy.copy()
    quiet[np.arange(count), top] = np.nan
    overall = np.nanmean(quiet)
    per_tone = np.nan_to_num(np.nanmean(quiet, axis=0), nan=overall)
    noise = np.maximum(.8 * per_tone + .2 * overall, 1e-20)
    scaled = energy / noise
    peak = scaled.max(axis=1) - 1
    window = min(count, 9)
    level = np.maximum(np.convolve(peak, np.ones(window) / window, mode='same'), .05)
    metric = scaled * (level / (1 + level))[:, None]
    index = np.arange(tones)
    out = np.empty((count, bits))
    for b in range(bits):
        one = index >> (bits - 1 - b) & 1 == 1
        out[:, b] = (np.logaddexp.reduce(metric[:, ~one], axis=1)
                     - np.logaddexp.reduce(metric[:, one], axis=1))
    return out.ravel()
