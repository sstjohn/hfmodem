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
# A path that holds still for seconds: the known cells of each carrier are averaged over a
# block, and the blocks this far to either side count. The delay spreads are tried in turn.
# Cells well above the noise are read as well without, and sooner, and so are the few
# rows of the shortest control word.
_STEADY_HZ, _STEADY_BLOCKS, _STEADY_SPREADS_S, _STEADY_FROM = .03, 3, (.0003, _DELAY_SPREAD_S), .25


def _steady_spreads(rows: int, ratio: float) -> tuple:
    return _STEADY_SPREADS_S if ratio >= _STEADY_FROM and rows > 6 else ()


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


@lru_cache(maxsize=96)
def _steady_weights(key: bytes, shape: tuple, spacing: float, lo: int, hi: int,
                    spread: float, noise: float):
    known = np.frombuffer(key, dtype=bool).reshape(shape)
    rows, count = shape
    block = np.arange(rows) // _BLOCK
    row, carrier = np.nonzero(known)
    group, of = np.unique(block[row] * count + carrier, return_inverse=True)
    size = np.bincount(of)
    at = np.bincount(of, weights=row) / size
    carrier_of = group % count
    turn = np.pi * _STEADY_HZ * SYMBOL / SAMPLE_RATE

    def like(time, band):
        return np.exp(-2 * (turn * time) ** 2) * np.sinc(2 * spread * spacing * band)
    own = like(at[:, None] - at, carrier_of[:, None] - carrier_of)
    inverse = np.linalg.inv(own + np.diag(noise / size))
    cross = like(np.repeat(np.arange(lo, hi), count)[:, None] - at,
                 np.tile(np.arange(count), hi - lo)[:, None] - carrier_of)
    weights = cross @ inverse
    error = np.clip(1 - np.einsum('ij,ij->i', weights, cross), 0, 1)
    # What each known cell leaves of itself in the estimate at its own place.
    left = (1 - noise / size * np.diag(inverse)) / size
    return (row, carrier, of, size, weights.astype(np.float32), error.reshape(hi - lo, -1),
            inverse, (noise / size)[of], 1 - left[of])


def _spans(rows: int, reach: int):
    """Each block of rows, and the rows whose known cells count for it."""
    for lo in range(0, rows, _BLOCK):
        hi = min(rows, lo + _BLOCK)
        yield lo, hi, max(0, lo - reach), min(rows, hi + reach)


def _steady(observed: np.ndarray, known: np.ndarray, ratio: float, spacing: float,
            spread: float):
    rows, count = observed.shape
    channel = np.empty_like(observed)
    error = np.empty(observed.shape)
    residuals = []
    for lo, hi, a, b in _spans(rows, _STEADY_BLOCKS * _BLOCK):
        r, c, of, size, w, e, inverse, noise, kept = _steady_weights(
            known[a:b].tobytes(), (b - a, count), spacing, lo - a, hi - a, spread, ratio)
        h = observed[a + r, c]
        mean = (np.bincount(of, weights=h.real) + 1j * np.bincount(of, weights=h.imag)) / size
        solved = inverse @ mean
        channel[lo:hi] = (w @ mean).reshape(hi - lo, count)
        error[lo:hi] = e
        left_out = (h - mean[of] + noise * solved[of]) / kept
        inside = (a + r >= lo) & (a + r < hi)
        residuals.append((c[inside], left_out[inside], kept[inside]))
    c, left_out, kept = (np.concatenate(x) for x in zip(*residuals))
    return float(np.mean(np.abs(left_out) ** 2)), channel, error, c, np.abs(left_out) ** 2 * kept


def _local(error: np.ndarray, power: float, carrier: np.ndarray, own: np.ndarray,
           spacing: float) -> np.ndarray:
    count = error.shape[1]
    spread = np.exp(-.5 * ((np.arange(count)[:, None] - carrier[None, :]) * spacing / 60) ** 2)
    floor = float(np.mean(own))
    local = (spread @ own + 4 * floor) / (spread.sum(axis=1) + 4)
    return error * power + local[None, :]


def level(cells: np.ndarray, known: np.ndarray, noise: float) -> tuple[float, float]:
    """The power of the known cells without their noise, and the noise over it to the
    nearest 3 dB."""
    power = max(float(np.mean(np.abs(cells[known]) ** 2)) - noise, noise * 1e-3)
    return power, 2. ** np.clip(round(np.log2(noise / power)), -16, 6)


def prepare(known: np.ndarray, ratios, spacing: float = SAMPLE_RATE / BODY):
    """Makes what `interpolate` looks up for a group at each ratio of noise to signal, a
    block of rows at a time: making it takes longer than reading the group."""
    rows, count = known.shape
    for ratio in ratios:
        for (lo, hi, a, b), (_, _, c, d) in zip(_spans(rows, _REACH),
                                                _spans(rows, _STEADY_BLOCKS * _BLOCK)):
            for doppler in _DOPPLERS_HZ:
                _weights(known[a:b].tobytes(), (b - a, count), spacing, lo - a, hi - a,
                         doppler, ratio)
            for spread in _steady_spreads(rows, ratio):
                _steady_weights(known[c:d].tobytes(), (d - c, count), spacing, lo - c, hi - c,
                                spread, ratio)
            yield


def interpolate(cells: np.ndarray, known: np.ndarray, value: np.ndarray, noise: float,
                spacing: float = SAMPLE_RATE / BODY, steady: bool = False):
    """The channel in every cell and the error of that estimate, from the known cells.

    With ``steady`` a second pair follows, to read the cells with: the same again, or the
    estimate for a path that holds still where the known cells fit that better. Signal
    reports are made from the first, whose error other stations' choices are used to.
    """
    rows, count = cells.shape
    channel = np.empty_like(cells)
    error = np.empty(cells.shape)
    power, ratio = level(cells, known, noise)
    residuals: list[tuple] = []
    observed = np.where(known, cells / np.where(known, value, 1), 0)
    misses = []
    for lo, hi, a, b in _spans(rows, _REACH):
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
        error[lo:hi] = e
        own = np.abs(left_out) ** 2 * np.clip(ratio / scale, .05, 1)
        inside = (r >= lo) & (r < hi)
        residuals.append((c[inside], own[inside]))
        misses.append(np.abs(left_out[inside]) ** 2)
    c, own = (np.concatenate(x) for x in zip(*residuals))
    plain = channel, _local(error, power, c, own, spacing)
    if not steady:
        return plain
    least, best = float(np.mean(np.concatenate(misses))), plain
    for spread in _steady_spreads(rows, ratio):
        fit, channel, error, c, own = _steady(observed, known, ratio, spacing, spread)
        if fit < least:
            least, best = fit, (channel, _local(error, power, c, own, spacing))
    return *plain, *best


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
