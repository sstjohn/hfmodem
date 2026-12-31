# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Transmit waveforms: OFDM and tone frames."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import firwin

from .code import REFERENCE, interleaver, stream_code
from .formats import (BODY, CENTRE_BIN, GUARD, LONG_MASK, SAMPLE_RATE, SYMBOL,
                      WIDE_CARRIERS, Format, grid)

_M32 = 0xffffffff
_LEVELS = {
    1: np.array([1, -1]) / np.sqrt(2),
    2: np.array([3, 1, -3, -1]) / np.sqrt(10),
    3: np.array([7, 5, 1, 3, -7, -5, -1, -3]) / np.sqrt(42),
    4: np.array([15, 13, 9, 11, 1, 3, 7, 5, -15, -13, -9, -11, -1, -3, -7, -5]) / np.sqrt(170),
}
_SYNC = {
    frame: tuple(pow(root, exponent, 17) - 1 for exponent in range(1, 17))
    for frame, root in enumerate((3, 5, 6, 7), 38)
}
_SYNC[42] = (3, 7, 11, 8, 13, 6, 2, 15, 14, 12, 0, 9, 4, 5, 10, 1)
_SYNC_500 = {
    38: (4, 5, 3, 7, 0, 0, 4, 6, 5, 2, 1, 6, 2, 3, 7, 1),
    39: (5, 3, 5, 2, 3, 6, 4, 0, 1, 0, 4, 7, 7, 2, 6, 1),
    40: (2, 6, 1, 7, 6, 2, 0, 3, 0, 5, 7, 1, 4, 5, 4, 3),
    41: (3, 5, 4, 3, 7, 0, 6, 1, 1, 7, 4, 2, 0, 5, 6, 2),
}
# Peak over mean level of the heading of a tone frame. The tones rise to the same peak, so
# neither part takes the transmitter past the other.
TONE_FRAME_CREST = 1.6


def axis_levels(bits: int) -> np.ndarray:
    return _LEVELS[bits]


def _seed(session: int) -> int:
    return session * 0x265 + (session >> 5) & _M32


def training(session: int, count: int) -> np.ndarray:
    return REFERENCE[_seed(session) + 37 * np.arange(count) & 0xfff]


def pilots(session: int, count: int, first: int, rows: int) -> np.ndarray:
    n = np.arange(first, first + rows)[:, None]
    return REFERENCE[37 * np.arange(count) + n * (n + 1031) + _seed(session) & 0xfff]


@lru_cache(maxsize=1024)
def signal_hash(session: int, heads: int, r: int, count: int) -> np.ndarray:
    k = np.arange(count, dtype=np.uint64)
    base = (((r >> 2) * 0x3d1 + heads * 0x3aa5 + session) * 0x2880e3
            + (r & 3) * 0x1eef - 0xda5) & _M32
    x = (base + 0x19919 * k) & _M32
    x ^= x >> np.uint64(15)
    x = x * np.uint64(0x2c1b3c6d) & _M32
    x ^= x >> np.uint64(12)
    x = x * np.uint64(0x297a2d39) & _M32
    return (x ^ x >> np.uint64(15)).astype(np.int64)


def signalling(session: int, heads: int, r: int, count: int, value: int) -> np.ndarray:
    x = signal_hash(session, heads, r, count)
    half = np.where((r + np.arange(count)) % 2, value >> 9, value) & 0x1ff
    real = x & 1 ^ np.bitwise_count(x >> 2 & half) & 1
    imag = x >> 1 & 1 ^ np.bitwise_count(x >> 11 & half) & 1
    return ((1 - 2 * real) + 1j * (1 - 2 * imag)) / np.sqrt(2)


def heading(fmt: Format, session: int, value: int) -> np.ndarray:
    train = training(session, fmt.carriers)
    if fmt.long:
        mask = LONG_MASK[fmt.id]
        return np.stack([-train if mask >> r & 1 else train
                         for r in range(fmt.head_symbols)])
    return np.stack([train if r & 3 < 2 else
                     signalling(session, fmt.heads, r, fmt.carriers, value)
                     for r in range(fmt.head_symbols)])


def map_cells(bits: np.ndarray, per_cell: int) -> np.ndarray:
    half = per_cell // 2
    weights = 1 << np.arange(half)[::-1]
    index = bits.reshape(-1, 2, half) @ weights
    levels = _LEVELS[half]
    return levels[index[:, 0]] + 1j * levels[index[:, 1]]


def group_cells(fmt: Format, codewords: list[np.ndarray], session: int, first: int) -> np.ndarray:
    length = fmt.n * fmt.repeat * len(codewords)
    count = -(-length // fmt.bits)
    bits = np.zeros(count * fmt.bits, dtype=np.int64)
    bits[interleaver(length)] = np.concatenate([np.tile(c, fmt.repeat) for c in codewords])
    g = grid(fmt.data_carriers, count)
    cells = pilots(session, fmt.data_carriers, first, g.rows).copy()
    cells[g.row, g.carrier] = map_cells(bits, fmt.bits)
    return cells


def symbols(cells: np.ndarray) -> np.ndarray:
    count = cells.shape[1]
    first = CENTRE_BIN - count // 2
    spectrum = np.zeros((len(cells), BODY // 2 + 1), dtype=complex)
    spectrum[:, first:first + count] = cells * (BODY / 2 * np.sqrt(2 / count))
    body = np.fft.irfft(spectrum, n=BODY)
    return np.concatenate((body[:, -GUARD:], body), axis=1).ravel()


def _tone_base(fmt: Format) -> int:
    return int(fmt.tone_body * 1500 / 12000 - (fmt.tones - 1) / 2)


def sync_tones(fmt: Format) -> np.ndarray:
    pattern = np.array((_SYNC_500 if fmt.width == 500 else _SYNC)[fmt.id])
    return _tone_base(fmt) + (pattern << (fmt.width >= 2000))


def _tone_groups(fmt: Format, codewords: list[np.ndarray]) -> np.ndarray:
    step = fmt.tone_body + fmt.tone_guard
    spread = interleaver(fmt.n)
    weights = 1 << np.arange(fmt.bits)[::-1]
    out, phase = [], 0.
    for at, word in enumerate(codewords):
        bits = np.zeros(-(-fmt.n // fmt.bits) * fmt.bits, dtype=np.int64)
        bits[spread] = word
        tones = _tone_base(fmt) + bits.reshape(-1, fmt.bits) @ weights
        silent = 0
        if fmt.synced:
            if at:
                silent = 16 * step
            else:
                tones = np.r_[sync_tones(fmt), tones]
        length = fmt.rows(1) * SYMBOL
        per_sample = np.repeat(tones, step)
        per_sample = np.pad(per_sample, (0, length - silent - per_sample.size), mode='edge')
        steps = 2 * np.pi / fmt.tone_body * per_sample
        phases = phase + np.r_[0., np.cumsum(steps)]
        phase = phases[-1]
        out += [np.zeros(silent), TONE_FRAME_CREST * np.sin(phases[:-1])]
    wave = np.concatenate(out)
    rise = min(fmt.tone_guard, 24)
    wave[:rise] *= (1 - np.cos(np.pi * np.arange(rise) / rise)) / 2
    wave[-24:] *= ((1 - np.cos(np.pi * np.arange(24) / 24)) / 2)[::-1]
    return wave


def crest_ratio(fmt: Format) -> float:
    needs = 10 * np.log10(2 ** (fmt.bits * fmt.k / fmt.n) - 1) + 1.3
    return 1.6 + .08 * max(needs - 2, 0.)


def _limit_samples(kept: np.ndarray, band: slice, limit: float) -> np.ndarray:
    for _ in range(12):
        fine = 2 * np.fft.irfft(kept, n=2 * BODY)
        over = np.clip(fine, -limit, limit) - fine
        kept[:, band] += 1.8 * np.fft.rfft(over)[:, band] / 2
    return kept


def crest_limit(cells: np.ndarray, audio: np.ndarray, ratio: float) -> np.ndarray:
    count = cells.shape[1]
    first = CENTRE_BIN - count // 2
    band = slice(first, first + count)
    limit = ratio * np.sqrt(np.mean(audio ** 2))
    kept = np.zeros((len(cells), BODY // 2 + 1), dtype=complex)
    kept[:, band] = np.fft.rfft(audio.reshape(-1, SYMBOL)[:, GUARD:])[:, band]
    body = np.fft.irfft(_limit_samples(kept, band, limit), n=BODY)
    return np.concatenate((body[:, -GUARD:], body), axis=1).ravel()


# A transmitter's peak power follows the envelope. Across 2000 Hz the envelope of a frame
# whose samples are limited still peaks 2.5 dB above them, and 3.5 dB across 2400 Hz.
# Limited this far above the ratio for the samples, the cells are no further off.
_ENVELOPE = 1.1


def _limit_envelope(kept: np.ndarray, limit: float, points: int = 2 * BODY) -> np.ndarray:
    # The envelope is the same wherever the carriers stand, so they stand at the start.
    count = kept.shape[1]
    whole = np.zeros((len(kept), points), dtype=complex)
    for _ in range(12):
        whole[:, :count] = kept
        fine = np.fft.ifft(whole, axis=1)
        size = 2 * points / BODY * np.abs(fine)
        fine *= np.minimum(limit / np.maximum(size, 1e-30), 1) - 1
        kept += 1.4 * np.fft.fft(fine, axis=1)[:, :count]
    return kept


def envelope_limit(cells: np.ndarray, audio: np.ndarray, ratio: float) -> np.ndarray:
    count = cells.shape[1]
    first = CENTRE_BIN - count // 2
    band = slice(first, first + count)
    limit = _ENVELOPE * ratio * np.sqrt(np.mean(audio ** 2))
    spectrum = np.zeros((len(cells), BODY // 2 + 1), dtype=complex)
    spectrum[:, band] = _limit_envelope(
        np.fft.rfft(audio.reshape(-1, SYMBOL)[:, GUARD:])[:, band], limit)
    body = np.fft.irfft(spectrum, n=BODY)
    return np.concatenate((body[:, -GUARD:], body), axis=1).ravel()


def crest_errors(cells: np.ndarray, ratios, envelope: bool = False) -> list[np.ndarray]:
    """What limiting at each ratio adds to the cells, by their samples or their envelope."""
    count = cells.shape[1]
    first = CENTRE_BIN - count // 2
    band = slice(first, first + count)
    level = np.sqrt(np.mean(symbols(cells) ** 2))
    clean = cells * (BODY / 2 * np.sqrt(2 / count))
    scale = np.vdot(clean, clean).real
    out = []
    for ratio in ratios:
        if envelope:
            # At 256 points a symbol this model is within 2% of what 1024 limit.
            clipped = _limit_envelope(clean.copy(), _ENVELOPE * ratio * level, BODY // 2)
        else:
            kept = np.zeros((len(cells), BODY // 2 + 1), dtype=complex)
            kept[:, band] = clean
            clipped = _limit_samples(kept, band, ratio * level)[:, band]
        clipped -= clean * np.vdot(clean, clipped) / scale
        out.append(clipped * np.vdot(clean, cells) / scale)
    return out


# Keep the FFT window intact. The preceding symbol continues cyclically into
# the start of the prefix, including across heading and group boundaries.
def crossfade(audio: np.ndarray, body: int = BODY, guard: int = GUARD, length: int = 18) -> None:
    rows = audio.reshape(-1, body + guard)
    rise = .5 - .5 * np.cos(np.pi * (np.arange(length) + .5) / length)
    rows[:, :length] *= rise
    rows[1:, :length] += rows[:-1, guard:guard + length] * (1 - rise)
    rows[-1, -length:] *= 1 - rise


@lru_cache(maxsize=1)
def _wide_filter():
    # The outer bins are just 64 Hz inside a 2800 Hz passband.
    edge = WIDE_CARRIERS * SAMPLE_RATE / (2 * BODY) + 24
    return firwin(241, [1500 - edge, 1500 + edge], fs=SAMPLE_RATE,
                  pass_zero=False, window=('kaiser', 3.5))


def transitions(audio: np.ndarray, fmt: Format) -> np.ndarray:
    if fmt.data_carriers == WIDE_CARRIERS:
        crossfade(audio, length=16)
        return np.convolve(audio, _wide_filter(), 'same')
    crossfade(audio, length=24 if fmt.width == 2400 else 18)
    return audio


def envelope_limited(fmt: Format) -> bool:
    """Below 2000 Hz the envelope and the samples peak together."""
    return fmt.width >= 2000 and not fmt.tone


def render(fmt: Format, session: int, value: int, words: list[np.ndarray], *,
           shape: bool = False) -> np.ndarray:
    code = stream_code(fmt.k, fmt.n)
    codewords = [code.encode(bits) for bits in words]
    parts = []
    ratio = TONE_FRAME_CREST if fmt.tone else crest_ratio(fmt)
    limit = envelope_limit if envelope_limited(fmt) else crest_limit
    if not fmt.synced:
        cells = heading(fmt, session, value)
        audio = symbols(cells)
        parts.append(limit(cells, audio, ratio) if shape else audio)
    if fmt.tone:
        if shape and parts:
            crossfade(parts[0])
        return np.concatenate([*parts, _tone_groups(fmt, codewords)])
    first, at = fmt.head_symbols, 0
    for size in fmt.groups(len(codewords)):
        cells = group_cells(fmt, codewords[at:at + size], session, first)
        audio = symbols(cells)
        parts.append(limit(cells, audio, ratio) if shape else audio)
        first, at = first + len(cells), at + size
    audio = np.concatenate(parts)
    return transitions(audio, fmt) if shape else audio
