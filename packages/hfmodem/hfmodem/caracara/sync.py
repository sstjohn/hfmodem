# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Find RADE V2 overs in a recording: where each symbol starts, how far off tune, where the over ends.

Every symbol's prefix repeats its last 4 ms. The repeat's strength shows that a signal is there,
its place gives the timing, and its phase the tuning to within a carrier spacing. Which carriers
hold the power says the rest to about one carrier, and the receiver's aligner settles it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve, firwin

from .waveform import CARRIERS, END, END_SYMBOLS, PREFIX, RATE, SPACING, SYMBOL, USEFUL, demodulate

_SMOOTH = 30            # symbols, one sigma, over which timing and tuning are taken as steady
_STEP = 5
_FLOOR = .22            # repeat strength that counts neither for nor against a signal
_GAP = 16.              # evidence lost before an over is taken to have ended
_ENOUGH = 14.
SPARE = 3
_TUNED = 100            # Hz off tune, the most that is looked for
_HELD = 900, 2040       # Hz, all that a signal within 90 Hz of its place occupies
_EMPTY = (*range(400, 800, 100), *range(2200, 2600, 100))   # Hz, each 100 wide
_BAND = firwin(129, 560, fs=RATE) * np.exp(2j * np.pi * 1468.75 / RATE * (np.arange(129) - 64))


@dataclass(frozen=True)
class Over:
    starts: np.ndarray      # first sample of each symbol
    offset: np.ndarray      # Hz above nominal, at each symbol
    symbols: np.ndarray     # one row per symbol: the 14 carriers with SPARE neighbours each side
    ended: bool             # the end-of-over symbols were heard
    snr_db: float           # in 3 kHz


def snr(samples) -> float:
    """Signal over noise in 3 kHz, dB, the noise being judged by what lies beside the signal."""
    size = 1024
    pieces = np.lib.stride_tricks.sliding_window_view(samples, size)[::size // 2]
    power = (np.abs(np.fft.fft(pieces * np.hanning(size))) ** 2).mean(0)
    hz = np.arange(size) * RATE / size
    density = lambda low, high: power[(hz >= low) & (hz < high)].mean()
    noise = np.median([density(low, low + 100) for low in _EMPTY])
    low, high = _HELD
    signal = (density(low, high) - noise) * (high - low)
    return float(10 * np.log10(np.clip(signal / (3000 * noise + 1e-30), 1e-2, 1e3)))


def snr_from_prefix(strength: float) -> float:
    """What the repeated prefix alone shows, in 3 kHz: too low through echoes, but blind to a signal alongside."""
    share = np.clip(strength, .01, .99)
    return float(10 * np.log10(share / (1 - share) * 1120 / 3000)) - 1


def _repeats(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = fftconvolve(samples, _BAND, 'same')
    a, b = x[:-USEFUL], x[USEFUL:]
    total = lambda v: np.convolve(v, np.ones(PREFIX))[PREFIX - 1:-PREFIX or None]
    match, power = total(b * a.conj()), total((np.abs(a) ** 2 + np.abs(b) ** 2) / 2)
    n = len(match) // SYMBOL
    return match[:n * SYMBOL].reshape(n, SYMBOL), power[:n * SYMBOL].reshape(n, SYMBOL)


def _timing(strength: np.ndarray) -> np.ndarray:
    """The likeliest slow walk of the symbol start round the 160 phases, by dynamic programming."""
    grid = strength[::_STEP]
    best, back = grid[0].copy(), []
    for row in grid[1:]:
        moves = np.stack([np.roll(best, 1) - .02, best, np.roll(best, -1) - .02])
        pick = moves.argmax(0)
        back.append(pick)
        best = moves[pick, np.arange(SYMBOL)] + row
    at = int(best.argmax())
    walk = [at]
    for pick in reversed(back):
        at += int(pick[at % SYMBOL]) - 1
        walk.append(at)
    walk = np.array(walk[::-1])
    return np.interp(np.arange(len(strength)), np.arange(len(grid)) * _STEP, walk)


def _spans(evidence: np.ndarray) -> list[tuple[int, int]]:
    spans, total, top, begin, end = [], 0., 0., 0, 0
    for i, gain in enumerate(np.r_[evidence, np.full(int(_GAP / _FLOOR) + 2, -_FLOOR)]):
        total += gain
        if total <= 0 and top < _ENOUGH:
            total, top, begin, end = 0., 0., i + 1, i + 1
        elif total > top:
            top, end = total, i + 1
        elif top - total > _GAP:
            if top >= _ENOUGH:
                spans.append((begin, min(end, len(evidence))))
            total, top, begin, end = 0., 0., i + 1, i + 1
    return spans


def _end(symbols: np.ndarray) -> tuple[float, int]:
    """How like the end of an over these symbols are at their likest, and where that begins."""
    if len(symbols) < END_SYMBOLS:
        return 0., 0
    path = symbols / END
    near = np.exp(2j * np.pi * np.outer(np.arange(len(CARRIERS)), np.arange(-20, 21, 2)) / USEFUL)
    three = path[:-2] + path[1:-1] + path[2:]
    held = (np.abs(three @ near) ** 2).max(1) / len(CARRIERS)
    whole = 3 * np.convolve((np.abs(path) ** 2).sum(1), np.ones(3), 'valid')
    share = (held[:-3] + held[3:]) / (whole[:-3] + whole[3:] + 1e-20)
    at = int(share.argmax())
    return float(share[at]), at


def overs(samples) -> list[Over]:
    """Every over in a complex recording, 8000 samples a second."""
    samples = np.asarray(samples, np.complex128)
    if len(samples) < 20 * SYMBOL:
        return []
    match, power = _repeats(np.pad(samples, SYMBOL))
    ratio = match / (power + 1e-9 * power.max() + 1e-30)
    slow = gaussian_filter1d(ratio, _SMOOTH, axis=0, mode='constant')
    walk = _timing(np.abs(slow))
    row, phase = np.arange(len(ratio)), np.round(walk).astype(int) % SYMBOL
    turn = slow[row, phase]
    evidence = (ratio[row, phase] * turn.conj()).real / (np.abs(turn) + 1e-12) - _FLOOR
    # A steady carrier repeats at every phase, a prefix only at its own.
    evidence[np.abs(turn) < 3 * np.abs(slow).min(1)] = -_FLOOR
    found = []
    for a, b in _spans(evidence):
        rows = np.arange(a, b)
        starts = np.round(rows * SYMBOL + walk[a:b]).astype(int) - SYMBOL
        middle = turn[a:b].sum()
        offset = (np.angle(middle) + np.angle(turn[a:b] * middle.conj())) / (2 * np.pi) * SPACING
        over = _over(samples, starts, offset)
        found.append(replace(over, snr_db=max(over.snr_db, snr_from_prefix(np.abs(turn[a:b]).mean()))))
    return [over for over in found if len(over.symbols) >= 20]


def _over(samples: np.ndarray, starts: np.ndarray, offset: np.ndarray) -> Over:
    pad = 4 * SYMBOL
    padded = np.pad(samples, pad)
    more = np.arange(1, 5) * SYMBOL
    first, last = starts[0] - more[1::-1], starts[-1] + more
    starts = np.r_[first, starts, last]
    offset = np.r_[[offset[0]] * 2, offset, [offset[-1]] * 4]
    keep = (starts >= -SYMBOL) & (starts + SYMBOL <= len(samples) + SYMBOL)
    starts, offset = starts[keep], offset[keep]
    time = np.arange(len(padded)) - pad
    hz = np.interp(time, starts, offset)
    tuned = padded * np.exp(-2j * np.pi * np.cumsum(hz) / RATE)
    wide = np.arange(CARRIERS[0] - SPARE, CARRIERS[-1] + SPARE + 1)
    held = np.convolve((np.abs(demodulate(tuned, starts + pad, wide)) ** 2).sum(0), np.ones(len(CARRIERS)), 'valid')
    # Noise that slopes across the band can outweigh the carriers, so only nearby tunings are compared.
    middle = np.median(offset)
    near = [s for s in range(-SPARE, SPARE + 1) if abs(middle + s * SPACING) <= _TUNED]
    shift = max(near, key=lambda s: held[s + SPARE])
    if shift:
        offset = offset + shift * SPACING
        tuned = tuned * np.exp(-2j * np.pi * shift * SPACING * time / RATE)
    symbols = demodulate(tuned, starts + pad, wide)
    tail = max(0, len(symbols) - 24)
    share, end = max(_end(symbols[tail:, SPARE + s:SPARE + s + len(CARRIERS)]
                          * np.exp(-2j * np.pi * s * SPACING * starts[tail:] / RATE)[:, None])
                     for s in (n - shift for n in near))
    ended = share > .4
    stop = tail + end if ended else len(symbols) - 4
    return Over(starts[:stop], offset[:stop], symbols[:stop], ended,
                snr(samples[max(0, starts[0]):starts[stop - 1] + SYMBOL]))
