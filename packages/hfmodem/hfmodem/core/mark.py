# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A faint mark on the opening bursts of any mode, by which hfmodem stations know each other.

The burst's phase is swung by up to `DEPTH` radians along a fixed code. Its length,
edges, tones and envelope are those of the unmarked burst, so a receiver that does
not look for the mark reads the burst as before. One that does look has decoded the
burst, renders it again, and compares the two. docs/protocols/sabir/UPGRADE.md has
the definition.
"""
from functools import lru_cache

import numpy as np
from scipy.fft import fft, ifft
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.signal import fftconvolve, firwin, hilbert, resample_poly

CHIP_HZ = 50
#: Peak phase swing in radians.
DEPTH = .1
#: The score from which a burst counts as marked; no unmarked one in the recordings of UPGRADE.md reaches it.
FOUND = 5.

#: Samples a second at which bursts are compared, about the centre of the passband.
_RATE, _CENTRE_HZ = 3000, 1500
#: The path is compared in blocks of this many samples.
_BLOCK = 15
#: How a path may change: seconds, and Hz between tones, over which it stays alike.
_PATHS = [(t, f) for t in (.15, .5, 2.) for f in (60., 200., 1000., 5000.)]
#: How far off the caller may be tuned.
_OFF_HZ = 30


@lru_cache(maxsize=None)
def code():
    """511 chips of ±1: x^9 + x^5 + 1 from all ones, a one bit sent as −1."""
    state, out = 0x1ff, np.empty(511)
    for n in range(511):
        bit = state & 1
        out[n] = 1 - 2 * bit
        state = state >> 1 | ((state ^ state >> 4) & 1) << 8
    return out


def swing(samples, rate, start=0):
    """The mark's course over `samples` at `rate`, from −1 to 1, from chip `start`."""
    at = np.arange(samples) * CHIP_HZ / rate
    chip = at.astype(int)
    now, late = code()[(chip + start) % 511], code()[(chip + start + 1) % 511]
    # The last half of a chip is a raised-cosine move to the next.
    turn = .5 - .5 * np.cos(np.pi * np.clip(2 * (at - chip) - 1, 0, 1))
    return now + (late - now) * turn


def put(audio, rate, depth=DEPTH):
    """`audio`, one burst from its first sample, with the mark."""
    audio = np.asarray(audio, dtype=float)
    return (hilbert(audio) * np.exp(1j * depth * swing(len(audio), rate))).real


@lru_cache(maxsize=8)
def _codes(count, first=0):
    """The mark over `count` blocks, then the same from every fourth other place in the code."""
    return np.array([swing(count * _BLOCK, _RATE, first + start).reshape(-1, _BLOCK).mean(1)
                     for start in range(0, 508, 4)])


def _baseband(audio, rate):
    if rate == 8000:
        audio, rate = resample_poly(audio, 3, 2), 12000
    step = rate // _RATE
    if rate != step * _RATE:
        raise ValueError(f'{rate} is not a multiple of {_RATE}')
    audio = np.asarray(audio, dtype=float)
    mixed = audio * np.exp(-2j * np.pi * _CENTRE_HZ / rate * np.arange(len(audio)))
    taps = firwin(16 * step + 1, 1300, fs=rate)
    return fftconvolve(mixed, taps, 'same')[::step].astype(np.complex64)


def _align(heard, sent, *, complete=False):
    """(how strongly, first sample, Hz off) `sent` lies in `heard`."""
    size = 1 << int(np.ceil(np.log2(len(heard) + len(sent))))
    spectrum = fft(heard, size)
    wanted = fft(sent, size).conj()
    # A whole number of bins off is a rotation of the spectrum.
    step = max(1, int(.5 * size / len(sent)))
    reach = int(_OFF_HZ * size / _RATE)
    stop = len(heard) - len(sent) + 1 if complete else len(heard)
    best = 0., 0, 0.
    for bins in range(-reach, reach + 1, step):
        there = np.abs(ifft(spectrum * np.roll(wanted, bins)))[:stop]
        at = int(there.argmax())
        if there[at] > best[0]:
            best = there[at], at, bins * _RATE / size
    return best


def look(heard, sent, rate, sent_rate=None):
    """How strongly `heard` carries the mark, given `sent`, the same burst unmarked.

    The score has mean 0 and variance about 1 without the mark, and is compared with
    `FOUND`. Scores of several bursts add; divide by the root of their number."""
    return look_any(heard, [sent], rate, sent_rate or rate)


def look_any(heard, bursts, rate, sent_rate):
    """`look` for whichever of `bursts` lies in `heard`."""
    heard = _baseband(heard, rate)
    fits = []
    for sent in bursts:
        sent = _baseband(sent, sent_rate)
        # The tone calls can last 26 s. Locate a single known form by its first two seconds.
        head = sent[:2 * _RATE] if len(bursts) == 1 else sent
        strength, at, hz = _align(heard, head)
        fits.append((strength / np.sqrt(np.sum(np.abs(head) ** 2) + 1e-30), at, hz, sent))
    strength, at, hz, sent = max(fits, key=lambda fit: fit[0])
    if not strength:
        return 0.
    sent = sent[:len(heard) - at]
    # Aether HF answers on OFDM in 435 ms.
    if len(sent) < round(.4 * _RATE):
        return 0.
    if len(sent) <= 2 * _RATE:
        return _score(heard[at:at + len(sent)], sent, hz, 0)

    # Bound the path covariance matrix and follow clock error and drift between sections.
    chip = _RATE // CHIP_HZ
    parts = (len(sent) + 2 * _RATE - 1) // (2 * _RATE)
    size = len(sent) // (parts * chip) * chip
    scores = []
    for i in range(parts):
        start = i * size
        piece = sent[start:start + size]
        left = max(0, at + start - 2 * chip)
        window = heard[left:at + start + size + 2 * chip]
        strength, offset, hz = _align(window, piece, complete=True)
        if strength:
            scores.append(_score(window[offset:offset + size], piece, hz, start // chip))
    return sum(scores) / np.sqrt(max(1, len(scores)))


def _score(seen, sent, hz, first):
    seen = seen * np.exp(-2j * np.pi * hz * np.arange(len(sent)) / _RATE)
    whole = len(sent) // _BLOCK * _BLOCK

    def blocks(x):
        return x[:whole].reshape(-1, _BLOCK).sum(1)
    weight = blocks(np.abs(sent) ** 2)
    tone = blocks(np.imag(np.gradient(sent) * sent.conj())) * _RATE / (2 * np.pi * (weight + 1e-30))
    if not weight.any():
        return 0.
    level = np.sqrt(weight / weight.mean() + 1e-9)
    turn = blocks(seen * sent.conj()) / (level * weight.mean())
    t = np.arange(len(turn)) * _BLOCK / _RATE

    # `turn` is the path at each block's time and tone, times `level`, in even noise. Of the
    # paths in `_PATHS`, the one under which it is likeliest is taken.
    likely, factor, path = -np.inf, None, None
    power = np.mean(np.abs(turn) ** 2)
    for steady, alike in _PATHS:
        alike = np.exp(-((t[:, None] - t) / steady) ** 2 / 2 - ((tone[:, None] - tone) / alike) ** 2 / 2)
        for noise in (.02, .1, .3, .6, .85):
            spread = (1 - noise) * power * level[:, None] * alike * level
            spread[np.diag_indices_from(spread)] += noise * power
            try:
                held = cho_factor(spread, lower=True)
            except LinAlgError:
                continue
            flat = cho_solve(held, turn)
            how = -np.vdot(turn, flat).real - 2 * np.log(np.diag(held[0])).sum()
            if how > likely:
                likely, factor = how, held
                path = (1 - noise) * power * level * (alike @ (level * flat))
    # A swing along a code adds a quarter turn of the path, up and down with the chips.
    if factor is None:
        return 0.
    codes = _codes(len(turn), first)
    ways = cho_solve(factor, 1j * codes.T * path[:, None])
    found = (ways.conj().T @ turn).real
    depth = found[0] / np.vdot(1j * codes[0] * path, ways[:, 0]).real
    # With the mark itself taken out, the other places in the code tell the noise.
    rest = (ways[:, 1:].conj().T @ (turn - depth * 1j * codes[0] * path)).real
    return float(found[0] / (rest.std() + 1e-30))
