# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Aether HF frames into audio (§2, §3 of the draft)."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.signal import firwin, resample_poly

from . import draft, fec
from .draft import FFT, PERIOD, PREFIX, RATE, TONE_FADE, TONE_GLIDE, TONE_KINDS, TONE_SYMBOL

#: The raised-cosine ramp at each end of an OFDM symbol.
TAPER = 8
_ROUNDS = 4
#: Full scale to a tone frame's envelope; the 7 dB of a QAM frame then fits too.
_TONE_PEAK = .74
_SYNC = 8


class Frame(NamedTuple):
    """One frame to send: a tone kind, or an air's mode or control kind."""
    kind: draft.Kind
    payload: bytes
    version: int = 0
    air: draft.Air | None = None

    @property
    def control(self):
        return self.kind is TONE_KINDS[0] if self.air is None else self.kind is self.air.control


def samples(kind, air=None):
    """How long a frame is at 8 kHz."""
    if air is None:
        return (kind.slots + 3 * _SYNC) * TONE_SYMBOL
    return PERIOD * (draft.PREAMBLE_SYMBOLS + (draft.SHORT if kind is air.control else draft.LONG))


def seconds(frames):
    return sum(samples(frame.kind, frame.air) for frame in frames) / RATE


def sendable(kind, air, version=0):
    """Whether the frame's marking sequence is one we hold."""
    return air is None or kind is air.control or (air.modes.index(kind), version) in air.chips


# -- the tone floor

def tones(kind, payload, version=0, follows=0):
    """(tone, tones, samples, glide) of every symbol of a frame."""
    labels = fec.encode(kind, payload, version).reshape(-1, kind.bits) @ (1 << np.arange(kind.bits)[::-1])
    gray = np.arange(kind.tones) ^ (np.arange(kind.tones) >> 1)
    data = iter(np.argsort(gray)[labels].reshape(-1, kind.split))
    sync = {start + i: (block, i) for block, start in enumerate(kind.blocks) for i in range(_SYNC)}
    glide = TONE_GLIDE if kind.bits == 2 else TONE_GLIDE // kind.split
    for slot in range(kind.slots + 3 * _SYNC):
        if slot in sync:
            block, i = sync[slot]
            told = (version + follows) % 4 if block == 1 and kind.versions > 1 else version
            yield draft.PATTERNS[kind.pattern + told][i], 16, TONE_SYMBOL, TONE_GLIDE
        else:
            for tone in next(data):
                yield tone, kind.tones, TONE_SYMBOL // kind.split, glide


def _tone_wave(frame, follows):
    symbols = [((tone - (many - 1) / 2) * 25 * TONE_SYMBOL / size, size, glide)
               for tone, many, size, glide in tones(frame.kind, frame.payload, frame.version, follows)]
    hz = np.concatenate([np.full(size, at) for at, size, _ in symbols])
    edge = 0
    for (before, size, one), (after, _, other) in zip(symbols, symbols[1:]):
        edge += size
        half = min(one, other) // 2
        ramp = (1 - np.cos(np.pi * (np.arange(2 * half) + .5) / (2 * half))) / 2
        hz[edge - half:edge + half] = before + (after - before) * ramp
    wave = 10 ** (draft.TONE_LEVEL_DB / 20) * np.exp(2j * np.pi * np.cumsum(hz) / RATE)
    fade = (1 - np.cos(np.pi * (np.arange(TONE_FADE) + .5) / TONE_FADE)) / 2
    wave[:TONE_FADE] *= fade
    wave[-TONE_FADE:] *= fade[::-1]
    return wave


# -- OFDM

@lru_cache(maxsize=None)
def _band(width):
    return firwin(145, width / 2 + 150, window=('kaiser', 6.), fs=RATE)


def _reduced(wave, bits, width):
    """Clipped and band-limited, by turns, to the peak the constellation allows."""
    rms = np.sqrt(np.mean(np.abs(wave) ** 2))
    limit = rms * 10 ** ((5 if bits < 4 else 7) / 20)
    for _ in range(_ROUNDS):
        size = np.abs(wave)
        wave = np.convolve(wave * np.minimum(1, limit / np.maximum(size, 1e-12)), _band(width), 'same')
        wave *= rms / np.sqrt(np.mean(np.abs(wave) ** 2))
    return wave


def carriers(frame, follows=0):
    """Every symbol's carriers, the preamble first."""
    air, kind = frame.air, frame.kind
    count = draft.SHORT if frame.control else draft.LONG
    bits = fec.encode(kind, frame.payload, frame.version).reshape(-1, kind.bits)
    points = draft.CONSTELLATIONS[kind.bits][bits @ (1 << np.arange(kind.bits)[::-1])]
    data = np.array([c % draft.PILOT_EVERY != 0 and c != air.carriers - 1 for c in range(air.carriers)])
    full = np.arange(count) % draft.FULL_PILOT_EVERY == 0
    grid = np.zeros((draft.PREAMBLE_SYMBOLS + count, air.carriers), complex)
    grid[:draft.PREAMBLE_SYMBOLS, ::2] = np.sqrt(2) * (air.control_preamble if frame.control else air.data_preamble)
    body = grid[draft.PREAMBLE_SYMBOLS:]
    body[:] = air.pilots
    if not frame.control:
        body[np.ix_(full, data)] = (air.chips[air.modes.index(kind), frame.version] * 1j ** follows).reshape(
            full.sum(), -1)
    body[np.ix_(~full, data)] = points.reshape((~full).sum(), -1)
    return grid


def ofdm_wave(frame, follows=0, *, reduced=True):
    """One frame, `TAPER` samples longer than its symbols: the last one's ramp."""
    air = frame.air
    grid = carriers(frame, follows)
    hz = (np.arange(air.carriers) - air.carriers // 2) * RATE / FFT
    turns = np.exp(2j * np.pi * np.outer(hz, np.arange(-PREFIX, FFT + TAPER)) / RATE) / np.sqrt(air.carriers)
    ramp = (1 - np.cos(np.pi * (np.arange(TAPER) + .5) / TAPER)) / 2
    symbols = grid @ turns
    symbols[:, :TAPER] *= ramp
    symbols[:, -TAPER:] *= ramp[::-1]
    wave = np.zeros(PERIOD * len(grid) + TAPER, complex)
    for number, symbol in enumerate(symbols):
        wave[number * PERIOD:(number + 1) * PERIOD + TAPER] += symbol
    return _reduced(wave, frame.kind.bits, air.width) if reduced else wave


# -- a transmission

def wave(frames):
    """Back-to-back frames as complex samples at 8 kHz, an OFDM frame's mean power 1."""
    frames = list(frames)
    out = np.zeros(sum(samples(frame.kind, frame.air) for frame in frames) + TAPER, complex)
    at, data = 0, sum(not frame.control for frame in frames)
    for frame in frames:
        data -= not frame.control
        # What is still to come, as far as the frame can say it.
        follows = 0 if frame.control else min(data, 3)
        one = _tone_wave(frame, follows) if frame.air is None else ofdm_wave(frame, follows)
        out[at:at + len(one)] += one
        at += samples(frame.kind, frame.air)
    return out


def audio(frames, rate, centre=draft.AUDIO_CENTRE_HZ):
    """A transmission as real audio, every frame at its own level and no peak above .95."""
    if rate % RATE:
        raise ValueError(f'the audio rate must be a multiple of {RATE} Hz')
    wide = resample_poly(wave(frames), rate // RATE, 1)
    scale = _TONE_PEAK / 10 ** (draft.TONE_LEVEL_DB / 20)
    return scale * (wide * np.exp(2j * np.pi * centre * np.arange(len(wide)) / rate)).real
