# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Device-free receive-only SCS Robust Unproto beacon acquisition.

Adjacent-chirp correlation acquires the fixed differential prefix without a
carrier grid. A coherent shaped-chirp fit estimates the carrier, subject to
18.75 Hz timing/frequency ambiguities under channel coloration. Input is mono
USB audio; offsets are relative to 1500 Hz. SNR is an
adjacent-chirp coherence estimate in the admitted audio band, not calibrated
SNR in a 2500 Hz reference bandwidth.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
import time

import numpy as np
from scipy import signal

from .coding import CODE_K9, crc16, viterbi_decode
from .p4rx import RRC_TAPS
from .safecomlink import BeaconTag, beacon_tag

FS = 12000
RATE = 6000
L = 320
SYMBOLS = 257
PREFIX = np.unpackbits(np.frombuffer(bytes.fromhex('121d12e2121ded1d'), np.uint8))
SIGNS = 1.0 - 2 * PREFIX
PHASES = np.r_[1., np.cumprod(SIGNS)]


@dataclass(frozen=True)
class Fields:
    call: str | None
    tag: BeaconTag | None
    locator: str | None
    x: int | None
    reason: str = ''


def decode_fields(raw: bytes) -> Fields:
    """Interpret only the observed beacon layout; retain other frames as raw."""
    if len(raw) != 12:
        raise ValueError('RUP frames contain 12 bytes')
    if raw[9] != 9:
        return Fields(None, None, None, None, 'unknown layout')
    value, x = divmod(int.from_bytes(raw[:9], 'big'), 8)
    value, loc = divmod(value, 20250001)
    call, tag = divmod(value, 256)
    chars = []
    for _ in range(7):
        call, digit = divmod(call, 37)
        chars.append(' 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'[digit])
    name = ''.join(reversed(chars))
    metadata = beacon_tag(f'{tag & 15}{chr(65 + (tag >> 4))}')
    grid = None
    if loc != 20250000:  # Spare mixed-radix value advertises no locator.
        digits = []
        for radix in (25, 25, 10, 10, 18, 18):
            loc, digit = divmod(loc, radix)
            digits.append(digit)
        grid = ''.join(chr(ord(base) + d) for base, d in zip('AA00AA', reversed(digits)))
        if loc or not re.fullmatch(r'[A-R]{2}[0-9]{2}[A-X]{2}', grid):
            return Fields(None, None, None, x, 'field range')
    if call or not re.fullmatch(r'[A-Z0-9]{3,7} *', name) or metadata is None:
        return Fields(None, None, None, x, 'field range')
    return Fields(name.rstrip(), metadata, grid, x)


@dataclass(frozen=True)
class Observation:
    raw: bytes
    fields: Fields
    first_sample: int
    end_sample: int
    frequency_offset: float
    snr_db: float
    source: str = ''
    epoch: int = 0

    @property
    def call(self):
        return self.fields.call

    @property
    def tag(self):
        return self.fields.tag

    @property
    def locator(self):
        return self.fields.locator

    @property
    def x(self):
        return self.fields.x

    def render(self):
        if self.call is None:
            return f'RUP raw {self.raw.hex()} ({self.fields.reason}) CRC valid'
        return (f'RUP Beacon {self.call} {self.tag.raw} {self.locator or ""} '
                f'rank {self.tag.rank} services {self.tag.services} X={self.x} '
                f'CRC valid {self.raw.hex()}')


@lru_cache(maxsize=1)
def _template():
    chips = np.exp(-1j * np.pi * np.arange(96)**2 / 96)
    impulses = np.zeros(96 * 16, complex)
    impulses[::16] = chips
    taps = np.zeros(len(impulses))
    taps[:len(RRC_TAPS)] = RRC_TAPS
    shaped = np.fft.ifft(np.fft.fft(impulses) * np.fft.fft(taps))
    return signal.resample(np.roll(shaped, -64), L)


def _moving(x, n):
    total = np.r_[0, np.cumsum(x)]
    return total[n:] - total[:-n]


def _body(soft):
    raw = soft[64:256].reshape(16, 12).T.ravel()
    # Middle-copy traceback removes the unknown boundary state. Agreement of
    # the two interior cycles enforces a closed path before the CRC gate.
    bits = viterbi_decode(np.tile(raw, 4), CODE_K9, terminated=False)
    if not np.array_equal(bits[96:192], bits[192:288]):
        return None
    blob = np.packbits(bits[96:192]).tobytes()
    if crc16(blob[:10], 'ccitt-false') != int.from_bytes(blob[10:], 'big'):
        return None
    return blob


def _fit(z, at, phase):
    residual = phase * RATE / (2 * np.pi * L)
    frequencies = np.arange(-54, 55) * RATE / L
    frequencies = frequencies[np.abs(frequencies + residual) <= 1010]
    t = np.arange(L) / RATE
    fractions = np.tile(np.arange(-.5, .5, .25), len(frequencies))
    frequencies = np.repeat(frequencies, 4)
    templates = np.fft.ifft(np.fft.fft(_template())[None, :] *
                           np.exp(-2j * np.pi * fractions[:, None] * np.fft.fftfreq(L)))
    bank = templates * np.exp(2j * np.pi * frequencies[:, None] * t)
    shifts = np.arange(max(0, at - L), min(len(z) - SYMBOLS * L, at + L) + 1)
    if not len(shifts):
        return None
    corrected = z * np.exp(-2j * np.pi * residual * np.arange(len(z)) / RATE)
    means = np.array([(corrected[s:s + 65 * L].reshape(65, L) * PHASES[:, None]).mean(axis=0)
                      for s in shifts])
    scores = abs(means @ bank.conj().T)**2
    positions = shifts[:, None] + fractions
    scores[(positions < 0) | (positions + SYMBOLS * L > len(z))] = -np.inf
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    start, frequency = int(shifts[i]), float(frequencies[j] + residual)
    model = bank[j]
    symbols = corrected[start:start + SYMBOLS * L].reshape(SYMBOLS, L) @ model.conj()
    d = symbols[1:] * symbols[:-1].conj()
    rotation = np.angle(np.sum(d[:64] * SIGNS))
    soft = np.real(d * np.exp(-1j * rotation)) / max(np.median(abs(d[:64])), 1e-20)
    return start + float(fractions[j]), frequency, np.clip(soft, -6, 6)


def observe(samples, fs=FS, *, first_sample=0, source='', epoch=0, max_candidates=8):
    """Scan at most 16 seconds of audio, emitting only CRC-valid frames."""
    x = np.asarray(samples, dtype=float)
    if fs not in (FS, 48000) or x.ndim != 1 or len(x) > 16 * fs:
        raise ValueError('RUP expects up to 16 seconds of mono 12000 or 48000 Hz audio')
    if not isinstance(max_candidates, int) or not 1 <= max_candidates <= 8:
        raise ValueError('RUP candidate budget must be 1..8')
    input_end = first_sample + len(x)
    if len(x) < SYMBOLS * L * fs // RATE or not np.all(np.isfinite(x)):
        return []
    if fs != FS:
        x = signal.resample_poly(x, 1, fs // FS)
    z = signal.hilbert(x)
    z *= np.exp(-2j * np.pi * 1500 * np.arange(len(z)) / FS)
    z = signal.resample_poly(z, 1, 2)
    d = _moving(z[L:] * z[:-L].conj(), L)
    power = _moving(abs(z)**2, L)
    den = np.sqrt(np.maximum(power[L:] * power[:-L], 0))
    kernel = np.zeros(63 * L + 1)
    kernel[::L] = SIGNS
    numerator = signal.fftconvolve(d, kernel[::-1], mode='valid')
    scale = signal.fftconvolve(den, abs(kernel), mode='valid')
    score = abs(numerator) / np.maximum(scale, 1e-20)
    score = score[:len(z) - SYMBOLS * L + 1]
    candidates = []
    peaks, _ = signal.find_peaks(np.r_[0, score, 0], height=.18, distance=L)
    candidates.extend((float(score[i-1]), int(i-1), float(np.angle(numerator[i-1]))) for i in peaks)
    # The shaped filter supplies processing gain when adjacent-chirp products
    # are noise dominated. Coarse carrier spacing exploits chirp delay/frequency
    # ambiguity; the coherent fit below resolves timing across symbol edges.
    for coarse in range(-900, 901, 300):
        model = _template() * np.exp(2j * np.pi * coarse * np.arange(L) / RATE)
        c = signal.fftconvolve(z, model.conj()[::-1], mode='valid')
        delta = c[L:] * c[:-L].conj()
        num = signal.fftconvolve(delta, kernel[::-1], mode='valid')
        norm = signal.fftconvolve(abs(delta), abs(kernel), mode='valid')
        quality = (abs(num) / np.maximum(norm, 1e-20))[:len(score)]
        peaks, _ = signal.find_peaks(np.r_[0, quality, 0], height=.55, distance=L)
        candidates.extend((float(quality[i-1]), int(i-1), float(np.angle(num[i-1]))) for i in peaks)
    out, tried = [], []
    for quality, at, phase in sorted(candidates, reverse=True):
        if any(abs(at - s) < RATE for s in tried):
            continue
        if len(tried) == max_candidates:
            break
        tried.append(at)
        fitted = _fit(z, at, phase)
        if fitted is None:
            continue
        start, frequency, soft = fitted
        if np.count_nonzero((soft[:64] < 0) != PREFIX) > 12:
            continue
        blob = _body(soft)
        if blob is None:
            continue
        coherence = float(np.clip(score[min(max(0, round(start)), len(score)-1)], 1e-6, 1 - 1e-6))
        snr = 10 * np.log10(coherence / (1 - coherence))
        begin = first_sample + round(start * fs / RATE)
        end = begin + SYMBOLS * L * fs // RATE
        if end > input_end:
            continue
        out.append(Observation(blob, decode_fields(blob), begin, end, frequency,
                               float(snr), source, epoch))
    return sorted(out, key=lambda o: o.first_sample)


@dataclass
class Stats:
    windows: int = 0
    observations: int = 0
    acquisition_seconds: float = 0.
    max_scan_seconds: float = 0.


class Collector:
    """Bounded overlapping windows with explicit sample ownership and epochs."""

    def __init__(self, *, source='', fs=FS):
        if fs not in (FS, 48000):
            raise ValueError('RUP sample rate must be 12000 or 48000 Hz')
        self.fs = fs
        self.source = source
        self.epoch = 0
        self.stats = Stats()
        self._buf = np.empty(0)
        self._base = 0
        self._end = None
        self._seen = []

    def _scan(self):
        started = time.monotonic()
        found = observe(self._buf, self.fs, first_sample=self._base, source=self.source, epoch=self.epoch)
        elapsed = time.monotonic() - started
        self.stats.windows += 1
        self.stats.acquisition_seconds += elapsed
        self.stats.max_scan_seconds = max(self.stats.max_scan_seconds, elapsed)
        out = [o for o in found if not any(abs(o.first_sample - s) < self.fs for s in self._seen)]
        self._seen = [s for s in self._seen if s >= self._base - self.fs] + [o.first_sample for o in out]
        self.stats.observations += len(out)
        return out

    def push(self, samples, first_sample, epoch=0):
        x = np.asarray(samples, dtype=float)
        if x.ndim != 1:
            raise ValueError('RUP input must be mono')
        out = []
        if self._end is not None and (self._end != first_sample or self.epoch != epoch):
            out.extend(self.gap())
        if self._end is None:
            self._base, self.epoch = first_sample, epoch
        self._end = first_sample + len(x)
        while len(x):
            n = min(len(x), 16 * self.fs - len(self._buf))
            self._buf = np.concatenate((self._buf, x[:n]))
            x = x[n:]
            if len(self._buf) == 16 * self.fs:
                out.extend(self._scan())
                self._buf = self._buf[2 * self.fs:].copy()
                self._base += 2 * self.fs
        return out

    def flush(self):
        out = self._scan() if len(self._buf) else []
        self._buf = np.empty(0)
        self._base = self._end or 0
        return out

    def gap(self):
        out = self.flush()
        self._end = None
        self._seen.clear()
        return out
