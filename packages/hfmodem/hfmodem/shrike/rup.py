# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR chat Robust Unproto (RUP) beacon: its frame, its waveform, and device-free acquisition.

A PACTOR chat beacon is a RUP beacon followed, `GAP_S` after it ends,
by a P1 beacon envelope carrying the same call, tag and locator. The frame is
the 72-bit `((call·256 + tag)·20250001 + locator)·8 + x`, the layout byte 9
and a CRC-16/CCITT-FALSE. K=9 tail-biting coding and a 12x16 interleave give
192 bits, sent after a reference chirp and 64 prefix bits as DBPSK over
96-chip chirps at 18.75 Bd, centred on 1500 Hz.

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
from scipy.fft import fft, ifft, next_fast_len

from . import comb
from .coding import CODE_K9, crc16, viterbi_decode
from .p4rx import RRC_TAPS
from .pchat_unproto import BeaconTag, beacon_tag, check_char

FS = 12000
RATE = 6000
L = 320
SYMBOLS = 257
PREFIX = np.unpackbits(np.frombuffer(bytes.fromhex('121d12e2121ded1d'), np.uint8))
SIGNS = 1.0 - 2 * PREFIX
EVEN = np.ones(len(SIGNS))
PHASES = np.r_[1., np.cumprod(SIGNS)]
ALPHABET = ' 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
NO_LOCATOR = 20250000
#: X is stable per station and its meaning is unknown; KJ5XF and KH7JF send 1,
#: so we send what they do.
X = 1
#: RUP end to P1 beacon start: heard at 0.68-0.88 s, 0.79 s on average; a
#: message lead's end to its P1 copy, 0.74-0.84 s from NC3Z on 12-12 and 12-19.
GAP_S = .8
SECONDS = SYMBOLS * L / RATE
BEACON = re.compile(rb'<1\|([A-Z0-9]{3,7})\|([0-9][A-P])\|([A-R]{2}[0-9]{2}[A-X]{2})?\|(.)>')


def frame(call: str, tag: str, locator: str | None = None, x: int = X) -> bytes:
    """The 12-byte beacon frame for a P1 beacon's call, aux tag and six-character locator."""
    if not re.fullmatch(r'[A-Z0-9]{3,7}', call) or beacon_tag(tag) is None or not 0 <= x < 8:
        raise ValueError('a RUP beacon carries a 3-7 character call, a rank-letter tag and a 3-bit X')
    value = 0
    for ch in call.ljust(7):
        value = value * 37 + ALPHABET.index(ch)
    loc = NO_LOCATOR
    if locator:
        if not re.fullmatch(r'[A-R]{2}[0-9]{2}[A-X]{2}', locator):
            raise ValueError('a RUP locator is six Maidenhead characters')
        loc = 0
        for ch, base, radix in zip(locator, 'AA00AA', (18, 18, 10, 10, 25, 25)):
            loc = loc * radix + ord(ch) - ord(base)
    value = ((value * 256 + ((ord(tag[1]) - 65) << 4 | int(tag[0]))) * 20250001 + loc) * 8 + x
    data = value.to_bytes(9, 'big') + b'\x09'
    return data + crc16(data, 'ccitt-false').to_bytes(2, 'big')


def beacon_frame(data: bytes) -> bytes | None:
    """The RUP frame that goes ahead of `data` when `data` is one checked PACTOR chat beacon envelope."""
    match = BEACON.fullmatch(data)
    if match is None or check_char(data[1:-3]) != match[4]:
        return None
    call, tag, locator = (g and g.decode('ascii') for g in match.groups()[:3])
    return frame(call, tag, locator)


def air_bits(raw: bytes) -> np.ndarray:
    """`raw` K=9 tail-biting coded and interleaved, one row per byte, in air order."""
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))
    coded = CODE_K9.encode(np.r_[bits[-8:], bits], terminate=False)[16:]
    return coded.reshape(len(raw), 16).T.ravel()


def chirped(phases: np.ndarray, fs: int, chips: int = 96) -> np.ndarray:
    """One shaped `chips`-chip chirp per symbol phase, as unit-RMS complex baseband at `fs`."""
    chips = (phases[:, None] * np.exp(-1j * np.pi * np.arange(chips)**2 / chips)).ravel()
    shaped = signal.upfirdn(RRC_TAPS, chips, up=16)
    shaped = np.pad(shaped, (0, 64))[64:64 + len(chips) * 16]
    z = signal.resample_poly(shaped, fs, 1800 * 16)
    return z / np.sqrt(np.mean(abs(z)**2))


def baseband(raw: bytes, fs: int) -> np.ndarray:
    """`raw` as unit-RMS complex baseband at `fs`, from its reference chirp to its last."""
    return chirped(np.r_[1., np.cumprod(1. - 2 * np.r_[PREFIX, air_bits(raw)])], fs)


def centred(z: np.ndarray, fs: int) -> np.ndarray:
    """Complex baseband as USB audio centred on 1500 Hz."""
    return np.real(z * np.exp(2j * np.pi * 1500 * np.arange(len(z)) / fs))


def waveform(raw: bytes, fs: int = 48000) -> np.ndarray:
    """`raw` as USB audio centred on 1500 Hz; the keying path sets its level."""
    return centred(baseband(raw, fs), fs)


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
        chars.append(ALPHABET[digit])
    name = ''.join(reversed(chars))
    metadata = beacon_tag(f'{tag & 15}{chr(65 + (tag >> 4))}')
    grid = None
    if loc != NO_LOCATOR:  # Spare mixed-radix value advertises no locator.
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


@lru_cache(maxsize=2)
def _template(n=96):
    """One shaped `n`-chip reference chirp at `RATE`."""
    chips = np.exp(-1j * np.pi * np.arange(n)**2 / n)
    impulses = np.zeros(n * 16, complex)
    impulses[::16] = chips
    taps = np.zeros(len(impulses))
    taps[:len(RRC_TAPS)] = RRC_TAPS
    shaped = np.fft.ifft(np.fft.fft(impulses) * np.fft.fft(taps))
    return signal.resample(np.roll(shaped, -64), n * RATE // 1800)


def _moving(x, n):
    total = np.r_[0, np.cumsum(x)]
    return total[n:] - total[:-n]


def _body(soft, rows=12):
    """The `rows`-byte frame behind the prefix's 64 soft decisions, when its CRC checks."""
    n = 8 * rows
    raw = soft[64:64 + 2 * n].reshape(16, rows).T.ravel()
    # Middle-copy traceback removes the unknown boundary state. Agreement of
    # the two interior cycles enforces a closed path before the CRC gate.
    bits = viterbi_decode(np.tile(raw, 4), CODE_K9, terminated=False)
    if not np.array_equal(bits[n:2 * n], bits[2 * n:3 * n]):
        return None
    blob = np.packbits(bits[n:2 * n]).tobytes()
    if crc16(blob[:-2], 'ccitt-false') != int.from_bytes(blob[-2:], 'big'):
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


def _analytic(x, fs):
    """Real `fs` audio as complex baseband about 1500 Hz at `RATE`."""
    if fs != FS:
        x = signal.resample_poly(x, 1, fs // FS)
    z = signal.hilbert(x)
    z *= np.exp(-2j * np.pi * 1500 * np.arange(len(z)) / FS)
    return signal.resample_poly(z, 1, 2)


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
    z = _analytic(x, fs)
    d = _moving(z[L:] * z[:-L].conj(), L)
    power = _moving(abs(z)**2, L)
    den = np.sqrt(np.maximum(power[L:] * power[:-L], 0))
    numerator = comb.correlate(d, SIGNS, L)
    scale = comb.correlate(den, EVEN, L)
    score = abs(numerator) / np.maximum(scale, 1e-20)
    score = score[:len(z) - SYMBOLS * L + 1]
    candidates = []
    peaks, _ = signal.find_peaks(np.r_[0, score, 0], height=.18, distance=L)
    candidates.extend((float(score[i-1]), int(i-1), float(np.angle(numerator[i-1]))) for i in peaks)
    # The shaped filter supplies processing gain when adjacent-chirp products
    # are noise dominated. Coarse carrier spacing exploits chirp delay/frequency
    # ambiguity; the coherent fit below resolves timing across symbol edges.
    n = next_fast_len(len(z))
    spectrum = fft(z, n)
    for coarse in range(-900, 901, 300):
        model = _template() * np.exp(2j * np.pi * coarse * np.arange(L) / RATE)
        c = ifft(spectrum * fft(model, n).conj())[:len(z) - L + 1]
        delta = c[L:] * c[:-L].conj()
        num = comb.correlate(delta, SIGNS, L)
        norm = comb.correlate(abs(delta), EVEN, L)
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
    """Bounded overlapping windows with explicit sample ownership and epochs.

    `observe` reads one window: RUP beacons, or `pchat_lead.observe`."""

    def __init__(self, *, source='', fs=FS, observe=observe):
        if fs not in (FS, 48000):
            raise ValueError('RUP sample rate must be 12000 or 48000 Hz')
        self.fs = fs
        self._observe = observe
        self.source = source
        self.epoch = 0
        self.stats = Stats()
        self._buf = np.empty(0)
        self._base = 0
        self._end = None
        self._seen = []

    def _scan(self):
        started = time.monotonic()
        found = self._observe(self._buf, self.fs, first_sample=self._base, source=self.source, epoch=self.epoch)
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
