# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The discovery frame, which carries the negotiation capsule over a legacy link."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .acquire import Correlator, erlang_threshold, running_mean
from .code import DotNetRandom, discovery_code
from .demod import analytic, interpolate, mix, tone_llr
from .formats import SAMPLE_RATE
from .waveform import crossfade
from .wire import _crc

SPREAD, TONES, PENDING = 30, 21, 55
MODES = (SPREAD, TONES, PENDING)
_NEGOTIATION = 0xf1
_TONE = 128
_BINS = np.array([6, 9, 13, 16, 19, 23, 26])
_SYMBOLS, _PREFIX = 47, 32
_FSK = {TONES: (256, 4), PENDING: (1024, 5)}


@lru_cache(maxsize=None)
def preamble(mode: int) -> np.ndarray:
    draw = DotNetRandom(mode * 0x6d + 0x16381)
    order = list(range(16))
    for n in range(16, 1, -1):
        j = int(draw.sample() * n)
        order[n - 1], order[j] = order[j], order[n - 1]
    n = np.arange(_TONE)
    once = np.concatenate([np.sqrt(2) * np.sin(2 * np.pi * (p + 8) * n / _TONE) for p in order])
    return np.tile(once, 4 if mode == PENDING else 1)


@lru_cache(maxsize=None)
def _grid():
    draw = DotNetRandom(731)
    pairs = [[1 - 2 * int(2 * draw.sample()) for _ in range(2)] for _ in _BINS]
    reference = np.array([a + 1j * b for a, b in pairs]) / np.sqrt(2)
    known = np.zeros((_SYMBOLS, 7), dtype=bool)
    known[[0, 1, -2, -1]] = True
    phase = (np.arange(_SYMBOLS) - 2) % 8
    even = np.arange(7) % 2 == 0
    inner = slice(2, _SYMBOLS - 2)
    known[inner] = (np.where((phase == 0)[:, None], even, False)
                    | np.where((phase == 1)[:, None], ~even, False))[inner]
    value = np.where(known, 1.5, 1.) * reference
    row, carrier = np.nonzero(~known)
    known[row[256:], carrier[256:]] = True
    return known, value, row[:256], carrier[:256]


@lru_cache(maxsize=None)
def _whitening(mode: int) -> tuple[np.ndarray, np.ndarray]:
    state = (mode * 8 + 8) & 0x7a28 | 0x5d3
    bits = np.empty(512, dtype=np.uint8)
    for i in range(512):
        bits[i] = state & 1
        state = state >> 1 | ((state ^ state >> 1) & 1) << 14
    return bits, 2053 * np.arange(512) % 512


def pack(mode: int, session: int, capsule: bytes) -> bytes:
    if len(capsule) != 18:
        raise ValueError('a capsule is 18 bytes')
    body = struct.pack('<H5xHB', session, 18, _NEGOTIATION) + capsule
    return body + struct.pack('<I', _crc(mode, body))


def coded_bits(mode: int, word: bytes) -> np.ndarray:
    white, place = _whitening(mode)
    code = discovery_code().encode(np.unpackbits(np.frombuffer(word, dtype=np.uint8)))
    out = np.empty(512, dtype=np.uint8)
    out[place] = white[place] ^ code
    return out


def render(mode: int, word: bytes, *, shape: bool = True) -> np.ndarray:
    bits = coded_bits(mode, word)
    if mode == SPREAD:
        known, value, row, carrier = _grid()
        cells = value.copy()
        pair = 1. - 2. * bits.reshape(-1, 2)
        cells[row, carrier] = (pair[:, 0] + 1j * pair[:, 1]) / np.sqrt(2)
        n = np.arange(_TONE)
        wave = np.sqrt(2 / 7) * (cells @ np.exp(2j * np.pi * _BINS[:, None] * n / _TONE)).real
        body = np.concatenate((wave[:, -_PREFIX:], wave), axis=1).ravel()
        if shape:
            crossfade(body, _TONE, _PREFIX, 8)
    else:
        length, per = _FSK[mode]
        padded = np.pad(bits, (0, -512 % per)).reshape(-1, per)
        tones = padded @ (1 << np.arange(per)) + length // 8 - (1 << per) // 2
        n = np.arange(length)
        body = np.sqrt(2) * np.sin(2 * np.pi * (tones[:, None] * n % length) / length).ravel()
    return np.concatenate((preamble(mode), body))


def samples(mode: int) -> int:
    return {SPREAD: 9568, TONES: 34816, PENDING: 113664}[mode]


@dataclass(frozen=True)
class Discovery:
    mode: int
    session: int
    capsule: bytes
    start: int
    hz: float
    snr: float


def unpack(mode: int, word: bytes) -> tuple[int, bytes] | None:
    if _crc(mode, word[:28]) != int.from_bytes(word[28:], 'little'):
        return None
    session, length, kind = struct.unpack('<H5xHB', word[:10])
    return (session, word[10:28]) if (length, kind) == (18, _NEGOTIATION) else None


def _soft(mode: int, x: np.ndarray) -> tuple[np.ndarray, float]:
    if mode == SPREAD:
        known, value, row, carrier = _grid()
        step = _TONE + _PREFIX
        early = 8
        index = step * np.arange(_SYMBOLS)[:, None] + _PREFIX - early + np.arange(_TONE)
        y = np.fft.fft(x[index], axis=1)[:, _BINS] * np.exp(2j * np.pi * _BINS * early / _TONE)
        seen = np.where(known, y / value, 0)
        noise = float(np.mean(np.abs(seen[1] - seen[0]) ** 2) / 2
                      + np.mean(np.abs(seen[-1] - seen[-2]) ** 2) / 2) / 2
        total = float(np.mean(np.abs(seen[known]) ** 2))
        noise = float(np.clip(noise, total * 1e-4, total)) + 1e-12
        channel, error = interpolate(y, known, value, noise, spacing=310.)
        h = channel[row, carrier]
        z = y[row, carrier] * h.conj() / np.maximum(error[row, carrier], 1e-20) * 2 * np.sqrt(2)
        snr = 10 * np.log10(max(float(np.mean(np.abs(channel) ** 2) / np.mean(error)), 1e-3))
        return np.clip(np.column_stack((z.real, z.imag)).ravel(), -30, 30), snr
    length, per = _FSK[mode]
    count = -(-512 // per)
    seg = x[:count * length].reshape(count, length)
    base = length // 8 - (1 << per) // 2
    energy = np.abs(np.fft.fft(seg, axis=1)[:, base:base + (1 << per)]) ** 2
    llr = tone_llr(energy, per).reshape(count, per)[:, ::-1]
    top = energy.max(axis=1)
    rest = (energy.sum(axis=1) - top) / ((1 << per) - 1)
    ratio = max(float(top.mean() / max(rest.mean(), 1e-30)) - 3, 1e-3)
    return (np.clip(llr.ravel()[:512], -30, 30),
            10 * np.log10(ratio * SAMPLE_RATE / length / 2000))


class DiscoveryReceiver:
    def __init__(self) -> None:
        self._bank = {m: Correlator(analytic(preamble(m)[:2048]), 2) for m in MODES}
        self.restart(0)

    def restart(self, at: int) -> None:
        self._x = np.empty(0, dtype=np.float32)
        self._base = at
        self._next = dict.fromkeys(MODES, at)
        self._hits: list[tuple[int, float, int, float]] = []
        self.busy_until = 0

    @property
    def busy(self) -> bool:
        return self._base + len(self._x) < self.busy_until

    def push(self, audio: np.ndarray, at: int) -> list[Discovery]:
        end = self._base + len(self._x)
        if at != end:
            if at < end or at > end + SAMPLE_RATE:
                self.restart(at)
            else:
                self._x = np.pad(self._x, (0, at - end))
        self._x = np.concatenate((self._x, np.asarray(audio, dtype=np.float32)))
        end = self._base + len(self._x)
        for mode in MODES:
            self._search(mode, end)
        out = []
        keep = []
        for hit in sorted(self._hits):
            start, hz, mode, _ = hit
            if out and start < out[-1].start + samples(out[-1].mode) - 256:
                continue
            if end < start + samples(mode) + 16:
                keep.append(hit)
                continue
            got = self._read(start, hz, mode)
            if got is not None:
                out.append(got)
        self._hits = keep
        self.busy_until = max([h[0] + samples(h[2]) for h in keep if h[3] > 1.5], default=0)
        floor = min([h[0] for h in keep] + list(self._next.values())) - 2048
        if floor - self._base > SAMPLE_RATE:
            self._x = self._x[floor - self._base:]
            self._base = floor
        return out

    def _search(self, mode: int, end: int) -> None:
        repeats = 4 if mode == PENDING else 1
        span = 2048 * repeats
        start = self._next[mode]
        count = end - start - span
        if count < 1200:
            return
        c = self._bank[mode].run(self._x[start - self._base:end - self._base], start)
        power = np.abs(c) ** 2
        level = running_mean(power, 1024)
        level = np.maximum(level, level.mean() * 1e-3 + 1e-30)
        ratio = power / level
        total = sum(ratio[:, 2048 * i:2048 * i + count] for i in range(repeats))
        limit = erlang_threshold(repeats, 1e-7)
        best = total.max(axis=0)
        for i in np.flatnonzero(best > limit):
            if best[i] < best[max(0, i - 48):i + 49].max():
                continue
            row = int(total[:, i].argmax())
            hz = float(self._bank[mode].offsets[row])
            if repeats > 1:
                turn = sum(c[row, i + 2048 * j].conj() * c[row, i + 2048 * (j + 1)]
                           for j in range(repeats - 1))
                turn *= np.exp(2j * np.pi * hz * -2048 / SAMPLE_RATE)
                hz += float(np.angle(turn)) / (2 * np.pi * 2048 / SAMPLE_RATE)
            else:
                around = total[max(row - 1, 0):row + 2, i]
                if len(around) == 3:
                    a, b, d = np.sqrt(around)
                    bend = a - 2 * b + d
                    step = self._bank[mode].offsets[1] - self._bank[mode].offsets[0]
                    if bend < 0:
                        hz += float(np.clip(.5 * (a - d) / bend, -.5, .5) * step)
            self._hits.append((start + int(i), hz, mode, float(best[i] / limit)))
        self._next[mode] = start + count - 48
        unique = []
        for h in sorted(self._hits, key=lambda h: -h[3]):
            if not any(h[2] == s[2] and abs(h[0] - s[0]) < 48 for s in unique):
                unique.append(h)
        self._hits = unique

    def _read(self, start: int, hz: float, mode: int) -> Discovery | None:
        body = start - self._base + len(preamble(mode))
        size = samples(mode) - len(preamble(mode))
        lo = max(body - 256, 0)
        x = analytic(self._x[lo:body + size + 256])
        x = mix(x, hz, lo + self._base)[body - lo:]
        x = np.pad(x, (0, max(0, size - len(x))))
        llr, snr = _soft(mode, x)
        white, place = _whitening(mode)
        bits = discovery_code().decode((llr * (1 - 2. * white))[place])
        if bits is None:
            return None
        fields = unpack(mode, np.packbits(bits).tobytes())
        if fields is None:
            return None
        return Discovery(mode, *fields, start, hz, snr)
