# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The signal FT8 and JS8 share: 79 symbols of eight tones, a Costas array at each end and the middle.

The receiver follows the outline in section 6 of Franke, Somerville and Taylor, "The FT4
and FT8 Communication Protocols", QEX, July/August 2020: block detection over one, two
and three symbols, then two decoders, then subtraction. All the candidates of a pass go
through the arithmetic together.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter
from scipy.special import erf

from hfmodem.harrier.ldpc import N, Code
from hfmodem.harrier.window import RATE, Window, pieces

SYMBOLS = 79
SYNC_AT = np.concatenate([np.arange(7) + start for start in (0, 36, 72)])
DATA_AT = np.concatenate([np.arange(7, 36), np.arange(43, 72)])

#: How many of the 21 sync symbols' worth of power makes a candidate; noise gives three.
SYNC_MIN = 6.5
#: How many must then be the strongest of their eight tones. On 36 off-air recordings, asking
#: for 8 lost a decode that fewer keep, and asking for none only took longer.
SYNC_HITS = 6
MAX_CANDIDATES = 200
#: Standard deviation given to the soft bits. Simulated signals near the threshold decode alike
#: from 1.5 to 6, to within two in a hundred, and off-air recordings from 3 to 6.
SOFT_SCALE = 4.0
PASSES = 3
#: Ordered-statistics decoding is for candidates this well synchronised, and its
#: answer stands when it contradicts no more than this share of the soft weight.
DEEP_SYNC = 6.0
DEEP_TRIES = 40
DEEP = 10
DEEP_DISTANCE = 0.068

_PER = 32


@dataclass(frozen=True)
class Found:
    """`said` is what the reader made of the `word`; `start` counts baseband samples."""
    said: Any
    word: np.ndarray
    tones: np.ndarray
    hz: float
    start: int


@dataclass(frozen=True)
class Heard:
    said: Any
    word: np.ndarray
    snr_db: float
    hz: float
    dt_s: float
    tones: np.ndarray


@dataclass(frozen=True)
class Signal:
    """One kind of eight-tone transmission.

    `costas` has the three sync arrays, and `mapping` the tone for each three bits.
    `parity_first` sends the parity bits in the first half. `smoothed` slides from tone
    to tone along a Gaussian pulse; otherwise the frequency steps.
    """
    slot_s: float
    start_s: float
    symbol_s: float
    costas: tuple[tuple[int, ...], ...]
    mapping: tuple[int, ...]
    code: Code
    parity_first: bool
    smoothed: bool
    earliest_s: float = -2.0
    latest_s: float = 3.0

    @property
    def spacing_hz(self) -> float:
        return 1 / self.symbol_s

    @property
    def duration_s(self) -> float:
        return SYMBOLS * self.symbol_s

    @cached_property
    def _sync(self) -> np.ndarray:
        return np.concatenate(self.costas)

    @cached_property
    def _sent(self) -> np.ndarray:
        """Which bit of the codeword each bit on the air is."""
        return (np.arange(N) + self.code.k * self.parity_first) % N

    def symbols(self, bits: np.ndarray) -> np.ndarray:
        """The 79 tones that carry the code's message bits."""
        out = np.empty(SYMBOLS, dtype=np.int64)
        out[SYNC_AT] = self._sync
        out[DATA_AT] = np.array(self.mapping)[
            self.code.encode(bits)[self._sent].reshape(-1, 3) @ (4, 2, 1)]
        return out

    def phase(self, tones: np.ndarray, rate: float) -> np.ndarray:
        """Turns of the waveform's phase, less its carrier, at every sample."""
        per = round(self.symbol_s * rate)
        if not self.smoothed:
            return np.cumsum(np.repeat(tones, per).astype(float)) / per
        # A Gaussian-smoothed pulse per symbol adds up to one smoothed step at each symbol
        # boundary, so each sample's frequency depends only on the boundary it is nearest.
        t = (np.arange(len(tones) * per) + 0.5) / per
        edge = np.round(t).astype(np.int64)
        held = np.concatenate([tones[:1], tones, tones[-1:]]).astype(float)
        step = (1 + erf(np.pi * np.sqrt(2 / np.log(2)) * 2 * (t - edge))) / 2
        return np.cumsum(held[edge] + (held[edge + 1] - held[edge]) * step) / per

    def _ramped(self, x: np.ndarray, rate: float) -> np.ndarray:
        n = round(self.symbol_s / 8 * rate)
        ramp = (1 - np.cos(np.pi * (np.arange(n) + 0.5) / n)) / 2
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
        return x

    def waveform(self, tones: np.ndarray, hz: float, rate: int) -> np.ndarray:
        """The audio of a transmission at unit amplitude, its lowest tone at `hz`."""
        phase = self.phase(tones, rate)
        return self._ramped(np.cos(2 * np.pi * (phase + hz * np.arange(len(phase)) / rate)), rate)

    @cached_property
    def _window(self) -> Window:
        return Window(seconds=self.slot_s + 5, lead_s=2.0, base=_PER / self.symbol_s, per=_PER)

    def _power(self, spectrum: np.ndarray, top_hz: float) -> np.ndarray:
        """Power every quarter symbol and every half tone, up to `top_hz`."""
        frame = round(self.symbol_s * RATE)
        audio = fft.irfft(spectrum, self._window.n)
        frames = np.lib.stride_tricks.sliding_window_view(audio, frame)[::frame // 4]
        bins = round(top_hz / self.spacing_hz * 2) + 16
        out = fft.rfft(frames, 2 * frame, axis=1)[:, :bins]
        return out.real ** 2 + out.imag ** 2

    def _candidates(self, power: np.ndarray, low_hz: float, high_hz: float) -> tuple[np.ndarray, ...]:
        """Start times and frequencies where the Costas arrays stand out, best first."""
        hop_s, step_hz = self.symbol_s / 4, self.spacing_hz / 2
        first = max(round((self._window.lead_s + self.start_s + self.earliest_s) / hop_s), 0)
        count = min(round((self.latest_s - self.earliest_s) / hop_s) + 1,
                    len(power) - first - 4 * (SYMBOLS - 1))
        low, high = round(low_hz / step_hz), round(high_hz / step_hz)
        # Each symbol counts for its share of the power in the seven tones, so that no one
        # symbol of a strong neighbour can carry the sum.
        band = [power[:, 2 * tone + low:2 * tone + high] for tone in range(7)]
        shares = 1 / np.maximum(np.sum(band, axis=0), 1e-20)
        score = np.zeros((count, high - low), dtype=np.float32)
        for at, tone in zip(SYNC_AT, self._sync):
            rows = slice(first + 4 * at, first + 4 * at + count)
            score += band[tone][rows] * shares[rows]
        peaks = (score == maximum_filter(score, (7, 3))) & (score > SYNC_MIN)
        t, f = np.nonzero(peaks)
        order = np.argsort(-score[t, f])[:MAX_CANDIDATES]
        return (first + t[order]) * hop_s, (low + f[order]) * step_hz, score[t, f][order]

    @property
    def _fine_hz(self) -> float:
        return 0.08 * self.spacing_hz

    @cached_property
    def _templates(self) -> tuple[np.ndarray, np.ndarray]:
        """The Costas arrays at baseband, over the frequencies a candidate may be off by."""
        base = self._window.base
        offsets = np.arange(-4, 5) * self._fine_hz
        phases = np.array([self.phase(np.array(array), base) for array in self.costas])
        turns = phases[:, None] + offsets[:, None] * np.arange(phases.shape[1]) / base
        return offsets, np.exp(-2j * np.pi * turns).astype(np.complex64)

    def _refine(self, base: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The start sample and frequency offset where the three Costas arrays correlate best."""
        offsets, templates = self._templates
        shifts = np.arange(-5, 6)
        start = np.round(t * self._window.base).astype(np.int64)
        at = start[:, None, None] + np.array([0, 36, 72])[:, None] * _PER + shifts
        got = pieces(base, at, 7 * _PER) @ templates.transpose(0, 2, 1)
        score = (got.real ** 2 + got.imag ** 2).sum(axis=1)
        best = score.reshape(len(base), -1).argmax(axis=1)
        shift, offset = np.divmod(best, len(offsets))
        return start + shifts[shift], offsets[offset]

    def _tones(self, base: np.ndarray, start: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """The complex correlation of every symbol with each of the eight tones."""
        turns = offset[:, None] * np.arange(base.shape[1]) / self._window.base
        level = base * np.exp(-2j * np.pi * turns).astype(np.complex64)
        each = pieces(level, start[:, None] + np.arange(SYMBOLS) * _PER, _PER)
        return fft.fft(each, axis=2)[:, :, :8]

    @cached_property
    def _blocks(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for size in (1, 2, 3):
            values = np.arange(8 ** size)
            triads = values[:, None] >> 3 * np.arange(size - 1, -1, -1) & 7
            bits = values[:, None] >> np.arange(3 * size - 1, -1, -1) & 1
            out[size] = np.array(self.mapping)[triads], bits.astype(bool)
        return out

    def _soft(self, data: np.ndarray, size: int) -> np.ndarray:
        """Soft bits of the codeword, from noncoherent detection over blocks of `size` symbols.

        Blocks stay inside one half of the message; the last of a half overlaps the one
        before it and speaks only for the symbols that one leaves.
        """
        tones, bits = self._blocks[size]
        starts = [min(s, 29 - size) + half for half in (0, 29) for s in range(0, 29, size)]
        total = data[:, starts][:, :, tones[:, 0]]
        for k in range(1, size):
            total = total + data[:, np.add(starts, k)][:, :, tones[:, k]]
        size2 = np.abs(total)
        out = np.empty((len(data), 58, 3), dtype=np.float32)
        for k in range(size):
            for b in range(3):
                one = bits[:, 3 * k + b]
                out[:, np.add(starts, k), b] = (size2[:, :, one].max(axis=2)
                                                - size2[:, :, ~one].max(axis=2))
        word = np.empty((len(data), N), dtype=np.float32)
        word[:, self._sent] = out.reshape(len(data), N)
        return word / np.maximum(word.std(axis=1, keepdims=True), 1e-12) * SOFT_SCALE

    def _search(self, spectrum: np.ndarray, low_hz: float, high_hz: float,
                read: Callable[[np.ndarray], Any]) -> list[Found]:
        """One pass: every signal the spectrum gives up."""
        t, hz, score = self._candidates(self._power(spectrum, high_hz), low_hz, high_hz)
        if not len(t):
            return []
        base, hz = self._window.baseband(spectrum, hz)
        start, offset = self._refine(base, t)
        tones = self._tones(base, start, offset)
        hits = (np.abs(tones[:, SYNC_AT]).argmax(axis=2) == self._sync).sum(axis=1)
        _, first = np.unique(np.stack([start, np.round((hz + offset) / self._fine_hz)]), axis=1,
                             return_index=True)
        real = np.sort(first[hits[first] >= SYNC_HITS])
        hz, start, score = (hz + offset)[real], start[real], score[real]
        data = _levelled(tones[real][:, DATA_AT])
        found: list[Found] = []

        def keep(k: int, word: np.ndarray) -> bool:
            said = read(word) if word.any() else None
            if said is None:
                return False
            if not self.repeats(word, hz[k], found):
                found.append(Found(said, word, self.symbols(word[:self.code.k]),
                                   float(hz[k]), int(start[k])))
            return True

        left = np.arange(len(data))
        every = np.zeros((len(data), N), dtype=np.float32)
        for size in (1, 2, 3, 0):
            if size:
                soft = self._soft(data[left], size)
                every[left] += soft / 3
            else:
                soft = every[left]
            words, good = self.code.propagate(soft)
            done = np.array([ok and keep(k, w) for k, w, ok in zip(left, words, good)], dtype=bool)
            left = left[~done]
            if not left.size:
                break
        for k in left[score[left] >= DEEP_SYNC][:DEEP_TRIES]:
            word, distance = self.code.ordered(every[k], DEEP)
            if distance <= DEEP_DISTANCE:
                keep(k, word)
        return found

    def repeats(self, word: np.ndarray, hz: float, found: list[Found]) -> bool:
        """The same bits on top of a signal already found are that signal again."""
        return any(abs(f.hz - hz) < 8 * self.spacing_hz and np.array_equal(f.word, word) for f in found)

    def decode(self, audio: np.ndarray, rate: int, read: Callable[[np.ndarray], Any], *,
               start: int = 0, low_hz: float = 100.0, high_hz: float = 3500.0,
               passes: int = PASSES) -> list[Heard]:
        """Every signal in the slot at sample `start` whose codeword `read` makes something of.

        `hz` is the lowest tone, `dt_s` how late the transmission began against its usual
        place, and `snr_db` the signal over the noise in 2500 Hz.
        """
        window = self._window
        spectrum = window.spectrum(np.asarray(audio), rate, start)
        high_hz = min(high_hz, rate / 2 - 9.6 * self.spacing_hz)
        held_s = window.held_s(len(audio), rate, start)
        heard: list[Found] = []
        powers: list[float] = []
        for _ in range(passes):
            fresh = [f for f in self._search(spectrum, low_hz, high_hz, read)
                     if not self.repeats(f.word, f.hz, heard)]
            if not fresh:
                break
            for f in fresh:
                shape = self._ramped(np.exp(2j * np.pi * self.phase(f.tones, window.base)), window.base)
                heard.append(f)
                powers.append(window.take_out(spectrum, shape, f.hz, f.start))
        out = []
        for f, power in zip(heard, powers):
            snr = window.snr_db(spectrum, power, f.hz + 3.5 * self.spacing_hz,
                                max(200, 16 * self.spacing_hz), held_s)
            dt = f.start / window.base - window.lead_s - self.start_s
            out.append(Heard(f.said, f.word, snr, f.hz, dt, f.tones))
        return sorted(out, key=lambda h: h.hz)


def _levelled(data: np.ndarray) -> np.ndarray:
    """Every symbol over the power around it, so a burst or a fade weighs no more than its share."""
    power = (data.real ** 2 + data.imag ** 2).mean(axis=2).reshape(-1, 2, 29)
    around = np.pad(power, ((0, 0), (0, 0), (1, 1)), mode="edge")
    around = around[..., :-2] + around[..., 1:-1] + around[..., 2:]
    return data / np.sqrt(np.maximum(around, 1e-20)).reshape(-1, 58, 1)
