# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""HFDL bursts as audio, both ways.

The receiver looks for the preamble in a stream at two samples a symbol, waits
for the whole burst, and equalizes it with a decision-feedback filter trained on
the known symbols. If ``check`` does not like what comes out, what was decoded is
coded again and used to train the filter over the burst once more.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import upfirdn

from . import code as C

FS = 8000
CARRIER_HZ = 1440.0
ROLLOFF = 0.31
SEARCH_HZ = 80.0
RMS = 0.25

_UP, _DOWN = 40, 9                    # symbols to audio
_RX_UP, _RX_DOWN = 9, 20              # audio to two samples a symbol
_RATE = 2 * C.BAUD
_SPAN = 8                             # symbols of pulse each side


def _pulse(t: np.ndarray) -> np.ndarray:
    """A root-raised-cosine pulse of unit energy, ``t`` in symbols."""
    a = ROLLOFF
    t = np.asarray(t, dtype=float)
    out = np.full(t.shape, 1 + a * (4 / np.pi - 1))
    edge = np.isclose(np.abs(t), 1 / (4 * a))
    out[edge] = a / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * a))
                                  + (1 - 2 / np.pi) * np.cos(np.pi / (4 * a)))
    rest = ~edge & (np.abs(t) > 1e-9)
    x = t[rest]
    out[rest] = ((np.sin(np.pi * x * (1 - a)) + 4 * a * x * np.cos(np.pi * x * (1 + a)))
                 / (np.pi * x * (1 - (4 * a * x) ** 2)))
    return out


@lru_cache(maxsize=None)
def _shaper() -> np.ndarray:
    n = np.arange(-_SPAN * _UP, _SPAN * _UP + 1)
    return _pulse(n / _UP)


@lru_cache(maxsize=None)
def _matched() -> np.ndarray:
    per = FS * _RX_UP / C.BAUD
    n = np.arange(-int(_SPAN * per), int(_SPAN * per) + 1)
    return _pulse(n / per) * _RX_UP / (FS / C.BAUD * _RX_UP)


def modulate(symbols: np.ndarray) -> np.ndarray:
    """Audio for these symbols; the first is centred ``lead`` samples in."""
    base = upfirdn(_shaper(), symbols, up=_UP, down=_DOWN)
    n = np.arange(base.size)
    return np.sqrt(2) * RMS * (base * np.exp(2j * np.pi * CARRIER_HZ / FS * n)).real


lead = _SPAN * _UP // _DOWN


def burst(data: bytes, m: C.Mode) -> np.ndarray:
    return modulate(np.concatenate((-np.ones(C.PREKEY), C.encode(data, m))))


@dataclass
class Burst:
    data: bytes
    mode: C.Mode
    start: float                      # input sample of the first prekey symbol
    freq_hz: float                    # off the nominal carrier
    snr_db: float                     # in 3 kHz, as the equalizer sees it
    good: bool


class _Front:
    """Audio at FS to matched-filtered complex samples, two a symbol."""

    def __init__(self) -> None:
        self.h = _matched()
        self.hold = -(-(self.h.size // _RX_UP + 1) // _RX_DOWN) * _RX_DOWN
        self.buf = np.zeros(self.hold, dtype=complex)
        self.n = 0

    delay = _SPAN * 2                 # output samples from an input to its peak

    def push(self, x: np.ndarray) -> np.ndarray:
        n = np.arange(self.n, self.n + x.size)
        self.n += x.size
        mixed = np.sqrt(2) * x * np.exp(-2j * np.pi * CARRIER_HZ / FS * n)
        self.buf = np.concatenate((self.buf, mixed))
        take = (self.buf.size - self.hold) // _RX_DOWN * _RX_DOWN
        if take <= 0:
            return np.zeros(0, dtype=complex)
        out = upfirdn(self.h, self.buf[:self.hold + take], up=_RX_UP, down=_RX_DOWN)
        at = self.hold * _RX_UP // _RX_DOWN
        self.buf = self.buf[take:]
        return out[at:at + take * _RX_UP // _RX_DOWN]


_NFFT = 8192
_GRID = np.arange(-SEARCH_HZ, SEARCH_HZ + 1, 6.0)
_PAIR = 0.13                          # of a perfect 2, for the two As
_TRIPLE = 0.22                        # of a perfect 3, with M
_AHEAD = 2 * (3 * C.SEQ + 1)
_REACH = 18


def _template(seq: np.ndarray, hz: float) -> np.ndarray:
    out = np.zeros(2 * seq.size - 1, dtype=complex)
    out[::2] = seq * np.exp(2j * np.pi * hz / C.BAUD * np.arange(seq.size))
    return out


@lru_cache(maxsize=None)
def _spectra() -> np.ndarray:
    return np.stack([np.conj(np.fft.fft(_template(C.A, f), _NFFT)) for f in _GRID])


def _energy(y: np.ndarray) -> np.ndarray:
    """Over the 127 symbols from each sample."""
    p = np.concatenate((np.zeros(2), np.abs(y) ** 2))
    for k in (0, 1):
        p[k::2] = np.cumsum(p[k::2])
    return p[2 * C.SEQ:] - p[:-2 * C.SEQ]


class _Filter:
    """Recursive least squares over samples ahead and behind, and symbols known
    or already decided."""

    FORWARD = np.arange(-5, 19)

    def __init__(self, around: np.ndarray, forget: float) -> None:
        self.around = around
        n = self.FORWARD.size + around.size
        self.w = np.zeros(n, dtype=complex)
        self.w[5] = 1.0
        self.p = np.eye(n, dtype=complex) * 10.0
        self.forget = forget

    def out(self, u: np.ndarray) -> complex:
        return self.w @ u

    def learn(self, u: np.ndarray, error: complex, trust: float = 1.0) -> None:
        g = self.p @ u.conj()
        k = g / (self.forget / trust + (u @ g).real)
        self.w += k * error
        self.p -= np.outer(k, u @ self.p)
        self.p /= self.forget


def _equalize(y: np.ndarray, m: C.Mode, known: np.ndarray, sure: bool, forget: float):
    """Every symbol after the prekey, and the noise it came with. ``y`` holds two
    samples a symbol, the first symbol's at 2 * _MARGIN. ``known`` is zero where a
    symbol is not known; ``sure`` says none is zero."""
    behind = np.arange(-9, 0)
    around = np.concatenate((behind, np.arange(1, 10))) if sure else behind
    f = _Filter(around, forget)
    n = known.size
    pad = 9
    s = np.concatenate((np.zeros(pad), known, np.zeros(pad))).astype(complex)
    z = np.empty(n, dtype=complex)
    noise = np.empty(n)
    var = 0.5
    points = C.constellation(m.bits)
    flip = np.ones(n)
    flip[C.PREAMBLE:] = C.frame(C.scramble(m).astype(complex)).real
    forward = 2 * _MARGIN + _Filter.FORWARD
    passes = (range(C.PREAMBLE - 200), range(n))
    for span in passes:
        for k in span:
            u = np.concatenate((y[2 * k + forward], s[k + pad + around]))
            z[k] = v = f.out(u)
            want = known[k]
            if want != 0:
                e = want - v
                var += 0.04 * (abs(e) ** 2 - var)
                f.learn(u, e)
            else:
                w = np.exp(-np.minimum(np.abs(v - flip[k] * points) ** 2 / max(var, 1e-3), 60.0))
                mean = flip[k] * (w @ points) / w.sum()
                s[k + pad] = mean
                size = abs(mean) ** 2
                if size > 0.2:
                    f.learn(u, mean - v, size * size)
            noise[k] = var
    return z, np.maximum(noise, 1e-3)


_MARGIN = 14


class Receiver:
    """Bursts out of a stream of audio at FS. ``check`` says whether the octets of
    one are good."""

    def __init__(self, check=lambda data: True) -> None:
        self.check = check
        self.front = _Front()
        self.y = np.zeros(0, dtype=complex)
        self.at = 0                   # of y[0], in output samples
        self.next = 2 * _MARGIN       # where to look from
        self.found: list = []

    def push(self, x: np.ndarray) -> list[Burst]:
        self.y = np.concatenate((self.y, self.front.push(np.asarray(x, dtype=float))))
        out = []
        while (hit := self._hunt()) is not None:
            start, f, m = hit
            need = start + 2 * (m.symbols - C.PREKEY + _MARGIN)
            if need > self.at + self.y.size:
                break
            b = self._read(start, f, m)
            self.next = need - 4 * _MARGIN if b.good else start + 2 * C.SEQ
            self.found.clear()
            out.append(b)
        drop = min(self.next, self.found[0][0] if self.found else self.next) - 2 * _MARGIN - self.at
        if drop > 0:
            self.y, self.at = self.y[drop:], self.at + drop
        return out

    def flush(self) -> list[Burst]:
        return self.push(np.zeros(5 * FS))

    def _hunt(self):
        """The first preamble not yet read, if all of it is here."""
        if self.found:
            return self.found[0]
        while self.at + self.y.size - self.next >= _AHEAD + 2 * C.SEQ + _NFFT // 4:
            lo = self.next - self.at
            y = self.y[lo:lo + _NFFT]
            here = y.size - _AHEAD
            spectrum = np.fft.fft(y, _NFFT)
            c = np.abs(np.fft.ifft(spectrum * _spectra(), axis=1)[:, :here + 2 * C.SEQ]) ** 2
            c /= C.SEQ * np.maximum(_energy(y)[:here + 2 * C.SEQ], 1e-12)
            pair = c[:, :here] + c[:, 2 * C.SEQ:]
            best = pair.max(axis=0)
            over = np.flatnonzero(best > _PAIR)
            if not over.size:
                self.next += here
                continue
            first = over[0]
            if here - first < 2 * C.SEQ and self.at + self.y.size < self.next + _NFFT:
                return None
            near = best[first:first + 2 * C.SEQ]
            n = first + int(np.argmax(near))
            hit = self._name(self.next + n, _GRID[int(np.argmax(pair[:, n]))], best[n])
            if hit is None:
                self.next += n + 1 if near.size == 2 * C.SEQ or n < here - 1 else max(n, 1)
                continue
            self.found.append(hit)
            return hit
        return None

    def _cut(self, start: int, count: int) -> np.ndarray:
        lo = start - self.at
        return self.y[lo:lo + count]

    def _name(self, start: int, f: float, pair: float):
        """The mode, a closer frequency, or None if this is no preamble."""
        y = self._cut(start, 2 * (C.PREAMBLE + 1))
        if y.size < 2 * C.PREAMBLE:
            return None
        a = [np.vdot(_template(C.A, f), y[k:k + 2 * C.SEQ - 1]) for k in (0, 2 * C.SEQ)]
        f += np.angle(a[1] * np.conj(a[0]) * np.exp(-2j * np.pi * f * C.SEQ / C.BAUD)) \
            * C.BAUD / (2 * np.pi * C.SEQ)
        turned = y[:2 * C.PREAMBLE:2] * np.exp(-2j * np.pi * f / C.BAUD * np.arange(C.PREAMBLE))
        named = turned[2 * C.SEQ:3 * C.SEQ]
        scale = C.SEQ * np.sum(np.abs(named) ** 2) + 1e-12
        scores = [abs(np.vdot(C.preamble(m)[2 * C.SEQ:3 * C.SEQ], named)) ** 2 / scale for m in C.MODES]
        k = int(np.argmax(scores))
        if pair + scores[k] < _TRIPLE or scores[k] < 0.03:
            return None
        head = C.preamble(C.MODES[k])
        spectrum = np.abs(np.fft.fft(turned * head, 1 << 15))
        hz = np.fft.fftfreq(1 << 15, 1 / C.BAUD)
        close = np.abs(hz) < 6
        f += hz[close][int(np.argmax(spectrum[close]))]
        return start + self._first_path(start, head, f), f, C.MODES[k]

    def _first_path(self, start: int, head: np.ndarray, f: float) -> int:
        """How far before ``start`` the first path worth having begins."""
        reach = min(_REACH, start - 2 * _MARGIN - self.at)
        if reach <= 0:
            return 0
        y = self._cut(start - reach, 2 * head.size + 2 * reach)
        turn = head * np.exp(2j * np.pi * f / C.BAUD * np.arange(head.size))
        power = np.array([abs(np.vdot(turn, y[k:k + 2 * head.size:2])) ** 2 for k in range(2 * reach)])
        return int(np.argmax(power > max(0.2 * power.max(), 8 * np.median(power)))) - reach + 1 \
            if power.max() > 8 * np.median(power) else 0

    def _read(self, start: int, f: float, m: C.Mode) -> Burst:
        n = m.symbols - C.PREKEY
        y = self._cut(start - 2 * _MARGIN, 2 * (n + 2 * _MARGIN))
        y = y * np.exp(-2j * np.pi * f / _RATE * (np.arange(y.size) - 2 * _MARGIN))
        head = C.preamble(m)
        gain = np.vdot(head, y[2 * _MARGIN:][:2 * C.PREAMBLE:2]) / C.PREAMBLE
        level = np.sqrt(np.mean(np.abs(y[2 * _MARGIN:][:2 * C.PREAMBLE]) ** 2))
        y = y * np.exp(-1j * np.angle(gain)) / max(level, 1e-9)
        blank = np.concatenate((head, C.frame(np.zeros(m.frames * C.UNKNOWN)))).astype(complex)
        told = np.concatenate((np.zeros(C.PREAMBLE, dtype=bool),
                               np.tile(np.arange(C.FRAME) < C.UNKNOWN, m.frames)))
        bits = None
        for known, forget in ((blank, 0.995), (None, 0.995), (None, 0.99), (blank, 0.985), (None, 0.99)):
            if known is None:
                known = blank.copy()
                known[told] = C.encode_bits(bits, m)
            z, noise = _equalize(y, m, known, known is not blank, forget)
            bits = C.decode_bits(C.soft_bits(z[told], noise[told], m), m)
            data = C.octets(bits)
            good = self.check(data)
            if good:
                break
        first = (start - self.front.delay) * _RX_DOWN / _RX_UP - C.PREKEY * FS / C.BAUD
        snr = 10 * np.log10(max(1 / float(np.median(noise)), 1e-3) * C.BAUD / 3000)
        return Burst(data, m, first, float(f), snr, good)
