# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Aviation SELCAL: a code of four tones, sent as two pulses of two tones each.

The receiver compares the spectra of two moments one pulse and one gap apart. A code's
tones are strong in one and gone in the other, so a steady carrier is not taken for one,
and all four sit the same number of hertz from where they belong when the radio is off
frequency.
See docs/protocols/selcal/SELCAL.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FS = 8000
TONES = {
    "A": 312.6, "B": 346.7, "C": 384.6, "D": 426.6, "E": 473.2, "F": 524.8, "G": 582.1, "H": 645.7,
    "J": 716.1, "K": 794.3, "L": 881.0, "M": 977.2, "P": 1083.9, "Q": 1202.3, "R": 1333.5, "S": 1479.1,
    "T": 329.2, "U": 365.2, "V": 405.0, "W": 449.3, "X": 498.3, "Y": 552.7, "Z": 613.1, "1": 680.0,
    "2": 754.2, "3": 836.6, "4": 927.9, "5": 1029.2, "6": 1141.6, "7": 1266.2, "8": 1404.4, "9": 1557.8,
}
_ORDER = {name: i for i, name in enumerate(TONES)}
PULSE_S, GAP_S = 1.0, 0.2


def parse(text: str) -> str:
    """A code as it is written, ``AB-CD``: letters before digits in each pair, no tone twice."""
    c = text.strip().upper()
    c = c[:2] + c[3:] if c[2:3] == "-" else c
    if len(c) != 4 or any(t not in TONES for t in c):
        raise ValueError(f"{text!r} is not a SELCAL code: four of {''.join(TONES)}")
    if len(set(c)) != 4:
        raise ValueError(f"{text!r} is not a SELCAL code: no tone is used twice")
    if _ORDER[c[0]] > _ORDER[c[1]] or _ORDER[c[2]] > _ORDER[c[3]]:
        raise ValueError(f"{text!r} is not a SELCAL code: it would be written {_write(c[:2], c[2:])}")
    return f"{c[:2]}-{c[2:]}"


def _write(first, second) -> str:
    return "-".join("".join(sorted(p, key=_ORDER.get)) for p in (first, second))


def call_audio(code: str, *, pulse_s: float = PULSE_S, gap_s: float = GAP_S,
               amplitude: float = 0.9) -> np.ndarray:
    first, second = parse(code).split("-")
    t = np.arange(round(pulse_s * FS)) / FS
    edge = np.sin(np.linspace(0, np.pi / 2, FS // 100)) ** 2

    def pulse(pair):
        x = sum(np.sin(2 * np.pi * TONES[c] * t) for c in pair) * amplitude / 2
        x[:edge.size] *= edge
        x[-edge.size:] *= edge[::-1]
        return x

    return np.concatenate([pulse(first), np.zeros(round(gap_s * FS)), pulse(second)])


@dataclass(frozen=True)
class Heard:
    code: str
    offset_hz: float
    others: tuple[str, ...] = ()      # codes that fit the tones nearly as well
    start: int = 0                    # sample the first pulse begins at
    snr_db: float = 0.0               # the weakest tone, over the noise in 1 Hz


_N, _HOP, _NFFT = 6400, 400, 8192
_LAG = round((PULSE_S + GAP_S) * FS) // _HOP
_KEPT = 4 * FS
_BIN = FS / _NFFT
MAX_OFFSET_HZ = 100.0
_LO, _HI = int(200 / _BIN), int(1670 / _BIN)
_WINDOW = np.hanning(_N)
_NAMES, _TONE = list(TONES), list(TONES.values())
_HZ = np.array(_TONE)
_NEAREST = np.argmin(np.abs(np.arange(1900)[:, None] - _HZ), axis=1)
_OFFSETS = np.arange(-MAX_OFFSET_HZ, MAX_OFFSET_HZ + 0.5, 1.0)

_SNR = 25.0                           # a tone over the median bin
_CONTRAST = 4.0                       # a tone over itself in the other pulse
_BALANCE = 1000.0                     # the stronger tone over the weaker
_PEAKS = 4
_THIRD = 3.0                          # the weaker tone over a stray peak, or it costs a point a dB
_FIT_HZ, _TUNING_HZ, _CLOCK = 1.2, 40.0, 0.003
_FIT_MAX, _RIVAL = 14.0, 0.6
_ADDED = 1.0                          # one of the sixteen tones added in 2022, which few codes use
_AGREE = 4
_SURE = 0.75                          # of how a call comes and goes, how it fits and how long it held


def _widest(p: np.ndarray, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(np.pad(p, n, mode="edge"), 2 * n + 1).max(axis=1)


def _db(over_median: float) -> float:
    """A peak over the median bin, as a tone over the noise in 1 Hz."""
    return 10 * float(np.log10(over_median * np.log(2) * 1.5 * FS / _N))


def _pairs(here: np.ndarray, there: np.ndarray):
    """(two frequencies, the weaker's power over the noise, cost) for each two peaks in
    one spectrum and not the other that could be a pulse."""
    noise = np.median(here) + 1e-20
    p = np.where(here > _CONTRAST * _widest(there, 3), here, 0.0)
    hz, power = [], []
    for _ in range(_PEAKS):
        k = int(np.argmax(p))
        if p[k] < _SNR * noise:
            break
        if 0 < k < here.size - 1 and here[k] >= max(here[k - 1], here[k + 1]):
            a, b, c = np.log(here[k - 1:k + 2] + 1e-30)
            hz.append((k + _LO + 0.5 * (a - c) / (a - 2 * b + c - 1e-12)) * _BIN)
            power.append(p[k] / noise)
        p[max(0, k - 12):k + 13] = 0.0
    out = []
    for i in range(len(hz)):
        for j in range(i + 1, len(hz)):
            if power[i] > _BALANCE * power[j]:
                continue
            made = {2 * hz[i], 2 * hz[j], hz[i] + hz[j], hz[i] - hz[j], hz[j] - hz[i],
                    2 * hz[i] - hz[j], 2 * hz[j] - hz[i]}
            over = [10 * np.log10(_THIRD * power[k] / power[j]) for k in range(len(hz))
                    if k not in (i, j) and min(abs(hz[k] - m) for m in made) > 3]
            out.append(((hz[i], hz[j]), power[j], sum(max(0.0, x) for x in over)))
    return out


def _fit(hz) -> list[tuple[float, str, float]]:
    """(cost, code, offset) for each code the four frequencies could be, best first.

    What is left over after one offset for all four, and a slightly wrong clock
    somewhere, is the misfit."""
    f = np.array(hz)
    near = _NEAREST[np.clip(np.rint(f - _OFFSETS[:, None]).astype(int), 0, _NEAREST.size - 1)]
    miss = f - _HZ[near]
    near = near[np.ptp(miss, axis=1) < 5 * _CLOCK * f.max()]
    out = []
    for n in dict.fromkeys(map(tuple, near.tolist())):
        if len(set(n)) < 4:
            continue
        y = [(a - _TONE[k]) / _FIT_HZ for a, k in zip(hz, n)]
        t = [_TONE[k] * _CLOCK / _FIT_HZ for k in n]
        w = _TUNING_HZ / _FIT_HZ
        a, b, c = 4 * w * w + 1, w * sum(t), sum(x * x for x in t) + 1
        u, v = w * sum(y), sum(x * z for x, z in zip(t, y))
        off, clock = (c * u - b * v) / (a * c - b * b), (a * v - b * u) / (a * c - b * b)
        cost = sum(z * z for z in y) - u * off - v * clock + _ADDED * sum(k >= 16 for k in n)
        if cost <= _FIT_MAX:
            t = [_NAMES[k] for k in n]
            out.append((cost, _write(t[:2], t[2:]), float(off * _TUNING_HZ)))
    return sorted(out)


_STEP, _SMEAR, _BEFORE_S = 200, 960, 0.3
_SPAN = round((2 * 1.25 + 0.3 + 2 * _BEFORE_S) * FS) // _STEP


def _keyed() -> list[tuple[np.ndarray, np.ndarray]]:
    """When each of a call's four tones is on, for every pulse and gap the standard
    allows, each row with no mean and unit length."""
    out = []
    for pulse in (0.75, 0.875, 1.0, 1.125, 1.25):
        for gap in (0.1, 0.2, 0.3):
            t = (np.arange(_SPAN) + 0.5) * _STEP / FS - _BEFORE_S - _SMEAR / 2 / FS
            on = [np.clip(np.minimum(t - at, at + pulse - t) * FS / _SMEAR + 0.5, 0, 1)
                  for at in (0.0, pulse + gap)]
            used = t < 2 * pulse + gap + _BEFORE_S
            rows = np.array([(o - o[used].mean()) * used for o in on])
            rows /= np.linalg.norm(rows, axis=1, keepdims=True)
            out.append((rows[[0, 0, 1, 1]], used))
    return out


_KEYED = _keyed()
_EARLY = round(0.7 * FS)              # how far before the found start the search begins
_AHEAD = round(1.3 * FS)


def _shape(x: np.ndarray, hz) -> tuple[float, int]:
    """How well four tones come and go as a call's do (1: exactly), and where the call
    starts in ``x``."""
    n = np.arange(x.size)
    level = []
    for f in hz:
        z = np.concatenate(([0], np.cumsum(x * np.exp(-2j * np.pi * f * n / FS))))
        level.append(np.abs(z[_SMEAR:] - z[:-_SMEAR])[::_STEP])
    level = np.array(level)
    best = (0.0, 0)
    for at in range(level.shape[1] - _SPAN + 1):
        seen = level[:, at:at + _SPAN]
        for rows, used in _KEYED:
            v = seen[:, used]
            v = v - v.mean(axis=1, keepdims=True)
            r = float(np.mean(np.sum(v * rows[:, used], axis=1) / (np.linalg.norm(v, axis=1) + 1e-12)))
            best = max(best, (r, at))
    return best[0], round(best[1] * _STEP + _BEFORE_S * FS)


class Receiver:
    """Audio in (at ``FS``, any chunk size), calls out, about a second and a half after
    they end."""

    def __init__(self) -> None:
        self._buf = np.zeros(_KEPT)
        self._base = -_KEPT               # sample number of _buf[0]
        self._spectra: list[np.ndarray] = []
        self._run: list[tuple[int, list]] = []
        self._idle = 0
        self._after = -_KEPT

    def push(self, audio: np.ndarray) -> list[Heard]:
        self._buf = np.concatenate([self._buf, np.asarray(audio, dtype=np.float64)])
        out = []
        while self._buf.size >= _KEPT + _N + _AHEAD:
            x = self._buf[_KEPT:_KEPT + _N]
            self._spectra.append(np.abs(np.fft.rfft(x * _WINDOW, _NFFT)[_LO:_HI]) ** 2)
            if len(self._spectra) > _LAG:
                h = self._look(self._spectra.pop(0), self._spectra[-1], self._base + _KEPT - _LAG * _HOP)
                if h is not None:
                    out.append(h)
            self._buf = self._buf[_HOP:]
            self._base += _HOP
        return out

    def flush(self) -> list[Heard]:
        return self.push(np.zeros(_AHEAD + 2 * FS))

    def _look(self, before, after, start) -> Heard | None:
        found = {}
        firsts = _pairs(before, after) if start >= self._after else ()
        for hz2, p2, c2 in _pairs(after, before) if firsts else ():
            for hz1, p1, c1 in firsts:
                for cost, code, off in _fit(hz1 + hz2) if c1 + c2 < _FIT_MAX else ():
                    cost += c1 + c2
                    if cost <= _FIT_MAX and (code not in found or cost < found[code][0]):
                        found[code] = (cost, off, _db(min(p1, p2)), hz1 + hz2)
        self._idle = 0 if found else self._idle + 1
        if found:
            self._run.append((start, found))
        if self._run and (self._idle >= 4 or start - self._run[0][0] > 0.8 * FS):
            run, self._run = self._run, []
            return self._decide(run)
        return None

    def _decide(self, run) -> Heard | None:
        score = {}
        for at, found in run:
            for code, (cost, off, snr, hz) in found.items():
                score.setdefault(code, []).append((snr, at, off, hz, (_FIT_MAX - cost) * snr))
        total = {code: sum(v[-1] for v in seen) for code, seen in score.items() if len(seen) >= _AGREE}
        heard = []
        for code in sorted(total, key=total.get, reverse=True)[:4]:
            snr, at, off, hz, _ = max(score[code])
            sure = 0.01 * min(len(score[code]), 15) - 0.012 * min(f[code][0] for _, f in run if code in f)
            if heard and total[code] < _RIVAL * total[heard[0][0]]:
                break
            a = at - _EARLY - self._base
            fit, begin = _shape(self._buf[a:a + _EARLY * 2 + _SPAN * _STEP], hz)
            if fit + sure >= _SURE:
                heard.append((code, off, at - _EARLY + begin, snr))
        if not heard:
            return None
        code, off, at, snr = heard[0]
        # Refinement can move a candidate back onto the previous call's second pulse.
        if at < self._after:
            return None
        self._after = at + round(1.8 * FS)
        return Heard(code, round(off, 1), tuple(h[0] for h in heard[1:]), max(0, at), round(snr, 1))


def receive(audio: np.ndarray) -> list[Heard]:
    r = Receiver()
    return r.push(audio) + r.flush()
