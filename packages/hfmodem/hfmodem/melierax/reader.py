# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""WWV and WWVH: the date and time off the 100 Hz code, and the second off the ticks.

Tuned in USB below the carrier, both sidebands of the code arrive at audio
frequencies a voice filter passes. Audio from an AM detector works too, if the
100 Hz itself gets through. The reader finds which it was given.

A decode scores every date and minute against all the seconds it has, and stands
when the best leads the rest by `MARGIN`. The code carries no checksum, so a time
is confirmed only when two decodes from separate audio agree.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import fftconvolve

from hfmodem.core.resample import FirDecimator
from hfmodem.melierax.frame import (CODE_HZ, DAY, DST1, DST2, HOUR, LEAP, MINUTE, TICK_S, TICKS_HZ,
                                    UT1, UT1_PLUS, YEAR, bcd)

RATE = 6000
CHUNK_S = 10
_CHUNK = CHUNK_S * RATE
_PAD = RATE // 2
_HOP = RATE // 100
_BOX = RATE // 20
SILENT = 1e-6

CARRIERS_HZ = (300.0, 2700.0)
CARRIER_HALF_HZ = 4.0
SAME_LINE_HZ = 6.0
AUDIO_HZ = 1300.0
TICK_SEARCH_S = 0.030
MIN_TICK_SNR = 6.0

MARGIN = 10.0
MAX_LLR = 14.0
FIRST_TRY, RETRY, MAX_CHUNKS = 4, 7, 48
AGREE_S = 0.030
MAX_PPM = 200.0

MARKS = np.array([9, 19, 29, 39, 49, 59])
FLAGS = np.array([DST2, LEAP, UT1_PLUS, DST1, *UT1])


def _table(values: range, weights: dict[int, int]) -> np.ndarray:
    t = np.zeros((len(values), 60))
    for row, value in zip(t, values):
        row[bcd(value, weights)] = 1
    return t


_CLOCK = np.array([m + h for h in _table(range(24), HOUR) for m in _table(range(60), MINUTE)])
_DAYS = _table(range(1, 367), DAY)
_YEARS = _table(range(100), YEAR)

_CELLS = ((6, 17), (23, 47), (53, 77), (83, 100))
_WIDTHS = np.array([b - a for a, b in _CELLS])


@dataclass(frozen=True)
class Fix:
    """`utc` began at `sample` of the stream; `start` and `end` bound the audio used.

    `period` is the samples in a second, as the station counts one.
    """
    utc: dt.datetime
    sample: float
    start: int
    end: int
    margin: float
    period: float
    station: str | None
    dut1: float | None
    leap_warning: bool | None
    dst: str | None
    carrier_hz: float | None
    snr_db: float
    confirmed: bool = False

    @property
    def fine(self) -> bool:
        """Whether the second came from the ticks and not the slower code pulses."""
        return self.station is not None

    @property
    def latest(self) -> tuple[dt.datetime, float]:
        """The last whole second in the audio used, and the sample it began at."""
        n = int((self.end - self.sample) / self.period)
        return self.utc + dt.timedelta(seconds=n), self.sample + n * self.period


@dataclass
class _Path:
    """One way of taking the AM audio out: about a carrier, or as it came."""
    carrier: float | None
    unseen: int = 0
    code: list = field(default_factory=list)
    level: list = field(default_factory=list)
    audio: list = field(default_factory=list)

    def push(self, spectrum: np.ndarray, freqs: np.ndarray, x: np.ndarray, first: int) -> None:
        level = np.ones(len(x))
        if self.carrier is None:
            y = x
        else:
            near = np.abs(freqs - self.carrier) < CARRIER_HALF_HZ
            self.carrier = _peak(spectrum, freqs, near)
            offset = np.abs(freqs - self.carrier)
            taper = np.cos(np.pi / 2 * np.clip(offset / CARRIER_HALF_HZ, 0, 1)) ** 2
            carrier = np.fft.ifft(spectrum * taper)
            sidebands = np.fft.ifft(spectrum * (offset < AUDIO_HZ) * (offset > CARRIER_HALF_HZ))
            level = np.abs(carrier) + 1e-12
            y = (sidebands * carrier.conj()).real / level
        n = first + np.arange(len(y))
        c = np.r_[0, np.cumsum(y * np.exp(-2j * np.pi * CODE_HZ / RATE * n))]
        centres = _PAD + _HOP // 2 + np.arange(_CHUNK // _HOP) * _HOP
        self.code.append((c[centres + _BOX // 2] - c[centres - _BOX // 2]) / _BOX)
        self.level.append(level[centres])
        self.audio.append(y[_PAD:_PAD + _CHUNK].astype(np.float32))

    def since(self, chunks: int):
        return [np.concatenate(kept[-chunks:]) for kept in (self.code, self.level, self.audio)]


def _peak(spectrum: np.ndarray, freqs: np.ndarray, where: np.ndarray) -> float:
    return float(freqs[np.flatnonzero(where)[np.argmax(np.abs(spectrum[where]))]])


def _lines(spectrum: np.ndarray, freqs: np.ndarray, count: int = 3) -> list[float]:
    free = (freqs > CARRIERS_HZ[0]) & (freqs < CARRIERS_HZ[1])
    out = []
    for _ in range(count):
        out.append(_peak(spectrum, freqs, free))
        free &= np.abs(freqs - out[-1]) > 20
    return out


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    w = np.hanning(width + 2)[1:-1]
    return fftconvolve(x, w, "same") / fftconvolve(np.ones(len(x)), w, "same")


class _Code:
    """The 100 Hz code of one path, cut into seconds and scored."""

    def __init__(self, z: np.ndarray, level: np.ndarray) -> None:
        z = z * level
        ref = _smooth(z, min(801, len(z) // 2 * 2 - 1))
        unit = ref / (np.abs(ref) + 1e-20)
        slope = np.angle(np.sum(ref[500:] * ref[:-500].conj())) / 5
        self.ppm = slope / (2 * np.pi * CODE_HZ) * 1e6
        self.usable = abs(self.ppm) < MAX_PPM
        if not self.usable:
            return
        p = (z * unit.conj()).real
        # A fast card counts more than 100 hops in a second.
        self.hops = 100 / (1 + self.ppm * 1e-6)
        count = int((len(p) - 100) / self.hops)
        at = np.round(np.arange(count) * self.hops).astype(int)
        fold = p[at[:, None] + np.arange(100)].mean(axis=0)
        shape = np.zeros(100)
        shape[3:20], shape[20:50], shape[50:80] = 1.0, 0.3, 0.1
        shape = np.convolve(np.r_[shape, shape, shape], np.ones(5) / 5, "same")[100:200]
        lag = np.fft.ifft(np.fft.fft(fold) * np.fft.fft(shape - shape.mean()).conj()).real
        self.first = int(np.argmax(lag))
        at = np.round(self.first + np.arange(count) * self.hops).astype(int)
        at = at[at + 103 <= len(p)]
        self.seconds = len(at)
        cells, power = (np.array([(c[at + b] - c[at + a]) / (b - a) for a, b in _CELLS])
                        for c in (np.r_[0, np.cumsum(v)] for v in (p, level ** 2)))
        # Depth of the code against the carrier: high, then low.
        high = np.maximum(_smooth(cells[0], 15), 1e-20) / _smooth(power[0], 15)
        low = np.clip(cells[3].sum() / (high * power[3]).sum(), 0, 0.7) * high
        noise = (cells[3] - low * power[3]) / np.sqrt(power[3] / _WIDTHS[3])
        spread = 1.4826 * np.median(np.abs(noise))
        self.snr_db = 20 * np.log10(np.sqrt(np.mean(power) * 100) * high.mean() / (spread + 1e-20))
        swing = (high - low) * (cells[:3] - (high + low) / 2 * power[:3])
        var = spread ** 2 * power[:3] / _WIDTHS[:3, None] + (0.15 * high * power[:3]) ** 2
        self.llr = np.clip(swing * power[:3] / var, -MAX_LLR, MAX_LLR)

    def solve(self):
        """`(margin, offset, year, day, minute of day, ones)` of the best reading."""
        on, one, mark = self.llr[0], self.llr[1], self.llr[1] + self.llr[2]
        n = self.seconds
        frames = []
        for offset in range(60):
            grid = np.full((3, (n + offset + 59) // 60 * 60), 0.0)
            grid[:, offset:offset + n] = on, one, mark
            grid = grid.reshape(3, -1, 60)
            fixed = grid[2][:, MARKS].sum() - grid[0][:, 0].sum()
            fixed += np.maximum(grid[1][:, FLAGS].sum(axis=0), 0).sum()
            free = np.setdiff1d(np.arange(1, 60), np.r_[MARKS, FLAGS])
            frames.append((fixed + np.logaddexp(0, grid[1][:, free]).sum(), fixed, offset, grid[1]))
        frames.sort(key=lambda f: -f[0])
        found = sorted((self._dates(grid, fixed) + (offset, grid)
                        for _, fixed, offset, grid in frames[:4]), key=lambda f: -f[0])
        score, lead, year, day, start, offset, grid = found[0]
        return min(lead, score - found[1][0]), offset, year, day, start, grid.sum(axis=0)

    @staticmethod
    def _dates(ones: np.ndarray, fixed: float):
        count = len(ones)
        clock = ones @ _CLOCK.T
        score = sum(np.roll(clock[k], -k) for k in range(count))
        days = np.vstack([np.zeros(366), np.cumsum(ones @ _DAYS.T, axis=0)])
        years = np.vstack([np.zeros(100), np.cumsum(ones @ _YEARS.T, axis=0)])
        d, y = days[-1].copy(), years[-1]
        leap = np.arange(100) % 4 == 0
        both = d[:, None] + y[None, :]
        both[365, ~leap] = -np.inf
        best = np.unravel_index(np.argmax(both), both.shape)
        top = both[best]
        both[best] = -np.inf
        lead = top - both.max()
        total = score + top
        dates = {}
        for minutes in range(1, count):
            start = 1440 - minutes
            after_d, after_y = days[-1] - days[minutes], years[-1] - years[minutes]
            both = days[minutes][:, None] + years[minutes][None, :]
            both[:365] += after_d[1:, None] + after_y[None, :]
            both[365] += after_d[0] + np.roll(after_y, -1)
            both[364, ~leap] += after_d[0] + np.roll(after_y, -1)[~leap] - after_d[365] - after_y[~leap]
            both[365, ~leap] = -np.inf
            at = np.unravel_index(np.argmax(both), both.shape)
            dates[start] = at
            total[start] = score[start] + both[at]
            both[at] = -np.inf
            dates[start] = (*at, total[start] - score[start] - both.max())
        start = int(np.argmax(total))
        peak = total[start]
        total[start] = -np.inf
        day, year, date_lead = dates.get(start, (*best, lead))
        return peak + fixed, min(date_lead, peak - total.max()), int(year), int(day) + 1, start


def _ticks(audio: np.ndarray, first: float, period: float, skip: np.ndarray):
    """`(station, sample, snr)`: where the second starts, folded over every tick kept."""
    reach, width = int(TICK_SEARCH_S * RATE), int(TICK_S * RATE)
    seconds = np.flatnonzero(~skip)
    at = first + seconds * period
    keep = (at > reach) & (at < len(audio) - reach - width - 2)
    at = at[keep]
    if len(at) < 10:
        return None, 0.0, 0.0
    base = np.floor(at).astype(int)
    lag = np.arange(-reach, reach + width + 1)
    frac = (at - base)[:, None]
    cut = audio[base[:, None] + lag] * (1 - frac) + audio[base[:, None] + lag + 1] * frac
    limit = 6 * np.median(np.abs(cut), axis=1, keepdims=True) + 1e-12
    weight = 1 / (np.sqrt(np.mean(np.minimum(np.abs(cut), limit) ** 2, axis=1, keepdims=True)) + 1e-12)
    found = []
    for station, hz in TICKS_HZ.items():
        c = np.cumsum(cut * weight * np.exp(-2j * np.pi * hz / RATE * lag), axis=1)
        m = c[:, width:] - c[:, :-width]
        blocks = np.array_split(np.arange(len(m)), max(1, len(m) // 12))
        power = sum(np.abs(m[b].mean(axis=0)) ** 2 * len(b) for b in blocks)
        i = int(np.argmax(power))
        floor = np.median(power)
        step = 0.0
        if 0 < i < len(power) - 1:
            a, b, c3 = np.sqrt(power[i - 1:i + 2])
            step = 0.5 * (a - c3) / (a - 2 * b + c3) if a - 2 * b + c3 else 0.0
        found.append((power[i] / floor, station, i - reach + 1 + step))
    snr, station, lag = max(found)
    return (station, first + lag, snr) if snr > MIN_TICK_SNR else (None, 0.0, snr)


class Reader:
    """Push 48 kHz audio as it arrives; each `Fix` comes back as it is made."""

    def __init__(self, fs: int = 48000) -> None:
        self.decimator = FirDecimator(fs, RATE, cutoff=2850, taps_per_phase=16)
        self.scale = fs // RATE
        self.delay = (len(self.decimator.h) - 1) / 2
        self._x = np.zeros(_PAD)
        self._at = 0
        self._paths = [_Path(None)]
        self._fixes: list[Fix] = []

    def push(self, samples) -> list[Fix]:
        self._x = np.concatenate([self._x, self.decimator.push(samples)])
        out = []
        while len(self._x) >= _CHUNK + 2 * _PAD:
            fix = self._chunk(self._x[:_CHUNK + 2 * _PAD])
            self._x = self._x[_CHUNK:]
            self._at += _CHUNK
            if fix is not None:
                out.append(self._judge(fix))
                self._paths = [_Path(None)]
        return out

    def _chunk(self, x: np.ndarray) -> Fix | None:
        if np.abs(x).max() < SILENT:
            self._paths = [_Path(None)]
            return None
        freqs = np.fft.fftfreq(len(x), 1 / RATE)
        spectrum = np.fft.fft(x) * 2 * (freqs > 0)
        lines = _lines(np.fft.fft(x * np.hanning(len(x))), freqs)
        for path in self._paths[1:]:
            path.unseen = 0 if any(abs(f - path.carrier) < SAME_LINE_HZ for f in lines) else path.unseen + 1
        self._paths = [p for p in self._paths if p.unseen < RETRY]
        self._paths += [_Path(f) for f in lines if not any(
            p.carrier and abs(f - p.carrier) < SAME_LINE_HZ for p in self._paths)]
        for path in self._paths:
            path.push(spectrum, freqs, x, self._at - _PAD)
            for kept in (path.code, path.level, path.audio):
                del kept[:-MAX_CHUNKS]
        # The newest minute alone, too: a retune or a splice spoils everything before it.
        return self._read(MAX_CHUNKS) or self._read(RETRY)

    def _read(self, chunks: int) -> Fix | None:
        best = None
        for path in self._paths:
            if len(path.code) < FIRST_TRY:
                continue
            z, level, audio = path.since(chunks)
            code = _Code(z, level)
            if not code.usable:
                continue
            solved = code.solve()
            if best is None or solved[0] > best[0][0]:
                best = solved, code, path.carrier, audio
        if best is None or best[0][0] < MARGIN:
            return None
        return self._fix(*best)

    def _fix(self, solved, code: _Code, carrier: float | None, audio: np.ndarray) -> Fix:
        end = self._at + _CHUNK
        start = end - len(audio)
        margin, offset, year, day, minute, ones = solved
        midnight = dt.datetime(2000 + year, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=day - 1)
        utc = midnight + dt.timedelta(minutes=minute, seconds=offset)
        period = code.hops * _HOP
        first = float(code.first * _HOP)
        number = (offset + np.arange(code.seconds)) % 60
        station, tick, _ = _ticks(audio, first, period,
                                  np.isin(number, (0, 29, 59)))
        if station is not None:
            first = tick
        sample = (start + first) * self.scale - self.delay
        ones = {s: bool(ones[s] > 0) for s in FLAGS if abs(ones[s]) >= MARGIN}
        dut1 = dst = None
        if ones.keys() >= {UT1_PLUS, *UT1}:
            dut1 = (1 if ones[UT1_PLUS] else -1) * sum(w for s, w in UT1.items() if ones[s]) / 10
        if ones.keys() >= {DST1, DST2}:
            dst = {(False, False): "standard", (True, True): "daylight",
                   (False, True): "starts today", (True, False): "ends today"}[ones[DST2], ones[DST1]]
        return Fix(utc, sample, start * self.scale, end * self.scale,
                   margin, period * self.scale, station, dut1, ones.get(LEAP), dst, carrier, code.snr_db)

    def _judge(self, fix: Fix) -> Fix:
        if any(self._agree(fix, other) for other in self._fixes):
            fix = replace(fix, confirmed=True)
        self._fixes = [*self._fixes[-4:], fix]
        return fix

    def _agree(self, a: Fix, b: Fix) -> bool:
        said = (a.utc - b.utc).total_seconds()
        heard = (a.sample - b.sample) / (self.scale * RATE)
        return abs(said - heard) <= AGREE_S + MAX_PPM * 1e-6 * abs(heard)
