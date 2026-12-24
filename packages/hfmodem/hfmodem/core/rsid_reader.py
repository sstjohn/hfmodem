# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Every Reed-Solomon identifier in a window of audio.

A burst is scored by the share of each symbol's energy, over the sixteen tones,
that fell on the tone its code calls for, averaged over the fifteen symbols. A
coarse grid of times and frequencies is scored against every assigned code, and
what stands out is scored again on a fine one.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import FirDecimator
from hfmodem.core.rsid import (CENTRE_TONE, ESCAPE, ESCAPE_GAP, EXTENDED, MODES, SPACING_HZ,
                               SYMBOL_S, SYMBOLS, TONES, symbols)

RATE = 9600
CUTOFF_HZ = 4300
SYMBOL_N = SYMBOL_S * RATE
WINDOW = int(SYMBOL_N)
NFFT = 1782
BIN_HZ = RATE / NFFT
TONE_BINS = 2
ROWS = 4

#: Scores: worth a closer look, worth reporting, and certain.
COARSE = 0.20
REPORT = 0.28
SURE = 0.38
#: The score's least share of what each symbol's strongest tone would score. A
#: code read a symbol early or late reaches two thirds.
EXPLAINED = 0.8
COARSE_EXPLAINED = 0.65
#: Symbols whose strongest tone is the code's.
MATCHED = 12
COARSE_MATCHED = 6
EXTENDED_REPORT = 0.24
SETTLE = ROWS


def _table(codes) -> np.ndarray:
    out = np.zeros((SYMBOLS, TONES, len(codes)), np.float32)
    for column, code in enumerate(codes):
        out[np.arange(SYMBOLS), symbols(code), column] = 1 / SYMBOLS
    return out.reshape(SYMBOLS * TONES, -1)


_FIRST = [ESCAPE, *MODES]
_FIRST_TABLE = _table(_FIRST)
_SECOND = [*EXTENDED]
_SECOND_TABLE = _table(_SECOND)


@dataclass
class _Burst:
    at: float                    # samples at RATE
    low_hz: float
    score: float
    code: int
    matched: int
    power: float

    @property
    def centre_hz(self) -> float:
        return self.low_hz + CENTRE_TONE * SPACING_HZ

    def overlaps(self, other: "_Burst") -> bool:
        return (abs(self.at - other.at) < SYMBOLS * SYMBOL_N
                and abs(self.low_hz - other.low_hz) < TONES * SPACING_HZ)


class RsidReader:
    """Push audio as it arrives; each identifier comes back as a record.

    A window too narrow to hold a burst reads none."""

    def __init__(self, fs: int = CARD_RATE_HZ, lo_hz: float = 200.0, hi_hz: float = 4000.0) -> None:
        self._down = FirDecimator(fs, RATE, cutoff=CUTOFF_HZ)
        span = (TONES - 1) * TONE_BINS + 1
        self._k0 = max(1, int(np.ceil(lo_hz / BIN_HZ)))
        self._bins = int(min(hi_hz, CUTOFF_HZ) / BIN_HZ) - self._k0
        self._places = self._bins - span + 1
        self._power = np.zeros((0, max(0, self._bins)), np.float32)
        self._x = np.zeros(0)
        self._base = 0
        self._row = 0
        self._start = 0
        self._found: list[_Burst] = []
        self._said: list[_Burst] = []
        self._escaped: list[_Burst] = []

    def push(self, samples) -> list[dict]:
        if self._places < 1:
            return []
        self._x = np.concatenate([self._x, self._down.push(samples)])
        return self._advance()

    def flush(self) -> list[dict]:
        if self._places < 1:
            return []
        tail = np.zeros(round((SETTLE / ROWS + 2) * SYMBOL_N))
        self._x = np.concatenate([self._x, tail])
        out = self._advance()
        return out + [self._record(b, None) for b in self._escaped]

    def _advance(self) -> list[dict]:
        end = self._base + len(self._x)
        last = int((end - WINDOW) * ROWS / SYMBOL_N)
        if last > self._row:
            at = np.rint(np.arange(self._row, last) * SYMBOL_N / ROWS).astype(int) - self._base
            frames = self._x[at[:, None] + np.arange(WINDOW)]
            f = np.fft.rfft(frames, NFFT, axis=1)[:, self._k0:self._k0 + self._bins]
            self._power = np.concatenate([self._power, (np.abs(f) ** 2).astype(np.float32)])
            self._row = last
        self._search()
        out = self._settle()
        keep = self._start * SYMBOL_N / ROWS
        if self._found:
            keep = min(keep, min(b.at for b in self._found))
        if self._escaped:
            keep = min(keep, min(b.at for b in self._escaped))
        drop = int(keep - 2 * SYMBOL_N) - self._base
        if drop > 0:
            self._x = self._x[drop:]
            self._base += drop
        return out

    def _search(self) -> None:
        reach = (SYMBOLS - 1) * ROWS
        starts = len(self._power) - reach
        if starts < 1:
            return
        rows = np.arange(SYMBOLS) * ROWS
        tones = np.arange(TONES) * TONE_BINS
        cells = []
        for i in range(starts):
            p = self._power[i + rows]
            e = np.stack([p[:, t:t + self._places] for t in tones], axis=1)
            e = e / (e.sum(axis=1, keepdims=True) + 1e-20)
            peak = e.max(axis=1).mean(axis=0)
            live = np.flatnonzero(peak >= COARSE)
            flat = e[:, :, live].reshape(SYMBOLS * TONES, -1).T
            score = flat @ _FIRST_TABLE
            best = score.argmax(axis=1)
            top = score[np.arange(len(live)), best]
            for j in np.flatnonzero(top >= np.maximum(COARSE, COARSE_EXPLAINED * peak[live])):
                if _matched(flat[j], _FIRST_TABLE[:, best[j]]) >= COARSE_MATCHED:
                    cells.append((float(top[j]), self._start + i, int(live[j]), _FIRST[best[j]]))
        self._power = self._power[starts:]
        self._start += starts
        while cells:
            top, row, place, code = max(cells)
            b = self._refine(row * SYMBOL_N / ROWS, (self._k0 + place) * BIN_HZ,
                             [code], _table([code]))
            cells = [c for c in cells if c[3] != code or abs(c[1] - row) > ROWS
                     or abs(c[2] - place) > TONE_BINS]
            if b is not None and b.score >= REPORT and b.matched >= MATCHED:
                self._keep(b)

    def _keep(self, b: _Burst) -> None:
        rivals = [o for o in self._found + self._said if o.overlaps(b)]
        if any(o.score >= b.score for o in rivals):
            return
        self._found = [o for o in self._found if o not in rivals] + [b]

    def _refine(self, at: float, low_hz: float, codes, table, late=(-0.25, 0.0, 0.25)) -> _Burst | None:
        """The best burst near a place, over the offsets given in symbols and
        half a tone either way, then in time and in frequency on finer steps."""
        def best(places):
            got = [self._score(t, hz, codes, table) for t, hz in places]
            return max((b for b in got if b), key=lambda b: b.score, default=None)

        b = best((at + dt * SYMBOL_N, low_hz + df * SPACING_HZ) for dt in late for df in (-0.5, 0.0, 0.5))
        fine = np.arange(-3, 4) / 16
        b = b and best((b.at + dt * SYMBOL_N, b.low_hz) for dt in fine)
        return b and best((b.at, b.low_hz + 2 * df * SPACING_HZ) for df in fine)

    def _score(self, at, low_hz, codes, table) -> _Burst | None:
        lo = np.rint(at + np.arange(SYMBOLS) * SYMBOL_N).astype(int) - self._base
        if lo[0] < 0 or lo[-1] + WINDOW > len(self._x):
            return None
        n = np.arange(WINDOW)
        base = np.exp(-2j * np.pi * low_hz / RATE * n)
        y = self._x[lo[:, None] + n] * base
        p = np.abs(y @ _TONES) ** 2
        total = p.sum(axis=1)
        e = p / (total[:, None] + 1e-20)
        score = e.ravel() @ table
        k = int(score.argmax())
        if score[k] < EXPLAINED * e.max(axis=1).mean():
            return None
        expect = table[:, k].reshape(SYMBOLS, TONES) > 0
        return _Burst(float(at), float(low_hz), float(score[k]), codes[k],
                      matched=_matched(e, table[:, k]),
                      power=float(2 * p[expect].mean() / WINDOW ** 2))

    def _settle(self) -> list[dict]:
        """Say each burst once nothing better can still overlap it."""
        out = []
        ready = (self._start - SETTLE) * SYMBOL_N / ROWS
        for b in sorted((b for b in self._found if b.at <= ready), key=lambda b: b.at):
            self._found.remove(b)
            if any(o.score > b.score and o.overlaps(b) for o in self._said):
                continue
            self._said.append(b)
            if b.code == ESCAPE:
                self._escaped.append(b)
                self._said.append(replace(b, at=_second(b), score=1.0))
            else:
                out.append(self._record(b, b))
        self._said = [b for b in self._said if b.at > ready - 2 * SYMBOLS * SYMBOL_N]
        end = self._base + len(self._x)
        for b in list(self._escaped):
            if end < _second(b) + (SYMBOLS + 2) * SYMBOL_N:
                continue
            self._escaped.remove(b)
            found = self._refine(_second(b), b.low_hz, _SECOND, _SECOND_TABLE,
                                 late=np.arange(-4, 5) / 4)
            out.append(self._record(b, found if found and found.score >= EXTENDED_REPORT else None))
        return out

    def _record(self, first: _Burst, named: _Burst | None) -> dict:
        b = named or first
        score = min(first.score, b.score)
        return {
            "t": round(first.at / RATE, 3), "modem": "rsid", "protocol": "RSID",
            "kind": (MODES | EXTENDED)[named.code] if named else "ESCAPE",
            "grade": "confirmed" if named and score >= SURE else "tentative",
            "centre_hz": round(b.centre_hz, 1),
            "level_dbfs": round(float(10 * np.log10(b.power + 1e-20)), 1),
            "detail": f"code {b.code} at {b.centre_hz:.0f} Hz, {b.matched} of {SYMBOLS} tones",
        }


def _second(escape: _Burst) -> float:
    return escape.at + (SYMBOLS + ESCAPE_GAP) * SYMBOL_N


def _matched(e, column) -> int:
    return int(np.sum(e.reshape(SYMBOLS, TONES).argmax(axis=1)
                      == column.reshape(SYMBOLS, TONES).argmax(axis=1)))


_TONES = np.exp(-2j * np.pi * np.outer(np.arange(WINDOW), np.arange(TONES)) * SPACING_HZ / RATE)
