# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The DSC modem: 1700 Hz +/- 85 Hz, 100 bits a second, the higher tone a 0.

A receiver finds the phasing sequence from any three of its characters, two in
one position and one in the other, then reads each character from its two
copies' soft bits added.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..selcall.code import char_bits
from ..selcall.fsk import FS, ONE_HZ, SPB, ZERO_HZ, air_bits, key
from . import code as C

CENTRE_HZ = 1700.0
SHIFT_HZ = 170.0

_STEP = SPB // 10
_CHAR = 10 * 10                                # a character, in steps
_LEVEL = 20 * 10
_PAD = _LEVEL // 2 + 10
_PAST = 10 * _CHAR
_OFFSETS = tuple(range(-60, 61, 20))
_CODE = 2.0 * np.array([char_bits(v) for v in range(128)]) - 1.0
_WEAK = 0.02

_PHASE = np.array([c for rx in C.PHASE_RX for c in (C.PHASE_DX, rx)])
_KNOWN = np.ones(16, bool)
_KNOWN[[12, 14]] = False                       # the format specifiers
_LEAD = 12 * _CHAR


def modulate(chars: list[int], *, dots: int = 20, times: int = 1, invert: bool = False,
             centre_hz: float = CENTRE_HZ, amplitude: float = 0.9) -> np.ndarray:
    """Characters to audio at ``FS``, after ``dots`` bits of dot pattern."""
    # Selcall's higher tone is a 1.
    return key(air_bits(chars, dots) * times, invert=not invert,
               freq_hz=centre_hz - (ZERO_HZ + ONE_HZ) / 2, amplitude=amplitude)


def dots_for(call: C.Call) -> int:
    """Long enough for a scanning receiver where the one called may be scanning."""
    answer = call.format in (C.INDIVIDUAL, C.AUTOMATIC) and call.end == C.ACK_BQ
    short = answer or str(call.to).startswith("00")
    return 20 if short and call.category != C.CONNECTION else 200


def call_audio(call: C.Call, **kw) -> np.ndarray:
    return modulate(C.air_chars(C.encode(call)), dots=dots_for(call), **kw)


@dataclass(frozen=True)
class Heard:
    call: C.Call
    chars: list                                # DX, None where unread
    start: int                                 # sample the phasing would start at
    end: int
    inverted: bool
    freq_hz: float                             # the centre's offset


def _best(soft: np.ndarray) -> int | None:
    """The character ten soft bits are nearest, None if another is as near."""
    score = _CODE @ soft
    second, first = np.partition(score, -2)[-2:]
    return int(np.argmax(score)) if first - second > _WEAK * np.sum(np.abs(soft)) else None


class Receiver:
    """Audio in (at ``FS``, any chunk size), calls out."""

    def __init__(self, centre_hz: float = CENTRE_HZ) -> None:
        self.centre_hz = centre_hz
        self._buf = np.zeros(0)
        # In steps from the first sample. A phasing sequence may have begun before it.
        self._at = self._searched = -_LEAD
        self._power = np.zeros((len(_OFFSETS), 2, _LEAD))
        self._due = 0

    def push(self, audio: np.ndarray) -> list[Heard]:
        self._buf = np.concatenate([self._buf, np.asarray(audio, dtype=np.float64)])
        self._detect()
        return self._calls(final=False)

    def flush(self) -> list[Heard]:
        self._buf = np.concatenate([self._buf, np.zeros((_PAD + 6 * _CHAR) * _STEP)])
        self._detect()
        return self._calls(final=True)

    def _detect(self) -> None:
        n = (self._buf.size - SPB) // _STEP
        if n <= 0:
            return
        x = self._buf[:(n - 1) * _STEP + SPB]
        t = np.arange(x.size)
        new = np.empty((len(_OFFSETS), 2, n))
        for i, df in enumerate(_OFFSETS):
            for j, side in enumerate((-0.5, 0.5)):
                f = self.centre_hz + df + side * SHIFT_HZ
                sums = np.concatenate(([0j], np.cumsum(x * np.exp(-2j * np.pi * f * t / FS))))
                new[i, j] = np.abs((sums[SPB:] - sums[:-SPB])[::_STEP]) ** 2
        self._power = np.concatenate((self._power, new), axis=2)
        self._buf = self._buf[n * _STEP:]

    def _soft(self, a: int, b: int, offset: int) -> np.ndarray:
        """Soft bits (+ is 1) for bits starting at steps ``a`` to ``b``.

        Each tone is levelled over some twenty bits, so a fade that takes one
        of them leaves the other readable; bits where both are gone count for
        less than their repeats."""
        lo, hi = max(self._at, a - _PAST), min(self._end, b + _PAD)
        p = self._power[offset, :, lo - self._at:hi - self._at]
        p = np.vstack((p, p.sum(axis=0)))
        sums = np.concatenate((np.zeros((3, 1)), np.cumsum(p, axis=1)), axis=1)
        k = np.arange(max(a, lo) - lo, b - lo)

        def mean(back, ahead):
            left, right = np.maximum(k - back, 0), np.minimum(k + ahead, p.shape[1])
            return (sums[:, right] - sums[:, left]) / (right - left) + 1e-30

        level, near, usual = mean(_LEVEL // 2, _LEVEL // 2), mean(15, 16)[2], mean(_PAST, _PAD)[2]
        q = p[:2, k] / (level[:2] + 1e-9 * level[2])
        return (q[0] - q[1]) / (q[0] + q[1] + 1e-12) * np.minimum(np.sqrt(near / usual), 2.0)

    @property
    def _end(self) -> int:
        return self._at + self._power.shape[2]

    def _calls(self, final: bool) -> list[Heard]:
        if self._end < self._due and not final:
            return []
        self._due = self._end + _CHAR
        out = []
        while (found := self._phasing(final)) is not None:
            heard = self._read(*found, final)
            if heard is None:
                break
            start, call = heard
            if call is None:
                self._searched = start + _CHAR
            else:
                out.append(call)
                self._searched = call.end // _STEP
        cut = min(self._searched, self._end) - _PAST - self._at
        if cut > 0:
            self._power = self._power[:, :, cut:]
            self._at += cut
        return out

    def _phasing(self, final: bool) -> tuple[int, int, bool] | None:
        """(start, offset, inverted) of the next phasing sequence."""
        a, b = self._searched, self._end - _PAD - 16 * _CHAR
        if b <= a:
            return None
        found = []
        for i in range(len(_OFFSETS)):
            s = self._soft(a, b + 16 * _CHAR, i)
            for inverted in (False, True):
                sg = -s if inverted else s
                bits = sg > 0
                n = s.size - 9 * 10
                value = sum(bits[10 * k:10 * k + n].astype(int) << k for k in range(7))
                zeros = sum(~bits[10 * k:10 * k + n] * 1 for k in range(7))
                check = sum(bits[70 + 10 * k:70 + 10 * k + n] * (4 >> k) for k in range(3))
                value[zeros != check] = -1
                hit = [value[_CHAR * k:_CHAR * k + b - a] == c for k, c in enumerate(_PHASE)]
                dx, rx = sum(h * 1 for h in hit[0:12:2]), sum(h * 1 for h in hit[1::2])
                good = np.flatnonzero((rx >= 1) & (dx + rx >= 3))
                if good.size:
                    found.append((good, sg, i, inverted))
        if not found:
            self._searched = b
            return None
        first = min(good[0] for good, *_ in found)
        ref = np.where(_KNOWN[:, None], _CODE[_PHASE], 0.0).ravel()
        at = 10 * np.arange(160)
        _, start, inverted = max((float(sg[k + at] @ ref), a + int(k), inverted)
                                 for good, sg, i, inverted in found
                                 for k in range(max(0, first - 10), min(b - a, first + 30)))
        sent = (ref[ref != 0] > 0) == inverted
        fit = self._power[:, sent * 1, start - self._at + at[ref != 0]].sum(axis=1)
        return start, int(np.argmax(fit)), inverted

    def _read(self, start: int, offset: int, inverted: bool, final: bool):
        """(start, the call after it or None), or None until there is audio enough."""
        first = start + _LEAD
        s = self._soft(first - 10, self._end if final else self._end - _PAD, offset)
        if inverted:
            s = -s
        slip = 10

        def at(k, o=0):
            i = slip + o + _CHAR * k + 10 * np.arange(10)
            return s[i] if i[-1] < s.size else None

        dx, bare = [], []
        while len(dx) < C.MAX_CHARS:
            k = 2 * len(dx)
            d, r = at(k), at(k + 5)
            if d is None or at(k + 1, 1) is None or r is None and not final:
                if not final:
                    return None
                break
            dx.append(_best(d if r is None else d + r))
            bare.append(_best(d))
            if (m := C.end_at(dx, bare)) is not None:
                dx[m + 2:] = bare[m + 2:]
                break
            early, here, late = (sum(np.abs(at(j, o)).sum() for j in (k, k + 1))
                                 for o in (-1, 0, 1))
            slip += (late > max(early, here)) * 1 - (early > max(late, here)) * 1
        call = C.decode(dx) or C.decode(dx[:20])
        if call is None:
            return start, None
        end = (first + 2 * len(dx) * _CHAR + slip - 10) * _STEP
        return start, Heard(call, dx, max(0, start * _STEP), end, inverted, _OFFSETS[offset])


def receive(audio: np.ndarray, centre_hz: float = CENTRE_HZ) -> list[Heard]:
    r = Receiver(centre_hz)
    return r.push(audio) + r.flush()
