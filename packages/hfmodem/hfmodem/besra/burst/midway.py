# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Finding a Burst link whose call was not heard, from any later frame of it."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import wire
from .acquire import HeadingFinder
from .code import REFERENCE, SCRAMBLE, stream_code
from .demod import analytic, carriers_of, mix
from .formats import BODY, CALL, CARRIERS, SAMPLE_RATE, SYMBOL, Format, format_ids, synced_ids
from .receiver import BurstReceiver, Frame
from .waveform import _seed

_UNKEY = pow(0x9e3779b1, -1, 1 << 32)
_LONGEST_HEADING = 32 * SYMBOL
_REACH = 4 * SYMBOL
_AHEAD = 17 * SYMBOL
# Pairs of equal symbols are 4 symbols apart, and most headings have four or more.
_PAIRS = (1, 4)
_CHANCE = 1e-6
_READERS = 3
# A neighbour has the same pairs. Limit both the searches and the headings
# tried under every session value, by the sample clock.
_LOOKS = 2
_NAME_INTERVAL = 2 * SAMPLE_RATE
_CANDIDATES = 2


@lru_cache(maxsize=1)
def _spectrum() -> np.ndarray:
    return np.fft.fft(REFERENCE).astype(np.complex64)


@lru_cache(maxsize=1)
def _classes() -> np.ndarray:
    return np.array([_seed(s) & 0xfff for s in range(1 << 16)])


def sessions(trained: int) -> list[int]:
    """The session values that share one training symbol: 16 or so of the 65535."""
    return [int(s) for s in np.flatnonzero(_classes() == trained) if s]


def solve(fmt: Format, llr: np.ndarray) -> tuple[int, bytes] | None:
    """The session value of a word that was read without knowing it.

    The check of a control or long word is mixed with the value, so 16 bits of it go to
    find the value and 16 are left to show that the word is sound.
    """
    if not (fmt.control or fmt.long_word):
        return None
    bits = stream_code(fmt.k, fmt.n).decode(llr)
    if bits is None:
        return None
    raw = np.packbits(bits ^ SCRAMBLE[:fmt.k]).tobytes()
    [check] = struct.unpack('<I', raw[-4:])
    session = (check ^ wire._crc(0xf0 if fmt.control else 0xf1, raw[:-4])) * _UNKEY & 0xffffffff
    return (session, raw) if 0 < session < 1 << 16 else None


@dataclass
class Sighting:
    """A frame of a session. ``body`` is a word of it that passed its check, or None."""
    width: int
    session: int
    frame: Frame
    body: bytes | None


@dataclass
class _Look:
    at: int
    width: int
    trained: int
    chance: float


@dataclass
class _Reading:
    ear: BurstReceiver
    until: int


class Midway:
    """``push`` takes audio and returns the sightings in it.

    A heading holds pairs of equal symbols, which show without any session value. The pair
    names the 12 bits that its value depends on, the signalling symbols the other four, and
    the first word read confirms them.
    """

    def __init__(self, widths=tuple(CARRIERS)) -> None:
        self.widths = sorted(widths, reverse=True)
        self._name_at = 0
        self.restart(0)

    def restart(self, at: int) -> None:
        self._x = np.empty(0, dtype=np.float32)
        self._base = self._next = at
        self._scan_at = at
        self._looks: list[_Look] = []
        self._readings: list[_Reading] = []

    def push(self, audio: np.ndarray, at: int) -> list[Sighting]:
        if at != self._base + len(self._x):
            self.restart(at)
        self._x = np.concatenate((self._x, np.asarray(audio, dtype=np.float32)))
        end = self._base + len(self._x)
        out = []
        for reading in self._readings:
            out += self._read(reading, reading.ear.push(audio, at))
        for look in self._pairs(end):
            held = [(o.width, o.trained) for o in self._looks]
            held += [(r.ear.width, _seed(r.ear.session) & 0xfff) for r in self._readings]
            if (look.width, look.trained) not in held:
                self._looks.append(look)
        ready = end - _LONGEST_HEADING - 3 * SYMBOL
        self._looks = [o for o in self._looks if o.at > ready - _NAME_INTERVAL]
        if not out and end >= self._name_at:
            best = min((o for o in self._looks if o.at <= ready), key=lambda o: o.chance,
                       default=None)
            if best is not None:
                self._looks.remove(best)
                self._name_at = end + _NAME_INTERVAL
                out += self._name(best)
        self._readings = [r for r in self._readings if end < r.until][-_READERS:]
        keep = min([self._next - _AHEAD, *(o.at for o in self._looks)]) - _LONGEST_HEADING
        if keep > self._base:
            self._x, self._base = self._x[keep - self._base:], keep
        return out

    def _pairs(self, end: int) -> list[_Look]:
        """Places where two symbols in a row are the same and are a training symbol."""
        lo, hi = self._next, end - _AHEAD
        if hi - lo < SYMBOL or end < self._scan_at:
            return []
        self._scan_at = end + SAMPLE_RATE // _LOOKS
        self._next = hi
        pad = SYMBOL
        a = max(lo - pad, self._base)
        x = self._x[a - self._base:]
        size = 1 << int(np.ceil(np.log2(len(x))))
        spectrum = np.fft.rfft(x, size)
        hz = np.arange(len(spectrum)) * SAMPLE_RATE / size
        found: dict[int, tuple[float, int, int, bool]] = {}
        for width in self.widths:
            if width == 2000 and 2400 in self.widths:
                continue
            full = np.zeros(size, dtype=complex)
            band = np.abs(hz - 1500) < width / 2 + 40
            full[:len(hz)][band] = 2 * spectrum[band]
            z = np.fft.ifft(full)[:len(x)]
            r = _moving(z[:-SYMBOL].conj() * z[SYMBOL:])
            e = _moving(np.abs(z) ** 2)
            first, second = e[:len(r)], e[SYMBOL:SYMBOL + len(r)]
            free = SYMBOL / SAMPLE_RATE * width
            for pairs in _PAIRS:
                n = np.arange(lo - a, hi - a, 4)
                steps = 4 * SYMBOL * np.arange(pairs)[:, None]
                like = (np.abs(r[n + steps].sum(axis=0)) ** 2
                        / (first[n + steps].sum(axis=0) * second[n + steps].sum(axis=0) + 1e-30))
                # The two symbols behind a pair are unlike each other, except in long headings.
                later = steps + 2 * SYMBOL
                after = (np.abs(r[n + later].sum(axis=0)) ** 2
                         / (first[n + later].sum(axis=0) * second[n + later].sum(axis=0) + 1e-30))
                sure = -(pairs * free - 1) * np.log(np.maximum(1 - like, 1e-9))
                for i in np.flatnonzero(sure > -np.log(_CHANCE)):
                    if sure[i] < sure[max(0, i - _REACH // 4):i + _REACH // 4 + 1].max():
                        continue
                    here, slot = float(sure[i]), int(n[i]) // _REACH
                    if here > found.get(slot, (0.,))[0]:
                        found[slot] = here, int(n[i]) + a, pairs, bool(after[i] < like[i] / 2)
        best = sorted(found.values(), reverse=True)[:max(1, _LOOKS * (hi - lo) // SAMPLE_RATE)]
        return [look for _, *pair in best if (look := self._train(*pair)) is not None]

    def _train(self, at: int, pairs: int, lone: bool) -> _Look | None:
        """Which training symbol the pairs at ``at`` hold, over every value and tuning error."""
        from scipy import fft
        from scipy.special import betainc
        count = CARRIERS[self.widths[0]]
        lo = max(at - 256, self._base)
        rows = 4 * (pairs - 1) + 2
        x = self._x[lo - self._base:at - self._base + rows * SYMBOL + 256]
        x = analytic(x)
        lead = at - lo
        y = carriers_of(x, count, rows, lead)
        y = y.reshape(rows, count)[[r for r in range(rows) if r % 4 < 2]]
        turn = np.angle(np.sum(y[::2].conj() * y[1::2])) * SAMPLE_RATE / SYMBOL / (2 * np.pi)
        best = None
        for step in range(-3, 4):
            hz = turn + step * SAMPLE_RATE / SYMBOL
            y = carriers_of(mix(x, hz, 0), count, rows, lead)
            both = y[0::4] + y[1::4]
            for width in self.widths:
                carriers = CARRIERS[width]
                off = count // 2 - carriers // 2
                seen = both[:, off:off + carriers]
                power = carriers * float(np.sum(np.abs(seen) ** 2)) + 1e-30
                # Training carriers are all of one strength. Tones, which repeat too, are not.
                if float(np.sum(np.abs(seen).sum(axis=1) ** 2)) < (.4 if lone else .8) * power:
                    continue
                spacing = BODY / (1.5 * carriers)
                delays = np.arange(-round(64 / spacing), round(64 / spacing) + 1) * spacing
                k = np.arange(carriers)
                ramp = np.exp(2j * np.pi * k * delays[:, None] / BODY)
                held = np.zeros((len(seen), len(delays), 4096), dtype=np.complex64)
                held[:, :, 37 * k & 0xfff] = seen[:, None, :] * ramp
                match = fft.ifft(fft.fft(held, axis=2).conj() * _spectrum(), axis=2)
                score = np.sum(np.abs(match) ** 2, axis=0) / power
                row, trained = np.unravel_index(score.argmax(), score.shape)
                share = min(float(score[row, trained]), 1.)
                free = len(seen) * (carriers - 1)
                chance = (betainc(free, len(seen), 1 - share) * score.size * 7 + 1e-300)
                # Wide signals can reach the probability floor even a carrier off.
                if best is None or (chance, -width, -share) < best[:3]:
                    best = chance, -width, -share, int(trained)
        if best is None or best[0] > 1e-3:
            return None
        return _Look(at, -best[1], best[3], best[0])

    def _name(self, look: _Look) -> list[Sighting]:
        """The heading at a look, read under each session value it may have."""
        base = max(look.at - _LONGEST_HEADING, self._base)
        audio = self._x[base - self._base:]
        likely = sessions(look.trained)
        formats = set(format_ids(look.width)) - set(synced_ids(look.width))
        finder = HeadingFinder(look.width, likely[0], formats=formats)
        finder.feed(audio, base)
        candidates = sorted(finder.candidates, key=lambda c: -c[2])[:_CANDIDATES]
        if not candidates:
            return []
        found = None
        for session in likely:
            finder.session, finder.candidates = session, list(candidates)
            heading = finder.resolve(audio, base)
            if heading is not None and (found is None or heading.quality > found[1].quality):
                found = session, heading
        if found is None or found[0] == wire.CALLING:
            return []
        session, heading = found
        ear = BurstReceiver(look.width, session, formats=formats - {CALL}, synced=())
        reading = _Reading(ear, self._base + len(self._x) + 40 * SAMPLE_RATE)
        start = max(int(heading.start) - SYMBOL, self._base)
        ear.restart(start)
        out = self._read(reading, ear.push(self._x[start - self._base:], start))
        self._readings.append(reading)
        if not heading.fmt.long and not out:
            out.append(Sighting(look.width, session, _frame(heading), None))
        return out

    def _read(self, reading: _Reading, events) -> list[Sighting]:
        for what, frame, words in events:
            for w in words:
                body, session = w.body, reading.ear.session
                if body is None and (solved := solve(frame.fmt, w.llr)):
                    session, body = solved
                if body is not None:
                    reading.until = -1
                    return [Sighting(reading.ear.width, session, frame, body)]
            if what == 'end':
                reading.until = -1
        return []


def _moving(x: np.ndarray) -> np.ndarray:
    total = np.cumsum(np.concatenate(([0], x)))
    return total[SYMBOL:] - total[:-SYMBOL]


def _frame(heading) -> Frame:
    return Frame(heading.fmt, heading.value, heading.start, heading.hz, None)
