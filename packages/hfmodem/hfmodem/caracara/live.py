# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Hear RADE V2 as it arrives: when an over starts, how strong it is, when it ends.

A running estimate of the prefix's place in the symbol decides when somebody is sending. The over is
kept and read whole at the end, because the net that reads it looks both ways in time.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .receiver import Heard, Receiver
from .sync import _FLOOR, _over, _repeats, snr, snr_from_prefix
from .waveform import RATE, SPACING, SYMBOL

_ENOUGH = 8.            # evidence that somebody is sending; hours of noise reach 2.5
_BLOCK = 10             # symbols looked at together
_AHEAD = 3              # symbols the prefix comparison reaches past its own
_MEMORY = 50            # symbols, over which timing and tuning are averaged
_LEAD = 100             # symbols kept from before an over was noticed
_TAIL = 100             # symbols that settle its tuning while the last of them are searched for its end
_PRESENT = .16          # repeat strength over the last _BRIEF symbols that shows a signal; noise makes .04
_BRIEF = 30
_READ = 240             # 4.8 seconds, a little over one 112-bit text block
_FRESH = 12             # symbols, over which a change of timing shows
_CLEAR = .35            # repeat strength over those that places a signal
_OTHER = 20             # symbols on another timing that make it another station
_LOST_S = 2.5           # without a signal, before an over with no end is taken to be over


class Listener:
    def __init__(self, receiver: Receiver, longest_s: float = 240) -> None:
        self._receiver, self._longest_s = receiver, longest_s
        self._samples = self._room = np.zeros(_LEAD * SYMBOL, complex)
        self._first = -_LEAD                    # the symbol the kept samples begin at
        self._next = 0                          # the first symbol not yet looked at
        self._after = -_LEAD                    # the first symbol that belongs to no earlier over
        self._quiet()

    def _quiet(self) -> None:
        self._turn = np.zeros(SYMBOL, complex)
        self._fresh = np.zeros(SYMBOL, complex)
        self._place, self._elsewhere, self._silent = None, 0, 0
        self._total = self._recent = 0.
        self._begin = self._last = self._seen = self._next
        #: Whether an over is being received.
        self.sounding = False
        self.call = None
        self._read_at = _READ
        self._snr = None

    @property
    def doubtful(self) -> bool:
        """Whether somebody may be sending, though it is too early to say."""
        return self.sounding or self._total > _ENOUGH / 3

    @property
    def snr_db(self) -> float | None:
        """Of the last two seconds of an over in progress."""
        if self.sounding and self._snr is None:
            self._snr = max(snr(self._samples[-2 * RATE:]), snr_from_prefix(np.abs(self._turn).max()))
        return self._snr

    @property
    def duration(self):
        return (self._next - self._begin) * SYMBOL / RATE if self.sounding else 0.

    def section(self, seconds, *, absolute=False):
        first = max(self._begin - (_LEAD if absolute else 10), self._after, self._first,
                    self._next - round(seconds * RATE / SYMBOL))
        samples = self._slice(first, self._next + _AHEAD).copy()
        start = (first if absolute else first - self._begin) * SYMBOL / RATE

        def read():
            parts = self._receiver.hear(samples, read_text=False)
            if parts:
                return start + parts[-1].start, parts[-1].spectrum
        return read

    @property
    def quiet_s(self) -> float:
        """How long ago the signal was last there, in an over whose end has not come."""
        return (self._next - self._last) * SYMBOL / RATE

    def feed(self, samples) -> list[Heard]:
        """The overs that ended in these samples: complex, 8000 a second."""
        self._keep(samples)
        heard = []
        while (self._next + _BLOCK + _AHEAD - self._first) * SYMBOL <= len(self._samples):
            self._look()
            if self.sounding and self._elsewhere >= _OTHER:
                heard += self._change_over()
            elif self.sounding:
                self._snr = None
                ended = self._signed_off()
                long = (self._next - self._begin) * SYMBOL > self._longest_s * RATE
                if ended or long or self.quiet_s > _LOST_S:
                    heard += self.finish(ended)
                elif not self.call and self._next - self._begin >= self._read_at:
                    # Add repeats on weak paths, bounding the cost even without a readable ID.
                    start = max(self._begin, self._next - 4 * _READ)
                    parts = self._receiver.hear(self._slice(start, self._next + _AHEAD))
                    self.call = next((part.text for part in parts if part.text), None)
                    self._read_at += min(self._read_at, 4 * _READ)
        return heard

    def _keep(self, samples) -> None:
        # Room is made for twice as much at a time: a longer copy for every block of a long over adds up.
        held, whole = len(self._samples), len(self._samples) + len(samples)
        if whole > len(self._room):
            self._room = np.empty(2 * whole, complex)
            self._room[:held] = self._samples
        self._room[held:whole] = samples
        self._samples = self._room[:whole]

    def finish(self, ended: bool = False) -> list[Heard]:
        """Read what has arrived of an over, whether or not it has ended."""
        begin, sounding, call = max(self._begin - _LEAD, self._after, self._first), self.sounding, self.call
        self._quiet()
        if not sounding:
            return []
        if ended:
            self._after = self._next
        # A deep fade can part one over into several, which are one over to whoever listens
        # unless they name two stations.
        overs = []
        for part in self._receiver.hear(self._slice(begin, self._next + _AHEAD)):
            if not overs or part.text and call and part.text != call:
                overs.append([])
                call = part.text or call
            call = call or part.text
            overs[-1].append((part, call))
        late = begin * SYMBOL / RATE
        return [self._join([part for part, _ in parts], parts[-1][1], late, ended and parts is overs[-1])
                for parts in overs]

    @staticmethod
    def _join(parts, call, late, ended) -> Heard:
        return replace(parts[-1], start=parts[0].start + late, end=parts[-1].end + late,
                       ended=ended or parts[-1].ended,
                       offset=float(np.median([part.offset for part in parts])),
                       snr_db=float(np.average([part.snr_db for part in parts], weights=[len(part.spectrum) for part in parts])),
                       text=call,
                       features=np.concatenate([part.features for part in parts]),
                       spectrum=np.concatenate([part.spectrum for part in parts]))

    def _change_over(self) -> list[Heard]:
        """End an over where its own signal was last there, and look again from that point."""
        self._next = self._seen + 1
        heard = self.finish()
        self._after = self._next
        return heard

    def _follow(self, i: int, row: np.ndarray) -> None:
        """Notice a signal on another symbol timing: another station, whose predecessor's end was lost."""
        self._fresh += (row - self._fresh) / _FRESH
        size = np.abs(self._fresh)
        phase = int(size.argmax())
        if size[phase] < max(_CLEAR, 3 * size.min()):
            self._elsewhere = 0
            return
        if self._place is None:
            self._place = phase
        away = (phase - self._place + SYMBOL // 2) % SYMBOL - SYMBOL // 2
        if not self._elsewhere:
            self._silent = i - self._seen
        # The echoes of one signal take turns, but without half a second of silence between them.
        if self._silent > 25 and abs(away) > 18:
            self._elsewhere += 1
        else:
            self._place = (self._place + away / 20) % SYMBOL
            self._elsewhere, self._seen = 0, i

    def _slice(self, a: int, b: int) -> np.ndarray:
        return self._samples[max(0, a - self._first) * SYMBOL:(b - self._first) * SYMBOL]

    def _look(self) -> None:
        """Take in the next block of symbols."""
        at = self._next
        match, power = _repeats(self._slice(at - 1, at + _BLOCK + _AHEAD))
        ratio = (match / (power + 1e-9 * power.max() + 1e-30))[1:1 + _BLOCK]
        for i, row in enumerate(ratio, at + 1):
            size = np.abs(self._turn)
            phase = int(size.argmax())
            # A steady carrier repeats at every phase, a prefix only at its own.
            there = size[phase] > 3 * size.min() and size[phase] > 1e-9
            gain = (row[phase] * self._turn[phase].conj()).real / size[phase] if there else 0.
            self._turn += (row - self._turn) / _MEMORY
            self._recent += (gain - self._recent) / _BRIEF
            if self._recent > _PRESENT:
                self._last = i
            self._total = max(0., self._total + gain - _FLOOR)
            if not self.sounding and self._total == 0:
                self._begin = i
            self.sounding |= self._total >= _ENOUGH
            if self.sounding:
                self._follow(i, row)
        self._next = at + _BLOCK
        spare = self._begin - _LEAD - self._first
        if not self.sounding and spare > _LEAD:
            kept, self._first = self._samples[spare * SYMBOL:].copy(), self._first + spare
            self._room[:len(kept)] = kept
            self._samples = self._room[:len(kept)]

    @property
    def offset_hz(self):
        phase = int(np.abs(self._turn).argmax())
        return np.angle(self._turn[phase]) / (2 * np.pi) * SPACING

    def _signed_off(self) -> bool:
        phase = int(np.abs(self._turn).argmax())
        first = max(self._next - _TAIL, self._first + 1)
        begin = max(first - 4, self._first)
        starts = np.arange(first - begin, self._next - begin) * SYMBOL + phase
        offset = np.full(len(starts), self.offset_hz)
        return _over(self._samples[(begin - self._first) * SYMBOL:], starts, offset).ended
