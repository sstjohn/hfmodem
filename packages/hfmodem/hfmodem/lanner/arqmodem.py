# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SITOR mode A on audio: the receiver, and the clock that keeps the 450 ms cycle.

Positions are card samples. ``Modem`` is fed the card's audio in order and calls
``send(audio, rate, at, answering)`` for each burst, which returns the index the burst
ended at, None if it was too late, or why it was not sent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfmodem.lanner import arq, ccir476, fsk
from hfmodem.lanner.identity import Identity
from hfmodem.lanner.sitor import BAUD, F_B, F_Y

FS = 48000
UNIT = round(FS / BAUD)
WORD = 7 * UNIT
BLOCK = 3 * WORD
CYCLE = round(arq.CYCLE_S * FS)
RAMP = 96
SLACK = 240

_CENTRE = (F_B + F_Y) / 2
_HALF = (F_B - F_Y) / 2
_M = 8                          # to 6 kHz about the centre
_ZS = FS / _M
_U = UNIT // _M
_HOP = 6                        # 1 ms
_KEEP = 3 * int(_ZS)

# Noise has a mean unit margin of 0.5, and by chance the constant ratio in one word in four.
_MARGIN = {1: 0.7, 3: 0.65}

_CONTROLS = (arq.CS1, arq.CS2, arq.CS3, arq.CS4, arq.CS5)


def burst(words, *, amplitude: float = 0.5) -> np.ndarray:
    """Audio whose first unit starts ``RAMP`` samples in."""
    units = [u for w in words for u in ccir476.units(w)]
    x = fsk.modulate([units[0], *units, units[-1]], baud=BAUD, f_hi=F_B, f_lo=F_Y, fs=FS, amplitude=amplitude)
    x = x[UNIT - RAMP:len(x) - UNIT + RAMP].copy()
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(RAMP) + 0.5) / RAMP)
    x[:RAMP] *= ramp
    x[-RAMP:] *= ramp[::-1]
    return x


@dataclass
class Slot:
    words: tuple[int | None, ...]
    late: float = 0.0           # samples after where it was looked for
    off_hz: float = 0.0
    margin: float = 0.0         # mean unit margin, 1 for a clean signal, about 0.5 for noise
    level: float = 0.0          # mean power in the stronger tone


class Ear:
    """The last three seconds, as baseband at 6 kHz."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.z = np.zeros(0, np.complex128)
        self.first = 0                              # of z, in 6 kHz samples
        self._rest = np.zeros(0)
        self.next: int | None = None                # the card sample expected

    def push(self, at: int, x: np.ndarray) -> None:
        if self.next is None or not 0 <= at - self.next <= _KEEP * _M:
            self.clear()
            self.first = -(-at // _M)
            x, at = x[self.first * _M - at:], self.first * _M
        elif at > self.next:
            x, at = np.concatenate([np.zeros(at - self.next), x]), self.next
        self.next = at + len(x)
        x = np.concatenate([self._rest, x])
        start = self.next - len(x)
        n = len(x) // _M * _M
        self._rest = x[n:]
        phase = np.exp(-2j * np.pi * _CENTRE / FS * ((start + np.arange(n)) % FS))
        self.z = np.concatenate([self.z, (x[:n] * phase).reshape(-1, _M).sum(1)])
        if len(self.z) > 2 * _KEEP:
            cut = len(self.z) - _KEEP
            self.z, self.first = self.z[cut:], self.first + cut

    @property
    def end(self) -> int:
        return (self.first + len(self.z)) * _M

    def _sums(self, lo: int, hi: int, offsets) -> np.ndarray:
        """Running sums of z[lo:hi] mixed down from each tone: [offset, tone, sample]."""
        z = np.zeros(hi - lo, np.complex128)
        a, b = max(lo, self.first), min(hi, self.first + len(self.z))
        if b > a:
            z[a - lo:b - lo] = self.z[a - self.first:b - self.first]
        t = np.arange(hi - lo) / _ZS
        tones = np.add.outer(np.asarray(offsets, float), (_HALF, -_HALF))
        mixed = z * np.exp(-2j * np.pi * tones[..., None] * t)
        return np.concatenate([np.zeros((*tones.shape, 1)), np.cumsum(mixed, axis=-1)], axis=-1)

    def read(self, at: float, count: int, off_hz: float = 0.0) -> Slot:
        """``count`` words from card position ``at``."""
        pad = 18                                    # 3 ms
        start = round(at / _M)
        c = self._sums(start - pad, start + 7 * count * _U + pad, [off_hz])[0]
        units = pad + _U * np.arange(7 * count)

        def power(shift):
            return np.abs(c[:, units + shift + _U] - c[:, units + shift]) ** 2

        e = power(0)
        high = e[0] > e[1]
        total = e.sum(0)
        margin = float(np.mean(np.abs(e[0] - e[1]) / np.where(total > 0, total, 1)))
        clear = margin >= _MARGIN.get(count, 0.65)
        words = tuple(w if clear and ccir476.valid(w) else None
                      for w in (ccir476.word(list(high[7 * k:7 * k + 7])) for k in range(count)))
        tone = np.where(high, 0, 1)
        inner = slice(1, -1)
        shifts = np.arange(-pad, pad + 1, 3)
        gain = np.array([power(s)[tone, np.arange(7 * count)][inner].sum() for s in shifts])
        k = int(np.clip(np.argmax(gain), 1, len(shifts) - 2))
        left, mid, right = gain[k - 1:k + 2]
        bend = left - 2 * mid + right
        peak = shifts[k] + (3 * 0.5 * (left - right) / bend if bend < 0 else 0.0)
        halves = [c[tone, units + b] - c[tone, units + a] for a, b in ((0, _U // 2), (_U // 2, _U))]
        turn = np.angle(np.sum(halves[1] * np.conj(halves[0])))
        return Slot(words, late=(start + peak) * _M - at, off_hz=turn / np.pi * BAUD, margin=margin,
                    level=float(e.max(0).mean()))

    def find(self, lo: float, hi: float, offsets, near=None) -> tuple[int, float, float, float] | None:
        """The clearest lone control signal between two positions, as (word, position,
        offset, margin); within 2 ms of ``near`` = (word, position) if there is one."""
        lo, hi = round(lo / _M), round(hi / _M)
        count = (hi - lo - 7 * _U) // _HOP
        if count <= 0:
            return None
        c = self._sums(lo, hi, offsets)
        at = _HOP * np.arange(count)[:, None] + _U * np.arange(7)
        e = np.abs(c[..., at + _U] - c[..., at]) ** 2
        high = e[:, 0] > e[:, 1]
        total = e.sum(1)
        margin = np.mean(np.abs(e[:, 0] - e[:, 1]) / np.where(total > 0, total, 1), axis=-1)
        level = np.abs(e[:, 0] - e[:, 1]).sum(-1)
        word = ((~high) << np.arange(7)).sum(-1)
        good = np.isin(word, _CONTROLS)
        if near is not None:
            place = (lo + at[:, 0]) * _M
            close = good & (word == near[0]) & (np.abs(place - near[1]) <= 2 * _M * _HOP)
            good = close if close.any() else good
        if not good.any():
            return None
        f, k = np.unravel_index(np.argmax(np.where(good, level * margin, -1)), good.shape)
        return int(word[f, k]), float((lo + at[k, 0]) * _M), float(offsets[f]), float(margin[f, k])


class Search:
    """Waits for any of our call signals."""

    OFFSETS = np.arange(-100, 101, 20)
    _STEPS = CYCLE // (_M * _HOP)

    def __init__(self, own) -> None:
        self.patterns = []
        for identity in own:
            blocks = arq.call_blocks(identity)
            high = np.array([u for b in blocks for w in b for u in ccir476.units(w)])
            at = np.concatenate([k * self._STEPS + _U // _HOP * np.arange(21) for k in range(len(blocks))])
            self.patterns.append((identity, high, at - at[-1]))
        self.restart()

    def restart(self, ear: Ear | None = None) -> None:
        """Start afresh, on what comes after ``ear``'s audio if given."""
        self._done: int | None = None if ear is None else ear.first + len(ear.z)
        self._soft = np.zeros((len(self.OFFSETS), 0))
        self._hit = None

    def run(self, ear: Ear) -> tuple[Identity, float, float] | None:
        """(identity, start of its last call block, offset) once one has been heard."""
        end = ear.first + len(ear.z)
        if self._done is None or self._done < ear.first:
            self.restart()
            self._done = ear.first
        count = (end - self._done - _U) // _HOP
        if count < 20:
            return None
        c = ear._sums(self._done, self._done + count * _HOP + _U, self.OFFSETS)
        at = _HOP * np.arange(count)
        e = np.abs(c[..., at + _U] - c[..., at]) ** 2
        total = e.sum(1)
        new = (e[:, 0] - e[:, 1]) / np.where(total > 0, total, 1)
        self._soft = np.concatenate([self._soft, new], axis=1)[:, -(4 * self._STEPS + count):]
        self._done += count * _HOP
        width = self._soft.shape[1]
        origin = self._done - width * _HOP          # where the first column starts
        best = self._hit
        for identity, high, back in self.patterns:
            last = np.arange(max(width - count, -back[0]), width)
            if not last.size:
                continue
            got = self._soft[:, last[:, None] + back]
            errors = ((got > 0) != high).sum(-1)
            score = np.where(high, got, -got).mean(-1)
            score[errors > len(high) // 20] = -1
            f, k = np.unravel_index(np.argmax(score), score.shape)
            if score[f, k] > 0 and (best is None or score[f, k] > best[0]):
                start = (origin + (last[k] - 20 * (_U // _HOP)) * _HOP) * _M
                best = (score[f, k], identity, float(start), float(self.OFFSETS[f]))
        self._hit = best
        if best is None or self._done * _M < best[2] + BLOCK + 5 * _M * _HOP:
            return None
        self.restart()
        return best[1:]


class Modem:
    """One station: its link, on its own or the caller's cycle.

    ``lead`` is how many samples ahead of a burst `send` must be called, and ``turn``
    how long after the end of a received signal we answer as the called station.
    """

    def __init__(self, link: arq.Link, send, *, lead: int, turn: int, answering: bool = True,
                 refused=lambda why: None, admit=lambda: True) -> None:
        self.link = link
        self.lead, self.turn = lead, turn
        self.answering = answering
        self._send, self._refused, self._admit = send, refused, admit
        self.ear = Ear()
        self.search = Search(link.own)
        self.late = 0                   # bursts whose time had passed
        self.quality = 0.0
        self._cycle = 0.0               # start of the caller's block in this cycle
        self._gap = 0.0                 # caller: from the end of our block to the answer
        self._off = 0.0
        self._level = 0.0               # of the signals read lately
        self._sent = True
        self._was_busy = False
        self._near = None
        self._why = ""

    @property
    def room(self) -> int:
        """How long after our block an answer may start, if we called."""
        return CYCLE - BLOCK - WORD - self.lead

    @property
    def busy(self) -> bool:
        return self.link.state != self.link.STANDBY

    def answer_to(self, own) -> None:
        self.link.own = list(own)
        self.search = Search(self.link.own)

    def feed(self, at: int, audio: np.ndarray) -> None:
        self.ear.push(at, np.asarray(audio, dtype=np.float64))

    def call(self, identity: Identity, settle_s: float = 0.2) -> None:
        if not self._admit():
            raise ValueError("the station is in another contact")
        self.link.call(identity)
        self._cycle = float((self.ear.next or 0) + self.lead + round(settle_s * FS))
        self._sent, self._off, self._near, self._level = False, 0.0, None, 0.0

    def advance(self) -> None:
        """Do everything the audio fed so far allows."""
        link = self.link
        if self._was_busy and not self.busy:
            # Stopped by command: the call that began this contact may still be in the ear.
            self.search.restart(self.ear)
        self._was_busy = True
        while True:
            if link.state in (link.STANDBY, link.LOST) and self._answer():
                continue
            if link.state == link.STANDBY:
                self._was_busy = False
                return
            if not self._sent:
                self._sent = True
                self._transmit()
            elif not self._receive():
                return

    def _answer(self) -> bool:
        if not self.answering and self.link.state != self.link.LOST:
            return False
        found = self.search.run(self.ear)
        if found is None or self.link.state == self.link.STANDBY and not self._admit():
            return False
        identity, self._cycle, self._off = found
        self.link.answer(identity)
        self._sent, self._level = False, 0.0
        return True

    def _transmit(self) -> None:
        link = self.link
        out = link.outgoing
        if out is None:
            return
        if link.caller:
            at = self._cycle + BLOCK - WORD * len(out)
        else:
            at = self._cycle + BLOCK + self.turn
        if at - self.ear.end < self.lead:
            self.late += 1
            return
        end = self._send(burst(out), FS, round(at) - RAMP, not link.caller)
        why = end if isinstance(end, str) else ""
        if end is None:
            self.late += 1
        elif not why:
            link.transmit()
        if why and why != self._why:
            self._refused(why)
        self._why = why

    def _receive(self) -> bool:
        link = self.link
        expects = link.expects
        if link.caller:
            after = self._cycle + BLOCK
            if link.state == link.CALLING:
                return self._await_answer(after)
            at = after + self._gap
        else:
            at = self._cycle + CYCLE + (BLOCK - WORD if expects == 1 else 0)
        if self.ear.end < at + expects * WORD:
            return False
        slot = self.ear.read(at, expects, self._off)
        words = self._believed(slot)
        if None not in words:
            self.quality = slot.margin
            self._off += slot.off_hz / 4
            if link.caller:
                self._gap += slot.late / 4
            else:
                self._cycle += slot.late / 4
        self._next(words)
        return True

    def _believed(self, slot: Slot) -> tuple[int | None, ...]:
        """When the other station falls silent, noise makes a control signal now and then,
        and it would confirm a block that never arrived. It is weaker than the station was."""
        if slot.margin < 0.85 and slot.level < 0.25 * self._level:
            words = (None,) * len(slot.words)
        else:
            words = slot.words
        if None in words:
            self._level *= 0.93
        else:
            self._level += (slot.level - self._level) / (4 if self._level else 1)
        return words

    def _await_answer(self, after: float) -> bool:
        """Look at the whole gap of the cycle before, so that an answer too late to work
        with is seen for what it is."""
        if self.ear.end < self._cycle + CYCLE - self.lead - SLACK:
            return False
        near, after = self._near, after - CYCLE
        found = self.ear.find(after, self._cycle, np.arange(-60, 61, 20),
                              near=near and (near[0], near[1] + CYCLE))
        word = None
        if found is None:
            self._near = None
        else:
            cs, at, off, margin = found
            again = near is not None and near[0] == cs and abs(at - near[1] - CYCLE) <= 2 * _M * _HOP
            count, total = (near[2] + 1, near[3] + margin) if again else (1, margin)
            self._near = cs, at, count, total
            if total > {1: 1.0, 2: 1.65, 3: 2.25}.get(count, 0.7 * count):
                word, self._gap, self._off, self._near = cs, at - after, off, None
        if word is not None and self._gap > self.room:
            self.link.fail(f"answered {self._gap / FS * 1000:.0f} ms after our call; "
                           f"this station has to have it within {self.room / FS * 1000:.0f}")
            self.search.restart(self.ear)
            return True
        self._next((word,))
        return True

    def _next(self, words) -> None:
        link, before = self.link, self.link.state
        self._cycle += CYCLE
        link.receive(words)
        self._sent = False
        if link.state != before and link.state in (link.STANDBY, link.LOST):
            self.search.restart(self.ear)
