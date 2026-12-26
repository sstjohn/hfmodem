# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The two modes behind one face: a message to audio, and a slot of audio to who was heard.

Slots are counted from the Unix epoch, and the times come from the caller, so a
recording and a live receiver are read alike.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.harrier import ft8, message, wspr, wspr_message
from hfmodem.harrier.calls import Calls

#: The bandwidth every signal-to-noise ratio here is against.
SNR_BANDWIDTH_HZ = 2500


@dataclass(frozen=True)
class Mode:
    name: str
    slot_s: float
    #: When a transmission begins and how long it lasts, within its slot.
    start_s: float
    duration_s: float
    bits: int
    #: What the audio frequency of a signal names.
    names_hz: str
    #: The usual dials, USB, in Hz: WSJT-X's for FT8, and WSPRnet's for WSPR.
    dials: tuple[int, ...]


FT8 = Mode("ft8", ft8.SLOT_S, ft8.START_S, ft8.DURATION_S, message.BITS, "lowest tone",
           (1840000, 3573000, 5357000, 7074000, 10136000, 14074000, 18100000, 21074000,
            24915000, 28074000))
WSPR = Mode("wspr", wspr.SLOT_S, wspr.START_S, wspr.DURATION_S, wspr_message.BITS,
            "middle of the four tones",
            (1836600, 3568600, 5287200, 5364700, 7038600, 10138700, 14095600, 18104600, 21094600,
             24924600, 28124600))
MODES = {m.name: m for m in (FT8, WSPR)}


@dataclass(frozen=True)
class Heard:
    """One message heard. `slot` is the Unix time its slot began."""
    mode: str
    slot: float
    message: str
    #: The packed message as a number, its first bit the most significant.
    bits: int
    call: str
    to: str
    grid: str
    snr_db: float
    offset_hz: float
    dt_s: float
    #: False for a WSPR message that only just fits: it has no check, and wants hearing twice.
    sure: bool = True
    drift_hz: float | None = None
    power_dbm: int | None = None
    dial_hz: float | None = None

    @property
    def frequency_hz(self) -> float | None:
        return None if self.dial_hz is None else self.dial_hz + self.offset_hz

    @property
    def band_m(self) -> int | None:
        return next((m for lo, hi, m in AMATEUR_HF_BANDS
                     if self.dial_hz is not None and lo * 1e6 <= self.frequency_hz <= hi * 1e6), None)

    @property
    def hashed(self) -> list[str | None]:
        """The callsigns that came as a hash: the one it was taken for, or None if unknown."""
        return [None if name == "..." else name for name in re.findall(r"<([^>]*)>", self.message)]


@dataclass(frozen=True)
class Transmission:
    """`audio` is at unit amplitude and begins `mode.start_s` into the slot."""
    mode: Mode
    bits: int
    tones: np.ndarray
    audio: np.ndarray


def pack(mode: Mode, text: str) -> int:
    if mode is WSPR:
        return wspr_message.pack(text)
    return int("".join(map(str, message.pack(text))), 2)


def render(mode: Mode, bits: int, hz: float, rate: int) -> Transmission:
    """The audio of a packed message, its frequency named as `mode.names_hz` says."""
    if not 0 <= bits < 1 << mode.bits:
        raise ValueError(f"a {mode.name.upper()} message is {mode.bits} bits")
    if mode is WSPR:
        tones = wspr.symbols(bits)
        return Transmission(mode, bits, tones, wspr.waveform(tones, hz, rate))
    tones = ft8.symbols(np.array([int(c) for c in f"{bits:0{mode.bits}b}"], dtype=np.uint8))
    return Transmission(mode, bits, tones, ft8.waveform(tones, hz, rate))


def decode(mode: Mode, audio: np.ndarray, rate: int, *, slot: float = 0.0, start: int = 0,
           calls: Calls | None = None, dial_hz: float | None = None) -> list[Heard]:
    """Who was heard in the slot that begins at sample `start` of `audio`, at Unix time `slot`.

    Pass the same `calls` from slot to slot: it puts names to hashed callsigns.
    """
    if mode is WSPR:
        return [Heard("wspr", slot, d.message.text, d.bits, d.message.call, "", d.message.grid,
                      d.snr_db, d.hz, d.dt_s, d.sure, d.drift_hz, d.message.power_dbm, dial_hz)
                for d in wspr.decode(audio, rate, start=start, calls=calls)]
    return [Heard("ft8", slot, d.message.text, int("".join(map(str, d.bits)), 2), d.message.call,
                  d.message.to, d.message.grid, d.snr_db, d.hz, d.dt_s, dial_hz=dial_hz)
            for d in ft8.decode(audio, rate, start=start, calls=calls)]


class Listener:
    """Decodes each slot of a stream as it ends.

    Each block comes with the station clock's time at its last sample, so audio lost on the
    way in moves one slot and not those after it.
    """
    #: Kept from before a slot, for transmissions that begin early.
    _LEAD_S = 4.0
    #: Waited after a slot's last symbol is due, for those that begin late.
    LATE_S = 4.5

    #: Where else to look for the slots when nothing is heard in their places, in seconds
    #: before each, and after how many empty ones.
    _ELSEWHERE_S = {"ft8": (3, 6, 9, 12), "wspr": (8, 16, 104, 112)}
    _EMPTY = 2
    #: This many stations this far off together say the clock is wrong.
    _TOGETHER, _OFF_S = 5, 0.8

    def __init__(self, mode: Mode, rate: int, *, dial_hz: float | None = None, late_s: float = LATE_S):
        self.mode, self.rate, self.dial_hz = mode, rate, dial_hz
        self.calls = Calls()
        self.due_s = min(mode.slot_s, mode.start_s + mode.duration_s + late_s)
        self._keep = round((mode.slot_s + max(self._ELSEWHERE_S[mode.name]) + self._LEAD_S) * rate)
        #: How late signals begin by the clock given, once that looks wrong.
        self.clock_off_s: float | None = None
        self._empty = 0
        self._audio = np.zeros(0, dtype=np.float32)
        self._now = 0.0
        self._last: int | None = None

    def push(self, samples: np.ndarray, now: float) -> list[Heard]:
        heard: list[Heard] = []
        for at in range(0, len(samples), self.rate):
            block = samples[at:at + self.rate]
            self._now = now - (len(samples) - at - len(block)) / self.rate
            if self._last is None:
                self._last = self._ended(self._now - len(block) / self.rate)
            self._audio = np.concatenate([self._audio, block])[-self._keep:].astype(np.float32)
            slot = self._ended(self._now)
            if slot < self._last - 1:       # the clock was set back
                self._last = slot
            if slot > self._last:
                heard += self._decode(slot)
        return heard

    def flush(self) -> list[Heard]:
        """What the slot in progress has given so far."""
        return [] if self._last is None else self._decode(self._last + 1)

    def _ended(self, now: float) -> int:
        """The last slot that was over at `now`; a millisecond is not worth a slot's wait."""
        return int(np.floor((now - self.due_s + 1e-3) / self.mode.slot_s))

    def _decode(self, slot: int) -> list[Heard]:
        self._last = slot
        begun = slot * self.mode.slot_s
        start = len(self._audio) - round((self._now - begun) * self.rate)
        if len(self._audio) - max(start, 0) < 0.6 * self.mode.duration_s * self.rate:
            return []
        lead = min(start, round(self._LEAD_S * self.rate))
        heard = decode(self.mode, self._audio[start - lead:] if lead > 0 else self._audio, self.rate,
                       slot=begun, start=lead, calls=self.calls, dial_hz=self.dial_hz)
        self._empty = 0 if heard else self._empty + 1
        if len(heard) >= self._TOGETHER:
            off = float(np.median([h.dt_s for h in heard]))
            self.clock_off_s = off if abs(off) > self._OFF_S else None
        elif self._empty == self._EMPTY:
            self._empty = 0
            self.clock_off_s = self._elsewhere(start)
        return heard

    def _elsewhere(self, start: int) -> float | None:
        """How late the signals begin that lie outside their slots, if there are any."""
        for before in self._ELSEWHERE_S[self.mode.name]:
            at = start - before * self.rate
            if at < 0:
                continue
            until = at + round(self.mode.slot_s * self.rate)
            off = [h.dt_s - before for h in decode(self.mode, self._audio[at:until], self.rate) if h.sure]
            if off:
                half = self.mode.slot_s / 2
                return (float(np.median(off)) + half) % self.mode.slot_s - half
        return None


def clock_remark(off_s: float) -> str:
    return (f"signals begin {abs(off_s):.1f} s {'late' if off_s > 0 else 'early'}: "
            f"the clock that times the slots looks {'fast' if off_s > 0 else 'slow'}")
