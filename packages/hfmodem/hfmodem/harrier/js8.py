# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""JS8: the eight-tone signal of FT8 with an older code, at five speeds.

There is no published description of the signal. The numbers here, the frame layouts,
command and group lists and letter codes in `js8_message`, the word code in `js8_words` and
the wording of replies in `js8_station` were read from the source of JS8Call (GPL-3.0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfmodem.harrier import ldpc
from hfmodem.harrier.eighttone import PASSES, Signal
from hfmodem.harrier.js8_message import Assembler, Frame, Impossible, Message, unpack

_CRC_BITS, _CRC_POLY, _CRC_FLIP = 12, 0x1C06, 42
_ONE_ARRAY = ((4, 2, 5, 6, 1, 3, 0),) * 3
_THREE_ARRAYS = ((0, 6, 2, 3, 5, 4, 1), (1, 5, 0, 2, 3, 6, 4), (2, 5, 0, 6, 4, 1, 3))


def _signal(slot_s: float, start_s: float, symbol_s: float, costas=_THREE_ARRAYS, **window) -> Signal:
    return Signal(slot_s, start_s, symbol_s, costas, mapping=tuple(range(8)), code=ldpc.JS8,
                  parity_first=True, smoothed=False, **window)


@dataclass(frozen=True)
class Speed:
    name: str
    signal: Signal
    #: Whether text uses all 72 bits of a frame.
    dense: bool = True


NORMAL = Speed("normal", _signal(15, 0.5, 0.16, _ONE_ARRAY), dense=False)
FAST = Speed("fast", _signal(10, 0.2, 0.1))
TURBO = Speed("turbo", _signal(6, 0.1, 0.05))
SLOW = Speed("slow", _signal(30, 0.5, 0.32))
ULTRA = Speed("ultra", _signal(4, 0.1, 0.032, earliest_s=-1.5, latest_s=2.0))
SPEEDS = {s.name: s for s in (SLOW, NORMAL, FAST, TURBO, ULTRA)}


@dataclass(frozen=True)
class Decode:
    frame: Frame
    payload: int
    flags: int
    snr_db: float
    hz: float
    dt_s: float


def _crc(n: int) -> int:
    """The check of the 75 bits of a frame and its flags."""
    n <<= 13
    for shift in range(75, -1, -1):
        if n >> shift + _CRC_BITS & 1:
            n ^= _CRC_POLY << shift
    return n ^ _CRC_FLIP


def symbols(speed: Speed, payload: int, flags: int) -> np.ndarray:
    n = payload << 3 | flags
    n = n << _CRC_BITS | _crc(n)
    return speed.signal.symbols(np.array([int(c) for c in f"{n:0{ldpc.JS8.k}b}"], dtype=np.uint8))


def waveform(speed: Speed, payload: int, flags: int, hz: float, rate: int) -> np.ndarray:
    """The audio of one frame at unit amplitude, its lowest tone at `hz`."""
    return speed.signal.waveform(symbols(speed, payload, flags), hz, rate)


def _read(word: np.ndarray) -> tuple[Frame, int, int] | None:
    n = int("".join(map(str, word[:ldpc.JS8.k])), 2)
    said, given = n >> _CRC_BITS, n & (1 << _CRC_BITS) - 1
    if _crc(said) != given:
        return None
    payload, flags = said >> 3, said & 7
    try:
        return unpack(payload, flags), payload, flags
    except Impossible:
        return None


def decode(speed: Speed, audio: np.ndarray, rate: int, *, start: int = 0, low_hz: float = 100.0,
           high_hz: float = 3500.0, passes: int = PASSES) -> list[Decode]:
    """Every frame heard in the slot that begins at sample `start` of `audio`."""
    return [Decode(*h.said, h.snr_db, h.hz, h.dt_s)
            for h in speed.signal.decode(audio, rate, _read, start=start, low_hz=low_hz,
                                         high_hz=high_hz, passes=passes)]


def listen(speed: Speed, audio: np.ndarray, rate: int, *, start: int = 0,
           begins: float = 0.0) -> tuple[list[tuple[float, Decode]], list[Message]]:
    """Every frame and message in a recording whose first slot is at sample `start`.

    `begins` is the time of that slot, and every time returned is counted from the same moment.
    """
    parts, frames, messages = Assembler(speed.signal.slot_s, speed.signal.spacing_hz), [], []
    step = speed.signal.slot_s
    for n in range(max(1, round((len(audio) - start) / rate / step))):
        slot = begins + n * step
        for d in decode(speed, audio, rate, start=start + round(n * step * rate)):
            frames.append((slot, d))
            messages += parts.hear(slot + d.dt_s, d.hz, d.snr_db, d.payload, d.flags, d.frame)
        messages += parts.expire(slot)
    return frames, messages + parts.expire(float("inf"))
