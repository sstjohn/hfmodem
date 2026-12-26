# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""FT8: 79 symbols of eight-tone Gaussian FSK in a 15 second slot.

The symbol sequence, Costas array, Gray code, pulse and ramp are from Franke,
Somerville and Taylor, "The FT4 and FT8 Communication Protocols", QEX, July/August
2020, sections 4 and 5.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfmodem.harrier import ldpc
from hfmodem.harrier.calls import Calls
from hfmodem.harrier.eighttone import PASSES, Signal
from hfmodem.harrier.message import BITS, Impossible, Message, Unread, crc, unpack, with_crc

SIGNAL = Signal(slot_s=15.0, start_s=0.5, symbol_s=0.16, costas=((3, 1, 4, 0, 6, 5, 2),) * 3,
                mapping=(0, 1, 3, 2, 5, 6, 4, 7), code=ldpc.FT8, parity_first=False, smoothed=True)
SLOT_S, START_S, SYMBOL_S = SIGNAL.slot_s, SIGNAL.start_s, SIGNAL.symbol_s
DURATION_S = SIGNAL.duration_s
waveform = SIGNAL.waveform


@dataclass(frozen=True)
class Decode:
    message: Message
    bits: np.ndarray
    snr_db: float
    hz: float
    dt_s: float
    tones: np.ndarray


def symbols(bits: np.ndarray) -> np.ndarray:
    """The 79 tones that carry a 77-bit message."""
    return SIGNAL.symbols(with_crc(bits))


def _read(word: np.ndarray, calls: Calls) -> Message | None:
    if crc(word[:BITS]) != int("".join(map(str, word[BITS:ldpc.FT8.k])), 2):
        return None
    try:
        return unpack(word[:BITS], calls)
    except Unread as unread:
        kind = word[74:77] @ (4, 2, 1)
        return Message(f"[unread, type {kind}.{word[71:74] @ (4, 2, 1)}: {unread}]")
    except Impossible:
        return None


def decode(audio: np.ndarray, rate: int, *, start: int = 0, calls: Calls | None = None,
           low_hz: float = 100.0, high_hz: float = 3500.0, passes: int = PASSES) -> list[Decode]:
    """Every message heard in the slot that begins at sample `start` of `audio`.

    `hz` is the lowest tone, `dt_s` how late the transmission began against its half
    second mark, and `snr_db` the signal over the noise in 2500 Hz.
    """
    calls = calls if calls is not None else Calls()
    out: dict[str, Decode] = {}
    for h in SIGNAL.decode(audio, rate, lambda word: _read(word, calls), start=start,
                           low_hz=low_hz, high_hz=high_hz, passes=passes):
        d = Decode(h.said, h.word[:BITS], h.snr_db, h.hz, h.dt_s, h.tones)
        if h.said.text not in out or h.snr_db > out[h.said.text].snr_db:
            out[h.said.text] = d
    return sorted(out.values(), key=lambda d: d.hz)
