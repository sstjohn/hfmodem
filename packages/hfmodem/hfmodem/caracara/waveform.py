# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The RADE V2 waveform: 14 carriers of free complex values, two 20 ms symbols to a frame, no pilots.

Signals are complex, 8000 samples a second, with the carriers at 1062.5 to 1875 Hz.
"""
from __future__ import annotations

import numpy as np

RATE = 8000
USEFUL, PREFIX = 128, 32
SYMBOL = USEFUL + PREFIX
CARRIERS = np.arange(17, 31)
SPACING = RATE / USEFUL
FRAME_VALUES = 2 * len(CARRIERS)

_BARKER = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1])
END = .15 * np.resize(_BARKER, len(CARRIERS)) * np.where(np.arange(len(CARRIERS)) % 2, -1, 1)
END_SYMBOLS = 6

_WAVES = np.exp(2j * np.pi * np.outer(CARRIERS, np.arange(-PREFIX, USEFUL)) / USEFUL)


def modulate(values, end: bool = True) -> np.ndarray:
    """Samples for frames of 28 complex values, with the end-of-over symbols after them."""
    symbols = np.asarray(values).reshape(-1, len(CARRIERS))
    if end:
        symbols = np.concatenate([symbols, np.tile(END, (END_SYMBOLS, 1))])
    return (symbols @ _WAVES).ravel()


def demodulate(samples, starts, carriers=CARRIERS) -> np.ndarray:
    """Carrier values of the symbols whose prefixes begin at `starts`, read from mid-prefix on."""
    early = PREFIX // 2
    at = np.asarray(starts)[:, None] + PREFIX - early + np.arange(USEFUL)
    waves = np.exp(-2j * np.pi * np.outer(np.arange(USEFUL) - early, carriers) / USEFUL)
    return samples[at] @ waves / USEFUL
