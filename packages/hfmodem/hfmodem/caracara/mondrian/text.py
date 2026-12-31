# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Three slow bits per frame, repeated every 4.8 seconds."""
from __future__ import annotations

import numpy as np

from .. import station

FRAMES = 40
_ORDER = 49 * np.arange(120) % 120
_SYNC = np.array([1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1])
_STARTS = (3 * np.arange(FRAMES)[:, None] + _ORDER) % 120


def encode(call=None, grid=None):
    bits = np.zeros(120, np.uint8)
    if call:
        bits[_ORDER] = np.r_[_SYNC, station.encode(call, grid)]
    return bits.reshape(FRAMES, 3)


def decode(soft):
    """Rank circular alignments by sync, then check the code and CRC."""
    rows = np.asarray(soft).reshape(120)[_STARTS]
    match = rows[:, :12] @ (1 - 2 * _SYNC)
    for i in np.argsort(-match)[:3]:
        if match[i] < .35 * abs(rows[:, :12]).sum(1).mean():
            break
        message = station.decode(rows[i, 12:])
        if message:
            # A chance CRC on a wrong rotation still has to explain the received bits.
            expected = 1. - 2 * station.encode(*message)
            if rows[i, 12:] @ expected > .75 * abs(rows[i, 12:]).sum():
                return message
    return None
