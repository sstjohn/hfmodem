# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Where 300 baud packet is usually found on HF.

Lists give a dial, a sideband and a pair of audio tones, which differ from one
program to another. These are the middle of the two tones on the air, worked out from
those: 14105 LSB with 1600 and 1800 Hz is 14103.3 kHz.
"""
from __future__ import annotations

from typing import NamedTuple


class Channel(NamedTuple):
    centre_hz: int
    name: str
    aprs: bool = False


#: By band in metres, the busiest first.
CHANNELS = {
    80: (Channel(3_597_700, 'Net 80'),),
    40: (Channel(7_102_300, 'Net 40'), Channel(7_049_300, 'APRS in Europe', True)),
    30: (Channel(10_149_300, 'APRS worldwide', True), Channel(10_142_300, 'Network 30')),
    20: (Channel(14_103_300, 'Network 105'), Channel(14_101_300, 'APRS in Europe', True),
         Channel(14_098_300, 'APRS in Australia and New Zealand', True)),
}


def usual(band: int, *, aprs: bool = False) -> Channel | None:
    """The first channel of a band, or the first where APRS is sent."""
    return next((c for c in CHANNELS.get(band, ()) if c.aprs or not aprs), None)
