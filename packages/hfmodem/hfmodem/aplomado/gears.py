# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Gear ladders for sending data and reporting the return path."""
from typing import NamedTuple

from .frames import CROSS, EXT, HALF


class Gear(NamedTuple):
    name: str
    minimum: float
    up: float
    size: int
    count: int
    steady: int = 0


WIDE = (
    Gear('G0', -10, -10, 48, 1),
    Gear('N1', -2.8, -1.3, 128, 2),
    Gear('G1', -2, 0, 128, 2, 4),
    Gear('G1H', 2, 4.8, 192, 3, 5),
    Gear('G2', 4.5, 6.5, 256, 4, 6),
    Gear('G3', 10, 12, 448, 4, 8),
    Gear('G4', 13.2, 14.6, 640, 5, 9),
    Gear('G5', 17.2, 18.8, 832, 5, 9),
    Gear('G6', 21.5, 23, 960, 5, 10),
    Gear('G7', 24, 25.5, 1080, 6, 10),
)
NARROW = (
    Gear('G0', -2, -2, 112, 1),
    Gear('N0', 1.5, 2.5, 152, 2),
    Gear('N1', 4, 5, 136, 3),
    Gear('N1H', 6.8, 7.6, 164, 5),
    Gear('N2H', 11.4, 12.2, 240, 6),
    Gear('N4', 15.2, 16, 320, 6),
    Gear('N5', 20.5, 21.5, 480, 6),
)
BASIC = (
    Gear('G0', 0, 0, 96, 1),
    Gear('N1', 5, 6.5, 128, 3),
    Gear('N2', 10, 11.5, 160, 5),
    Gear('N3', 14, 15.5, 224, 6),
)
EXTRA = {'G1H', 'N0', 'N1H', 'N2H', 'N4', 'N5'}
NARROW_ONLY = {'N0', 'N1H', 'N2', 'N2H', 'N3', 'N4', 'N5'}


def narrow(gear):
    return gear == 'G0' or gear.startswith('N')


def datagram_wait(gear):
    """Seconds before an unacknowledged datagram repeats: a G0 acknowledgement takes 7.9 of them."""
    return 12.5 if gear in ('G0', 'N0') else 9.5 if narrow(gear) else 6


def ladder(small, features):
    if small:
        return NARROW if features & EXT else BASIC
    return tuple(g for g in WIDE if (g.name != 'N1' or features & CROSS)
                 and (g.name != 'G1H' or features & HALF))


def choose(steps, snr, current=None):
    best = steps[0]
    rising = False
    for gear in steps:
        if snr >= (gear.up if rising else gear.minimum):
            best = gear
        if gear.name == current:
            rising = True
    return best.name


def lower(steps, current):
    previous = steps[0]
    for gear in steps:
        if gear.name == current:
            return previous.name
        previous = gear
    return steps[0].name


def capacity(wave, gear):
    """The smaller of 255 blocks and 25 seconds at full redundancy."""
    low, high = 0, wave.capacity(gear, 255)
    while low < high:
        n = (low + high + 1) // 2
        if wave.seconds(gear, 0, n) <= 25:
            low = n
        else:
            high = n - 1
    return low
