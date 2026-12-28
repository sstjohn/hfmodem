# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The powers that a beacon message can state, and ramps through them."""
from __future__ import annotations

import math
from collections.abc import Sequence

from hfmodem.core.config import spell_power


def stated_w(dbm: int) -> float:
    """What a power ending in 0, 3 or 7 dBm stands for: 1, 2 or 5 W, or tenths or tens of them."""
    return float(f"{ {0: 1, 3: 2, 7: 5}[dbm % 10]}e{dbm // 10 - 3}")


def nearest_dbm(watts: float, powers: Sequence[int]) -> int:
    return min(powers, key=lambda p: abs(p - 10 * math.log10(watts * 1000)))


def steps(points: Sequence[float], powers: Sequence[int]) -> tuple[float, ...]:
    """The powers from each of `points` to the next, to be sent over and over.

    A ramp that ends where it began leaves its last step to the next round."""
    turns = []
    for watts in points:
        at = powers.index(nearest_dbm(watts, powers))
        if not math.isclose(stated_w(powers[at]), watts):
            other = at + 1 if stated_w(powers[at]) < watts else at - 1
            near = " or ".join(spell_power(stated_w(powers[n])) for n in sorted({at, other}) if 0 <= n < len(powers))
            raise ValueError(f"a message cannot state {spell_power(watts)}; a ramp turns at {near}")
        turns.append(at)
    if any(a == b for a, b in zip(turns, turns[1:])):
        raise ValueError("a ramp goes from one power to another")
    way = turns[:1]
    for a, b in zip(turns, turns[1:]):
        way += range(a + 1, b + 1) if b > a else range(a - 1, b - 1, -1)
    if way[0] == way[-1]:
        way.pop()
    return tuple(stated_w(powers[n]) for n in way)
