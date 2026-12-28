# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""WSPR on a band for each slot, by the schedule that hopping stations share.

WSJT-X's user guide (10.1, Band Hopping) gives each two-minute slot of a twenty-minute cycle
to one band. Stations that follow it meet there."""
from __future__ import annotations

import datetime as dt
import math
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.locator import grid_to_latlon
from hfmodem.core.rig import RigError
from hfmodem.harrier.slot import READY_S, WSPR

#: The band of each slot of the cycle, which begins at minutes 00, 20 and 40.
SCHEDULE = (160, 80, 60, 40, 30, 20, 17, 15, 12, 10)
#: `with` the schedule, `opposite` it, or `mixed`: send with it and listen opposite.
ORDERS = ("with", "opposite", "mixed")
#: The most that may be sent is one slot in this many.
LEAST_EVERY = 3
#: A radio that will not tune this often in a row has a fault.
TUNES = 3
#: How many of the likeliest bands share the slots left over.
LIKELIEST = 3

_DAY, _DUSK, _NIGHT = ((20, 15, 17, 12, 10, 30, 40, 60, 80, 160), (30, 40, 20, 17, 60, 80, 15, 160, 12, 10),
                       (40, 30, 80, 160, 60, 20, 17, 15, 12, 10))


def scheduled(slot: int) -> int:
    return SCHEDULE[slot % len(SCHEDULE)]


def sun_deg(at: float, grid: str) -> float:
    """How high the sun is over a locator, in degrees, to within one."""
    lat, lon = grid_to_latlon(grid)
    day = (at / 86400 - 10957.5)            # days since noon on 2000-01-01
    g = math.radians(357.529 + 0.98560028 * day)
    along = math.radians(280.459 + 0.98564736 * day + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    tilt = math.radians(23.44)
    declination = math.asin(math.sin(tilt) * math.sin(along))
    ascension = math.atan2(math.cos(tilt) * math.sin(along), math.cos(along))
    hour = math.radians((18.697374558 + 24.06570982441908 * day) * 15 + lon) - ascension
    return math.degrees(math.asin(math.sin(math.radians(lat)) * math.sin(declination)
                                  + math.cos(math.radians(lat)) * math.cos(declination) * math.cos(hour)))


def by_daylight(at: float, grid: str) -> tuple[int, ...]:
    """The bands from the likeliest to carry far, by the sun alone."""
    if not grid:
        return _DUSK
    high = sun_deg(at, grid)
    return _DAY if high > 12 else _NIGHT if high < -12 else _DUSK


def likely(at: float, grid: str, evidence: dict[int, float]) -> list[int]:
    """The same, with the bands that were lately heard to carry far put first."""
    order = by_daylight(at, grid)
    return sorted(order, key=lambda band: (-evidence.get(band, 0), order.index(band)))


@dataclass
class Plan:
    """The band of each slot, and whether to send in it. `step` is asked for the slots in turn."""
    listen: tuple[int, ...]
    send: tuple[int, ...] = ()
    order: str = "with"
    #: One slot in this many is sent in, or fewer where the bands to send on come round less often.
    every: int = 5
    #: The bands from the likeliest down, by the time a slot begins.
    likely: Callable[[float], Sequence[int]] = lambda at: _DUSK
    #: How many slots have gone to sending on each band, which keeps them even.
    turns: Counter[int] = field(default_factory=Counter)
    _owed: float = 1.0
    #: The slots last sent in. Those after them, and the same ones a cycle later, are for listening.
    _sent: deque[int] = field(default_factory=lambda: deque(maxlen=len(SCHEDULE)))

    def band(self, slot: int, sending: bool) -> int:
        """Where a slot is spent: always one of `listen`."""
        opposite = self.order == "opposite" or self.order == "mixed" and not sending
        meant = scheduled(slot + len(SCHEDULE) // 2 if opposite else slot)
        if meant in self.listen:
            return meant
        others = [b for b in self.likely(slot * WSPR.slot_s) if b in self.listen]
        if opposite:
            others = [b for b in others if b != scheduled(slot)] or others
        return others[slot % min(LIKELIEST, len(others))]

    def step(self, slot: int) -> tuple[int, bool]:
        self._owed = min(2.0, self._owed + 1 / self.every)
        band = self.band(slot, True)
        if (band not in self.send or self._owed < 1 - 1e-9
                or slot - 1 in self._sent or slot - len(SCHEDULE) in self._sent
                or self.turns[band] > min(self.turns[b] for b in self.send)):
            return self.band(slot, False), False
        self.turns[band] += 1
        self._owed -= 1
        self._sent.append(slot)
        return band, True

    def drop(self, band: int) -> None:
        """Send no more on a band."""
        self.send = tuple(b for b in self.send if b != band)

    def preview(self, slot: int, slots: int = len(SCHEDULE)) -> list[tuple[int, int, bool]]:
        """The slots to come, as they go if nothing gets in the way."""
        ahead = replace(self, turns=self.turns.copy(), _sent=self._sent.copy())
        return [(n, *ahead.step(n)) for n in range(slot, slot + slots)]


def run(air, plan: Plan, dials: dict[int, int], texts: list[str], hz: float, *, first: int = 0,
        times: int = 0, until: float = math.inf, heard) -> int:
    """Spend each slot from `first` on its band, until `times` transmissions are out or the time is up.
    `air` is an open `station_runtime.OnAir`.

    A band the radio will not send on, or stops sending on, is only listened to from then on."""
    sent, failed = Counter(), 0
    air.may_send_on = plan.send
    slot = max(first, air.next_slot())
    while not air.stopped and air.begins(slot) < until and not (times and (air.sent >= times or not plan.send)):
        band, sends = plan.step(slot)
        at = f"{dt.datetime.fromtimestamp(air.begins(slot), dt.timezone.utc):%H:%M}  {band:3} m"
        try:
            air.visit(dials[band])
            failed = 0
        except RigError as error:
            failed += 1
            if failed == TUNES or air.stopped:
                raise
            air.say(f"{at}  {error}" + ("; nothing is sent in this slot" if sends else ""))
            sends = False
        if sends:
            text = texts[sent[band] % len(texts)]
            air.until(air.begins(slot) + air.mode.start_s - 2 * READY_S, heard)
            if air.stopped:
                break
            air.say(f"{at}  sending {text}")
            try:
                air.set_power()
                sent[band] += air.send(text, slot, hz)
            except (RigError, BurstInvalidated) as error:
                if air.stopped or air.station.rig.retired:
                    raise
                plan.drop(band)
                air.may_send_on = plan.send
                air.say(f"{at}  {error}; nothing more is sent on this band")
        elif not failed:
            air.say(f"{at}  listening")
        air.until(air.begins(slot) + air._ear.due_s + 0.3, heard)
        slot = max(slot + 1, air.next_slot())
    if times and not plan.send:
        air.say("no band is left to send on")
    return air.sent
