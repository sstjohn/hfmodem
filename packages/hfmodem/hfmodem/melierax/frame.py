# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The minute's time code: which second carries what."""
from __future__ import annotations

import calendar
import datetime as dt

CODE_HZ = 100.0
TICKS_HZ = {"WWV": 1000.0, "WWVH": 1200.0}
TICK_S = 0.005
MINUTE = {10: 1, 11: 2, 12: 4, 13: 8, 15: 10, 16: 20, 17: 40}
HOUR = {20: 1, 21: 2, 22: 4, 23: 8, 25: 10, 26: 20}
DAY = {30: 1, 31: 2, 32: 4, 33: 8, 35: 10, 36: 20, 37: 40, 38: 80, 40: 100, 41: 200}
YEAR = {4: 1, 5: 2, 6: 4, 7: 8, 51: 10, 52: 20, 53: 40, 54: 80}
UT1 = {56: 1, 57: 2, 58: 4}
DST2, LEAP, UT1_PLUS, DST1 = 2, 3, 50, 55


def bcd(value: int, weights: dict[int, int]) -> list[int]:
    """The seconds that carry a one when `value` is sent."""
    out = []
    for decade in (1, 10, 100):
        digit = value // decade % 10
        out += [s for s, w in weights.items() if w // decade in (1, 2, 4, 8)
                and w % decade == 0 and digit & (w // decade)]
    return sorted(out)


def _sunday(year: int, month: int, nth: int) -> dt.date:
    return dt.date(year, month, [w[calendar.SUNDAY] for w in calendar.monthcalendar(year, month)
                                 if w[calendar.SUNDAY]][nth - 1])


def daylight(day: dt.date) -> tuple[bool, bool]:
    """Whether US daylight saving is on as the UTC day begins, and as it ends."""
    start, end = _sunday(day.year, 3, 2), _sunday(day.year, 11, 1)
    return start < day <= end, start <= day < end


def symbols(minute: dt.datetime, dut1: int = 0, dst: tuple | None = None,
            leap: bool = False) -> list[str]:
    """The minute's 60 seconds. `dut1` is in tenths; `dst` defaults to the US rule."""
    dst = daylight(minute.date()) if dst is None else dst
    ones = {*bcd(minute.minute, MINUTE), *bcd(minute.hour, HOUR),
            *bcd(minute.timetuple().tm_yday, DAY), *bcd(minute.year % 100, YEAR),
            *bcd(abs(dut1), UT1)}
    ones |= {s for s, on in ((UT1_PLUS, dut1 >= 0), (DST2, dst[0]), (DST1, dst[1]),
                             (LEAP, leap)) if on}
    return ["hole" if s == 0 else "mark" if s % 10 == 9 else "one" if s in ones else "zero"
            for s in range(60)]
