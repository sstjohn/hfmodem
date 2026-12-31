# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How likely a station is to answer, from what past calls and recent reports show.

One weighted fraction, taken twice. A call counts for more the nearer its hour
of the day is to now. The first fraction is over the station's calls in other
modes and on other bands, starting from a flat guess; the second starts from the
first and adds the calls in this mode on this band. A station with a record is
judged by it, and one without starts level with every other.

A report that somebody heard us joins the first fraction as a call that was
answered, weighted by how close the listener is to the station and how fresh the
report is. A sounding nobody reported joins it as one that was not.

`tools/plan_replay.py` measures the ranking against a log, beside the station's
plain answer rate. The age of a call, the distance, how neighbouring stations did
and how often a station that answered moved mail add nothing measurable there, so
they are left out.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

HOUR_SPREAD = 4.0           # hours either side of now
PRIOR_CHANCE, PRIOR_WEIGHT = 0.3, 2.0
LEVEL_WEIGHT = 2.0          # how many calls the first fraction is worth to the second
REPORT_HALF_LIFE_MIN = 30.0
REPORT_SPREAD_KM = 800.0
UNPLACED = 0.3              # what a report counts for when either place is unknown
REPORTS_AT_MOST = 4.0       # in calls, however many listeners reported


@dataclass(frozen=True)
class Report:
    """Somebody who heard us, or `heard=False` for a sounding nobody reported."""
    at: object
    band_m: int
    call: str = ''
    place: tuple | None = None      # (latitude, longitude)
    heard: bool = True
    weight: float = 1.0


def report_weight(mode, snr):
    """RADE's own readability steps, relative to a fully readable signal."""
    if mode != 'RADEV2' or snr is None:
        return 1.0
    return 1.0 if snr >= 0 else 0.8 if snr >= -4 else 0.6


@dataclass(frozen=True)
class Odds:
    chance: float           # of an answer
    tried: int
    answered: int
    elsewhere: tuple        # (tried, answered) at this station in other modes or on other bands
    last_answer: object
    reports: int            # stations near it that heard us, or were heard here, lately
    silent: bool = False    # nobody listening on the band reported the last sounding there


def station_of(call):
    return call.upper().split('-')[0]


class Evidence:
    """Past calls to gateways as columns, and the reports that go with them."""

    def __init__(self, outcomes, places=None, home=None, reports=()):
        self.places = {call.upper(): place for call, place in (places or {}).items()}
        self.home, self.reports = home, list(reports)
        self._columns = None, {}
        self.outcomes = []
        self.recorded = {}      # path lengths that came with imported calls
        self.learn(outcomes)

    def learn(self, outcomes):
        self.outcomes += [o for o in outcomes if not o.application and o.tried
                          and o.answered is not None]
        known = self.outcomes
        self.recorded |= {o.call: o.distance_km for o in known if o.distance_km is not None}
        self.at = np.array([(o.ended or o.started).timestamp() for o in known])
        self.hour = np.array([o.started.timestamp() % 86400 / 3600 for o in known])
        self.call = np.array([o.call for o in known], dtype=object)
        self.station = np.array([station_of(o.call) for o in known], dtype=object)
        self.band = np.array([o.band_m for o in known])
        self.mode = np.array([o.mode for o in known], dtype=object)
        self.answered = np.array([float(o.answered) for o in known])

    def place(self, call):
        return self.places.get(call.upper()) or self.places.get(station_of(call))

    def path_km(self, call):
        from hfcapture import distance_km
        place = self.place(call)
        return distance_km(self.home, place) if place and self.home else self.recorded.get(call.upper(), math.nan)

    def weights(self, when):
        """What each past call counts for at this moment; nothing for one not yet made."""
        now = when.timestamp()
        apart = np.abs((self.hour - now % 86400 / 3600 + 12) % 24 - 12)
        return (self.at <= now) * np.exp(-apart ** 2 / (2 * HOUR_SPREAD ** 2))

    def on_band(self, band_m, when):
        """The reports of one band up to `when` as columns, made again only when more have come."""
        if self._columns[0] != (len(self.reports), when):
            self._columns = (len(self.reports), when), {}
        if band_m not in self._columns[1]:
            here = sorted((report for report in self.reports if report.band_m == band_m and report.at <= when),
                          key=lambda report: report.at)
            self._columns[1][band_m] = (
                np.array([report.weight * 2.0 ** (-(when - report.at).total_seconds() / 60 / REPORT_HALF_LIFE_MIN)
                          for report in here]),
                np.array([station_of(report.call) for report in here], dtype=object),
                np.radians(np.array([report.place or (math.nan, math.nan) for report in here]).reshape(-1, 2)),
                np.array([report.heard for report in here], dtype=bool))
        return self._columns[1][band_m]

    def heard_near(self, call, band_m, when):
        """(weight, weight that was heard, how many stations it was with, whether the last sounding was
        silent) lately on this band."""
        fresh, station, place, heard = self.on_band(band_m, when)
        if not len(fresh):
            return 0.0, 0.0, 0, False
        latitude, longitude = np.radians(self.place(call) or (math.nan, math.nan))
        # The great circle of `hfcapture.distance_km`, to every reporter at once.
        half = (np.sin((place[:, 0] - latitude) / 2) ** 2
                + math.cos(latitude) * np.cos(place[:, 0]) * np.sin((place[:, 1] - longitude) / 2) ** 2)
        near = np.nan_to_num(np.exp(-(2 * 6371 * np.arcsin(np.sqrt(np.minimum(half, 1))) / REPORT_SPREAD_KM) ** 2 / 2),
                             nan=UNPLACED)
        near[(station == station_of(call)) & (station != '')] = 1.0
        counted = fresh * near
        total = float(counted.sum())
        held = min(1.0, REPORTS_AT_MOST / total) if total else 0.0
        return (total * held, float(counted[heard].sum()) * held, len({*station[heard & (counted > 0.05)]}),
                bool(not heard[-1] and fresh[-1] > 0.05))

    def odds(self, mode, call, band_m, when, weights=None):
        weights = self.weights(when) if weights is None else weights
        call, station = call.upper(), station_of(call)
        same = (self.call == call) & (self.band == band_m) & (self.mode == mode)
        here = (self.station == station) & ~same
        told, good, count, silent = self.heard_near(call, band_m, when)

        def fraction(start, worth, counted):
            return (worth * start + counted @ self.answered) / (worth + counted.sum())

        start = (PRIOR_WEIGHT * PRIOR_CHANCE + good) / (PRIOR_WEIGHT + told)
        around = fraction(start, PRIOR_WEIGHT + told, weights * here)
        chance = fraction(around, LEVEL_WEIGHT, weights * same)
        past = weights > 0
        mine, near = same & past, here & past
        replies = [self.outcomes[i].started for i in np.flatnonzero(mine & (self.answered > 0))]
        return Odds(chance=float(chance),
                    tried=int(mine.sum()), answered=int(self.answered[mine].sum()),
                    elsewhere=(int(near.sum()), int(self.answered[near].sum())),
                    last_answer=max(replies, default=None), reports=count, silent=silent)
