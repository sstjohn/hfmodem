# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Maidenhead grids, and the distance and bearing from one place to another."""
import math
import re

GRID = re.compile(r'[A-R]{2}[0-9]{2}(?:[A-X]{2}(?:[0-9]{2})?)?', re.I)


def grid_to_latlon(grid: str) -> tuple[float, float]:
    g = grid.strip().upper()
    lon = (ord(g[0]) - 65) * 20 - 180 + (int(g[2]) * 2)
    lat = (ord(g[1]) - 65) * 10 - 90 + int(g[3])
    if len(g) >= 6:
        lon += (ord(g[4]) - 65) * 5 / 60
        lat += (ord(g[5]) - 65) * 2.5 / 60
        return lat + 1.25 / 60, lon + 2.5 / 60
    return lat + 0.5, lon + 1.0


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(min(h, 1)))


def bearing(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Degrees from true north in which `b` lies from `a`, along the great circle."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    return math.degrees(math.atan2(math.sin(lon2 - lon1) * math.cos(lat2),
                                   math.cos(lat1) * math.sin(lat2)
                                   - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1))) % 360


def compass(degrees: float) -> str:
    return ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')[round(degrees / 45) % 8]


def grid_miles(home, away):
    if all(isinstance(g, str) and GRID.fullmatch(g) for g in (home, away)):
        return distance_km(grid_to_latlon(home), grid_to_latlon(away)) / 1.609344
    return float('inf')
