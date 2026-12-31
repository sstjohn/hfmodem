# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""python tools/logbook_view/make_earth.py FOLDER [--overwrite]"""
import json
import sys
from pathlib import Path

from make_world import lines, small


def simplify(points, tolerance):
    """Douglas-Peucker in degrees. Keep shared endpoints on the date line."""
    x, y = points[0]
    dx, dy = points[-1][0] - x, points[-1][1] - y
    length = dx * dx + dy * dy

    def error(i):
        a, b = points[i][0] - x, points[i][1] - y
        t = max(0, min(1, (a * dx + b * dy) / length)) if length else 0
        return (a - t * dx)**2 + (b - t * dy)**2

    if len(points) > 2:
        i = max(range(1, len(points) - 1), key=error)
        if error(i) > tolerance**2:
            return simplify(points[:i + 1], tolerance)[:-1] + simplify(points[i:], tolerance)
    return [points[0], points[-1]]


def make(folder):
    result = {}
    for key, name, tolerance in [('land', '50m_land', .075), ('borders', '110m_admin_0_boundary_lines_land', .05)]:
        data = json.loads((folder / f'ne_{name}.geojson').read_bytes())
        result[key] = [small(path) for feature in data['features']
                       for ring in lines(feature['geometry']) if len(ring) > 1
                       if len(path := simplify(ring, tolerance)) >= (4 if key == 'land' else 2)]
    return json.dumps(result, separators=(',', ':')) + '\n'


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3) or len(sys.argv) == 3 and sys.argv[2] != '--overwrite':
        raise SystemExit(__doc__)
    text = make(Path(sys.argv[1]))
    with Path(__file__).with_name('earth.json').open('w' if len(sys.argv) == 3 else 'x', encoding='ascii') as out:
        out.write(text)
