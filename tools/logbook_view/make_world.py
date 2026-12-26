# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Make world.json, the outline map of the station page, from Natural Earth's 1:110m files.

    python tools/logbook_view/make_world.py FOLDER

FOLDER holds these files from the geojson/ folder of release v5.1.2 of
https://github.com/nvkelso/natural-earth-vector; one that differs is refused.
"""
import hashlib
import json
from pathlib import Path
import sys

SOURCES = {
    'land': ('ne_110m_land.geojson', '9e0729ee253ca7d7a5c4ae9395fb1902264c5377c52e224d13dd85010e2835d9'),
    'borders': ('ne_110m_admin_0_boundary_lines_land.geojson', 'd42479fd79552cca4eec7f85fcdca717a790d29ff06be7676f1af0568c6d3f7c'),
    'states': ('ne_110m_admin_1_states_provinces_lines.geojson', 'f204e94d5c4d16c6ce4b59ecb50e264bd95c22b9138d8a994c010c222e186aad'),
}
#: Hundredths of a degree, about half a mile: finer than lines drawn for 1:110,000,000.
SCALE = 100


def lines(geometry):
    kind, points = geometry['type'], geometry['coordinates']
    return {'LineString': [points], 'MultiLineString': points, 'Polygon': points,
            'MultiPolygon': [ring for polygon in points for ring in polygon] if kind == 'MultiPolygon' else ()}[kind]


def small(line):
    """A line as whole hundredths: its first longitude and latitude, then the steps from each point to the next."""
    points = [(round(lon * SCALE), round(lat * SCALE)) for lon, lat, *_ in line]
    points = [point for n, point in enumerate(points) if n == 0 or point != points[n - 1]]
    found, last = [], (0, 0)
    for point in points:
        found += [point[0] - last[0], point[1] - last[1]]
        last = point
    return found


def make(folder):
    world = {}
    for name, (file, digest) in SOURCES.items():
        data = (Path(folder) / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f'{file} is not the one from release v5.1.2')
        world[name] = [small(line) for feature in json.loads(data)['features'] for line in lines(feature['geometry'])]
    return json.dumps(world, separators=(',', ':')) + '\n'


if __name__ == '__main__':
    Path(__file__).with_name('world.json').write_text(make(sys.argv[1]), encoding='ascii')
