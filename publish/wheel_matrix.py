# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Validate the explicit station-native or replay/development distribution matrix."""
import argparse
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_support', REPO / 'packages/hfmodem/native/build_support.py')
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)


def check_dist(dist, *, profile, platform, python='cp313'):
    if profile == 'native' and not platform:
        raise ValueError('native matrix requires an explicit platform tag')
    result = {}
    for package in ('hfhost', 'hfmodem', 'creance'):
        directory = Path(dist) / package
        wheels, sdists = list(directory.glob('*.whl')), list(directory.glob('*.tar.gz'))
        if len(wheels) != 1 or len(sdists) != 1:
            raise ValueError(f'{package}: expected one sdist and one wheel; found {len(sdists)} sdists and {len(wheels)} wheels')
        if not wheels[0].name.startswith(package + '-'):
            raise ValueError(f'{package}: unexpected distribution {wheels[0].name}')
        result[package] = support.validate_wheel(wheels[0], platform or 'any', python_tag=python,
                                               pure=package != 'hfmodem' or profile == 'pure')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dist', type=Path)
    parser.add_argument('--profile', choices=('native', 'pure'), required=True)
    parser.add_argument('--platform')
    parser.add_argument('--python', default='cp313')
    args = parser.parse_args()
    try:
        print(json.dumps(check_dist(args.dist, profile=args.profile, platform=args.platform, python=args.python), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
