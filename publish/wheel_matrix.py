# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Validate the explicit station-native or replay/development distribution matrix."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import tarfile
import tomllib
import zipfile

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ('hfhost', 'hfmodem', 'creance', 'hfcaracara')


def release_metadata(root=REPO, *, tag=None):
    projects = {}
    for name in PACKAGES:
        package = root / 'packages' / name
        project = tomllib.loads((package / 'pyproject.toml').read_text())['project']
        module = ast.parse((package / name / '__init__.py').read_text())
        versions = [ast.literal_eval(node.value) for node in module.body
                    if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == '__version__' for target in node.targets)]
        if versions != [project['version']]:
            raise ValueError(f"{name}: module version {versions} disagrees with metadata {project['version']}")
        projects[name] = project
    modem = projects['hfmodem']
    version = modem['version']
    if any(projects[name]['version'] != version for name in ('hfhost', 'creance')):
        raise ValueError('hfhost, creance and hfmodem versions disagree')
    if tag is not None and tag != 'v' + version:
        raise ValueError(f'release tag {tag} disagrees with hfmodem {version}')
    if any(p['requires-python'] != modem['requires-python'] for p in projects.values()):
        raise ValueError('distribution Python floors disagree')
    nets = projects['hfcaracara']
    major, minor = map(int, nets['version'].split('.')[:2])
    if modem['optional-dependencies'].get('caracara') != [f'hfcaracara>={major}.{minor},<{major + 1}']:
        raise ValueError('hfmodem[caracara] must require the matching hfcaracara version')
    if nets.get('dependencies'):
        raise ValueError('hfcaracara must have no runtime dependencies')
    return dict(version=version, hfcaracara_version=nets['version'], requires_python=modem['requires-python'])


def check_nets(wheel, sdist):
    package = REPO / 'packages/hfcaracara'
    version = tomllib.loads((package / 'pyproject.toml').read_text())['project']['version']
    stem = f'hfcaracara-{version}'
    if wheel.name != stem + '-py3-none-any.whl' or sdist.name != stem + '.tar.gz':
        raise ValueError(f'expected {stem} pure wheel and sdist')
    with zipfile.ZipFile(wheel) as binary, tarfile.open(sdist, 'r:gz') as source:
        for name in ('hfcaracara/caracara.npz', 'hfcaracara/nora.npz', 'hfcaracara/pace.npz',
                     'hfcaracara/train/librivox.tsv'):
            expected = (package / name).read_bytes()
            if not expected or name not in binary.namelist() or binary.read(name) != expected:
                raise ValueError(f'{wheel.name}: missing or incorrect {name}')
            path = f'{stem}/{name}'
            members = [m for m in source if m.name == path]
            if len(members) != 1 or not members[0].isfile() or source.extractfile(members[0]).read() != expected:
                raise ValueError(f'{sdist.name}: missing or incorrect {name}')


def check_dist(dist, *, profile, platform, python='cp313'):
    if profile == 'native' and not platform:
        raise ValueError('native matrix requires an explicit platform tag')
    spec = importlib.util.spec_from_file_location('build_support', REPO / 'packages/hfmodem/native/build_support.py')
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    result = {}
    for package in PACKAGES:
        directory = Path(dist) / package
        wheels, sdists = list(directory.glob('*.whl')), list(directory.glob('*.tar.gz'))
        if len(wheels) != 1 or len(sdists) != 1:
            raise ValueError(f'{package}: expected one sdist and one wheel; found {len(sdists)} sdists and {len(wheels)} wheels')
        if not wheels[0].name.startswith(package + '-'):
            raise ValueError(f'{package}: unexpected distribution {wheels[0].name}')
        result[package] = support.validate_wheel(wheels[0], platform or 'any', python_tag=python,
                                               pure=package != 'hfmodem' or profile == 'pure')
        if package == 'hfcaracara':
            check_nets(wheels[0], sdists[0])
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
    except (ValueError, OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'{exc}\n')
