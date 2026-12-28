# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Portable native artifact contract shared by setuptools and wheel inspection."""
from email.parser import Parser
import re
from pathlib import Path
import tomllib
import zipfile

PACKAGE = Path(__file__).resolve().parents[1]
ION_TABLES = 'hfmodem/kahu/assets/tables.json'
C2_TABLES = {f'hfmodem/shrike/assets/c2-{size}.table.z' for size in (4140, 8280, 12420, 16560, 20700)}


def targets(package=PACKAGE):
    return tomllib.loads((package / 'native/targets.toml').read_text(encoding='utf-8'))


def limited_api(package=PACKAGE, declarations=None):
    """Claim abi3 only when every PyO3 dependency explicitly enables that floor."""
    floors = []
    for target in (declarations or targets(package)).values():
        if target['kind'] != 'pyo3':
            continue
        cargo = tomllib.loads((package / target['crate'] / 'Cargo.toml').read_text(encoding='utf-8'))
        dependency = cargo['dependencies'].get('pyo3', {})
        features = dependency.get('features', []) if isinstance(dependency, dict) else []
        floor = [feature.removeprefix('abi3-py') for feature in features if feature.startswith('abi3-py')]
        if len(floor) != 1 or not floor[0].isdigit():
            return None
        floors.append(int(floor[0]))
    return f'cp{max(floors)}' if floors else None


def wheel_artifacts(python_tag, abi_tag, platform_tag, declarations=None):
    """Exact installed names for the wheel's tags, independent of the host Python."""
    system = ('windows' if platform_tag == 'win_amd64' else
              'darwin' if platform_tag.startswith('macosx_') else
              'linux' if platform_tag.startswith(('linux_', 'manylinux_', 'musllinux_')) else None)
    if system is None:
        raise ValueError(f'unsupported native platform tag: {platform_tag}')
    if abi_tag == 'abi3':
        # setuptools-rust uses setuptools.get_abi3_suffix(): .pyd on Windows,
        # .abi3.so on Unix. Also allow the exact bare/abi3 module spellings.
        extension = '.pyd' if system == 'windows' else '.so'
        suffixes = (extension, '.abi3' + extension)
    elif re.fullmatch(r'cp[0-9]+', python_tag) and abi_tag == python_tag:
        version = python_tag[2:]
        if system == 'windows':
            suffixes = (f'.{python_tag}-{platform_tag}.pyd',)
        elif system == 'darwin':
            suffixes = (f'.cpython-{version}-darwin.so',)
        else:
            arch = re.sub(r'^(?:linux|(?:manylinux|musllinux)_[0-9]+_[0-9]+)_',
                          '', platform_tag)
            if arch not in ('x86_64', 'aarch64'):
                raise ValueError(f'unsupported native platform tag: {platform_tag}')
            libc = 'musl' if platform_tag.startswith('musllinux_') else 'gnu'
            suffixes = (f'.cpython-{version}-{arch}-linux-{libc}.so',)
    else:
        raise ValueError(f'unsupported native Python/ABI tags: {python_tag}-{abi_tag}')
    return {name: {target['module'].replace('.', '/') + suffix for suffix in suffixes}
            if target['kind'] == 'pyo3' else {target['wheel'][system]}
            for name, target in (declarations or targets()).items()}


def validate_wheel(path, platform_tag, *, python_tag='cp313', pure=False):
    """Check filename, internal tags, purity and the exact declared native payload."""
    path = Path(path)
    floor = limited_api()
    tag = 'py3-none-any' if pure else f'{floor or python_tag}-{ "abi3" if floor else python_tag}-{platform_tag}'
    if not path.name.endswith(f'-{tag}.whl'):
        raise ValueError(f'wheel tag must be {tag}: {path.name}')
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata = [name for name in names if name.endswith('.dist-info/WHEEL')]
        if len(metadata) != 1 or len(names) != len(set(names)):
            raise ValueError('invalid wheel metadata or duplicate members')
        info = Parser().parsestr(archive.read(metadata[0]).decode('utf-8'))
        if info.get_all('Tag') != [tag] or info.get('Root-Is-Purelib') != str(pure).lower():
            raise ValueError(f'wheel metadata tag/purity must match {tag}')
        if path.name.startswith('hfmodem-') and (absent := C2_TABLES - set(names)):
            raise ValueError(f'generated C2 tables missing: {sorted(absent)}')
        if path.name.startswith('hfmodem-') and ION_TABLES not in names:
            raise ValueError(f'{path.name}: generated Ion HF tables missing')
        native = {name for name in names if name.endswith(('.so', '.pyd', '.dll', '.dylib'))}
        matched = set()
        wheel_python, wheel_abi, wheel_platform = info['Tag'].split('-')
        artifacts = {} if pure else wheel_artifacts(wheel_python, wheel_abi, wheel_platform)
        for name, acceptable in artifacts.items():
            found = native & acceptable
            if len(found) != 1:
                raise ValueError(f'native artifacts: {name} requires exactly one of {sorted(acceptable)}; found {sorted(found)}')
            matched.update(found)
        if matched != native:
            raise ValueError(f'unexpected native artifacts: {sorted(native - matched)}')
    return {'tag': tag, 'profile': 'replay/development' if pure else 'native', 'artifacts': sorted(native)}


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    parser.add_argument('--platform', required=True)
    parser.add_argument('--python', default='cp313')
    parser.add_argument('--pure', action='store_true')
    args = parser.parse_args()
    print(json.dumps(validate_wheel(args.wheel, args.platform, python_tag=args.python, pure=args.pure), indent=2))
