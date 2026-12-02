# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Paths, source identity and the command entry the explicitly invoked peer kits share.

Standard library only: setup runs before any session dependency is installed.
"""
import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

INTEROP = Path(__file__).resolve().parent
REPOSITORY = INTEROP.parents[1]
CAPS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS')


def configured_path(variable, default):
    return Path(os.environ.get(variable, default)).expanduser().resolve()


def default_cache(kit, root):
    requested = os.environ.get('XDG_CACHE_HOME')
    base = Path(requested).expanduser() if requested else Path.home() / '.cache'
    if not base.is_absolute():
        base = Path.home() / '.cache'
    namespace = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]
    return base / 'hfmodem' / f'{kit}-interop' / namespace


ROOT = configured_path('HFMODEM_INTEROP_ROOT', REPOSITORY)


def cache(kit):
    """Each kit keeps its own cache, also under an explicit HFMODEM_INTEROP_CACHE."""
    override = os.environ.get('HFMODEM_INTEROP_CACHE')
    return Path(override).expanduser().resolve() / kit if override else default_cache(kit, ROOT)


def selection(receipt):
    try:
        value = json.loads(Path(receipt).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_receipt(receipt, value):
    temporary = Path(receipt).with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(receipt)


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_metadata(root):
    """Git identity belongs to this exact tree, never an enclosing checkout."""
    try:
        top = subprocess.check_output(['git', '-C', str(root), 'rev-parse', '--show-toplevel'],
                                      text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if Path(top).resolve() != Path(root).resolve():
        return None
    return {'commit': git(root, 'rev-parse', 'HEAD'),
            'tracked_changes': git(root, 'diff', 'HEAD', '--name-only'),
            'status': git(root, 'status', '--porcelain')}


def source_identity(root):
    """Hash runtime packages and their metadata, not a whole release archive."""
    root = Path(root)
    versions, files = {}, {}
    for name in ('hfmodem', 'hfhost', 'creance'):
        project = root / 'packages' / name
        metadata = project / 'pyproject.toml'
        try:
            versions[name] = tomllib.loads(metadata.read_text())['project']['version']
            module = ast.parse((project / name / '__init__.py').read_text())
            declared = [ast.literal_eval(node.value) for node in module.body
                        if isinstance(node, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id == '__version__'
                            for target in node.targets)]
        except (OSError, ValueError, KeyError, SyntaxError) as error:
            raise RuntimeError(f'missing or invalid source package metadata: {metadata}') from error
        if declared != [versions[name]]:
            raise RuntimeError(f'{name} runtime version disagrees with source package metadata')
        files[metadata.relative_to(root).as_posix()] = sha256(metadata)
        for directory, subdirs, names in os.walk(project / name):
            subdirs[:] = sorted(d for d in subdirs if d not in ('tests', '__pycache__', '.pytest_cache'))
            for filename in sorted(names):
                path = Path(directory) / filename
                if path.is_file() and path.suffix not in ('.pyc', '.pyo'):
                    files[path.relative_to(root).as_posix()] = sha256(path)
    if len(set(versions.values())) != 1:
        raise RuntimeError(f'source package versions disagree: {versions}')
    content = {'package_versions': versions, 'files': files}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(content, schema_version=1, sha256=digest,
                scope='three runtime package trees and their pyproject.toml files; '
                      'excludes tests, __pycache__, .pytest_cache, pyc and pyo')


def kestrel_provenance():
    metadata = git_metadata(ROOT)
    return {'kestrel_source_root': str(ROOT),
            'kestrel_source_kind': 'git-checkout' if metadata is not None else 'archive',
            'kestrel_commit': metadata['commit'] if metadata is not None else None,
            'kestrel_tracked_changes': metadata['tracked_changes'] if metadata is not None else None,
            'kestrel_status': metadata['status'] if metadata is not None else None,
            'kestrel_source_identity': source_identity(ROOT)}


def validate_kestrel_imports():
    packages = ('hfmodem', 'hfhost', 'creance')
    for name in packages:
        source = ROOT / 'packages' / name
        if not (source / name / '__init__.py').is_file():
            raise RuntimeError(f'selected Kestrel root {ROOT} is missing packages/{name}; '
                               'refusing an editable-install fallback')
        sys.path.insert(0, str(source))
    for name in packages:
        module = importlib.import_module(name)
        expected = (ROOT / 'packages' / name).resolve()
        if not Path(module.__file__).resolve().is_relative_to(expected):
            raise RuntimeError(f'{name} was already imported outside selected Kestrel root {ROOT}; '
                               'start a fresh interpreter with HFMODEM_INTEROP_ROOT set')


def load_kit(name):
    """Another kit's pins, receipt and station launcher, under a name of its own."""
    module = sys.modules.get(f'{name}_paths')
    if module is None:
        spec = importlib.util.spec_from_file_location(f'{name}_paths', INTEROP / name / 'paths.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


def command_line(doc, here, kinds):
    """check.sh's entry: nice 19, the six thread caps at 1, then setup, selftest or a run kind."""
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print(doc)
        print('Use check.sh setup to fetch the pinned peer; all other commands require setup.')
        print('Use check.sh COMMAND --help for options. No command is part of default builds/tests.')
        return 0 if len(sys.argv) > 1 else 2
    for name in CAPS:
        os.environ[name] = '1'
    try:
        priority = os.getpriority(os.PRIO_PROCESS, 0)
        if priority < 19:
            os.nice(19 - priority)
    except (AttributeError, OSError) as error:
        print(f'warning: unable to set nice 19: {error}', file=sys.stderr)
    kind = sys.argv[1]
    try:
        if kind == 'setup':
            import prepare
            return prepare.main(sys.argv[2:])
        if kind == 'selftest':
            import pytest
            # The repository suite's conftest forbids native launches; these selftests exist to make them.
            return pytest.main(['--noconftest', '-p', 'no:cacheprovider', str(Path(here) / 'checks.py'),
                                str(INTEROP / 'interop_checks.py'), *sys.argv[2:]])
        if kind not in kinds:
            print(f'unknown command: {kind}', file=sys.stderr)
            return 2
        import run
        return run.main()
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2
    except ModuleNotFoundError as error:
        print(f'Missing Python dependency: {error.name}. Select a prepared environment with '
              'HFMODEM_INTEROP_PYTHON=/path/to/venv/bin/python and rerun check.sh.', file=sys.stderr)
        return 2
