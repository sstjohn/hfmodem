# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The pinned SPEEDBIRD source archive, its cache, isolated environment and receipt."""
import hashlib
import json
import os
from pathlib import Path
import zipfile

from interop_kit import CAPS, cache, selection as read_receipt, sha256

KIT = 'speedbird'
HERE = Path(__file__).resolve().parent
VERSION = '0.1.18+20261129.150400'
ARCHIVE_URL = f'https://speedbird.io/downloads/files/SPEEDBIRD-EXP-src-{VERSION}.zip'
ARCHIVE_SHA256 = '9c0a86f1405c5af2bb0ff1e6d8cf192dbf43eb93f9a066cb383a05b59d39a979'
# The archive names its dependencies without versions; these are the tested ones.
REQUIREMENTS = ('numpy==2.5.2', 'scipy==1.18.1', 'numba==0.68.1', 'llvmlite==0.50.0')
MODEM = 'code/libs/speedbird-python/src'
HARNESS_FILES = ('run.py', 'paths.py', 'cli.py', 'prepare.py', 'check.sh', 'checks.py', 'adapter.py')

CACHE = cache(KIT)
RECEIPT = CACHE / 'build.json'


def selection():
    return read_receipt(RECEIPT)


SOURCE = Path(selection().get('source_root', CACHE / 'source' / ARCHIVE_SHA256))
PYTHON = Path(selection().get('python', CACHE / 'venv' / 'bin' / 'python'))


def tree_digest(archive_names, root):
    """The extracted tree, file for file as the archive lists it; anything added there is refused."""
    root = Path(root)
    expected = sorted(name for name in archive_names if not name.endswith('/'))
    present = sorted(path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file())
    if present != expected:
        extra = sorted(set(present) - set(expected))[:3]
        missing = sorted(set(expected) - set(present))[:3]
        raise RuntimeError(f'SPEEDBIRD source at {root} differs from its archive '
                           f'(extra {extra}, missing {missing}); refusing to reset it')
    files = {name: sha256(root / name) for name in expected}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def validate():
    chosen = selection()
    try:
        archive = Path(chosen['archive_path'])
        valid = (chosen['harness_root'] == str(HERE)
                 and chosen['archive_url'] and chosen['archive_sha256'] == sha256(archive)
                 and chosen['source_root'] == str(SOURCE)
                 and chosen['python'] == str(PYTHON) and PYTHON.is_file()
                 and chosen['adapter_sha256'] == sha256(HERE / 'adapter.py'))
        if valid:
            with zipfile.ZipFile(archive) as z:
                valid = chosen['source_sha256'] == tree_digest(z.namelist(), chosen['extract_root'])
    except (OSError, KeyError, zipfile.BadZipFile):
        valid = False
    if not valid:
        raise RuntimeError('SPEEDBIRD source or environment is absent or stale; run the explicit setup command first')


def station_argv(bw, call, registered):
    # -I keeps our environment variables and working directory out of the peer's imports, -B its tree clean.
    return [PYTHON, '-I', '-B', HERE / 'adapter.py', SOURCE / MODEM, 'station', bw, call, str(registered).lower()]


def station_env():
    env = {name: os.environ[name] for name in ('PATH', 'HOME', 'TMPDIR', 'LANG') if name in os.environ}
    return dict(env, NUMBA_CACHE_DIR=str(CACHE / 'numba'), **{name: '1' for name in CAPS})


def provenance():
    chosen = selection()
    return {key: chosen.get(key) for key in ('archive_url', 'archive_sha256', 'version', 'source_root',
                                             'source_sha256', 'python', 'python_version', 'packages',
                                             'harness_root', 'adapter_sha256')}
