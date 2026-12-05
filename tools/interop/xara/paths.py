# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Paths and endpoint identity shared by the explicitly invoked interop tools."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from interop_kit import (REPOSITORY, ROOT, configured_path, git, sha256,
                         git_metadata as git_metadata, source_identity as source_identity,
                         validate_kestrel_imports as validate_kestrel_imports,
                         default_cache as kit_cache)

PIN = '09a9201381b00499ada9d9c816bd05bb8f175705'
XARA_URL = 'https://github.com/Tom-Neverwinter/xara-streisand'
RUST_VERSION = '1.90.0'


def default_cache(root):
    return kit_cache('xara', root)


CACHE = configured_path('HFMODEM_INTEROP_CACHE', default_cache(ROOT or REPOSITORY))
TOOLCHAIN = configured_path('HFMODEM_INTEROP_TOOLCHAIN', CACHE / 'toolchain')
RECEIPT = CACHE / 'build.json'


def selection():
    try:
        value = json.loads(RECEIPT.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


XARA = configured_path('HFMODEM_INTEROP_XARA', selection().get('xara_root', CACHE / 'xara'))
PROBE = Path(selection().get('probe_path', CACHE / 'target/release/kestrel-xara-probe')).resolve()


def build_inputs():
    return {name: sha256(HERE / name) for name in
            ('Cargo.toml.in', 'Cargo.lock', 'build.rs', 'src/main.rs')}


def validate_checkout(path, expected):
    try:
        revision = git(path, 'rev-parse', 'HEAD')
        dirty = git(path, 'status', '--porcelain')
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError('Xara is missing; run the explicit setup command first') from error
    if revision != expected or dirty:
        raise RuntimeError(f'Xara must be clean at selected commit {expected}; refusing to reset {path}')
    return revision


def validate_xara():
    return validate_checkout(XARA, selection().get('xara_commit', PIN))


def validate_probe():
    resolved = validate_xara()
    try:
        receipt = json.loads(RECEIPT.read_text())
        valid = (receipt['harness_root'] == str(HERE)
                 and receipt['xara_root'] == str(XARA)
                 and receipt['xara_commit'] == resolved
                 and receipt['requested_ref'] and receipt['source_url']
                 and receipt['probe_path'] == str(PROBE)
                 and receipt['rust_version'] == RUST_VERSION
                 and receipt['build_inputs'] == build_inputs()
                 and receipt['probe_sha256'] == sha256(PROBE))
    except (OSError, ValueError, KeyError):
        valid = False
    if not valid:
        raise RuntimeError('Xara adapter is absent or stale; run the explicit setup command first')
