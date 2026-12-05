# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pinned xara-streisand source, isolated cache and station build receipt."""
from pathlib import Path
import subprocess

from interop_kit import cache, configured_path, git, selection as read_receipt, sha256

KIT = 'xara-streisand'
HERE = Path(__file__).resolve().parent
PIN = 'b0b8a65e8528226b647735f3b453c16ce17c2c17'
XARA_URL = 'https://github.com/Tom-Neverwinter/xara-streisand'
RUST_VERSION = '1.90.0'
PROFILE = 'legacy-hf'
BUILD_INPUTS = ('Cargo.toml.in', 'Cargo.lock', 'build.rs', 'src/main.rs')
HARNESS_FILES = ('paths.py', 'prepare.py', 'cli.py', 'check.sh', 'checks.py') + BUILD_INPUTS
CACHE = cache(KIT)
TOOLCHAIN = configured_path('HFMODEM_INTEROP_TOOLCHAIN', CACHE / 'toolchain')
RECEIPT = CACHE / 'build.json'


def selection():
    return read_receipt(RECEIPT)


XARA = configured_path('HFMODEM_INTEROP_XARA_STREISAND',
                       selection().get('xara_root', CACHE / 'checkouts' / PIN))
PROBE = Path(selection().get('probe_path', CACHE / 'bin' / PIN / 'kestrel-xara-streisand-probe')).resolve()


def build_inputs():
    return {name: sha256(HERE / name) for name in BUILD_INPUTS}


def validate_checkout(path, expected):
    try:
        revision = git(path, 'rev-parse', 'HEAD')
        dirty = git(path, 'status', '--porcelain')
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError('xara-streisand is missing; run the explicit setup command first') from error
    if revision != expected or dirty:
        raise RuntimeError(f'xara-streisand must be clean at selected commit {expected}; refusing to reset {path}')
    return revision


def validate():
    chosen = selection()
    resolved = validate_checkout(XARA, chosen.get('xara_commit', PIN))
    try:
        valid = (chosen['harness_root'] == str(HERE)
                 and chosen['xara_root'] == str(XARA)
                 and chosen['xara_commit'] == resolved
                 and chosen['requested_ref'] and chosen['source_url']
                 and chosen['profile'] == PROFILE
                 and chosen['rust_version'] == RUST_VERSION
                 and chosen['probe_path'] == str(PROBE)
                 and chosen['build_inputs'] == build_inputs()
                 and chosen['probe_sha256'] == sha256(PROBE))
    except (OSError, KeyError):
        valid = False
    if not valid:
        raise RuntimeError('xara-streisand adapter is absent or stale; run the explicit setup command first')


def provenance():
    return dict(selection(), profile=PROFILE, probe_sha256=sha256(PROBE))
