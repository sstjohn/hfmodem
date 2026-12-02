# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The pinned opennmsmodem commit, its cache, receipt and adapter."""
from pathlib import Path
import subprocess

from interop_kit import cache, configured_path, git, selection as read_receipt, sha256

KIT = 'opennms'
HERE = Path(__file__).resolve().parent
PIN = 'adeb0243d5459d22137795856cc5e57c40d18fd0'
PEER_URL = 'https://gitlab.com/nmsgroup/opennmsmodem.git'
BUILD_INPUTS = ('CMakeLists.txt', 'src/main.c', 'port/barrier.h', 'port/audio/CMakeLists.txt',
                'port/audio/port_audio_none.c', 'port/system/CMakeLists.txt', 'port/system/sample_clock.c',
                'port/system/sample_clock.h')
HARNESS_FILES = ('run.py', 'paths.py', 'cli.py', 'prepare.py', 'check.sh', 'checks.py') + BUILD_INPUTS

CACHE = cache(KIT)
RECEIPT = CACHE / 'build.json'


def selection():
    return read_receipt(RECEIPT)


PEER = configured_path('HFMODEM_INTEROP_OPENNMS', selection().get('peer_root', CACHE / 'checkouts' / PIN))
PROBE = Path(selection().get('probe_path', CACHE / 'bin' / PIN / 'kestrel-opennms-probe')).resolve()


def build_inputs():
    return {name: sha256(HERE / name) for name in BUILD_INPUTS}


def validate_checkout(path, expected):
    try:
        revision = git(path, 'rev-parse', 'HEAD')
        dirty = git(path, 'status', '--porcelain')
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError('opennmsmodem is missing; run the explicit setup command first') from error
    if revision != expected or dirty:
        raise RuntimeError(f'opennmsmodem must be clean at selected commit {expected}; refusing to reset {path}')
    return revision


def validate():
    chosen = selection()
    resolved = validate_checkout(PEER, chosen.get('peer_commit', PIN))
    try:
        valid = (chosen['harness_root'] == str(HERE)
                 and chosen['peer_root'] == str(PEER)
                 and chosen['peer_commit'] == resolved
                 and chosen['requested_ref'] and chosen['source_url']
                 and chosen['probe_path'] == str(PROBE)
                 and chosen['build_inputs'] == build_inputs()
                 and chosen['probe_sha256'] == sha256(PROBE))
    except (OSError, KeyError):
        valid = False
    if not valid:
        raise RuntimeError('opennmsmodem adapter is absent or stale; run the explicit setup command first')


def station_argv(bw, call, registered):
    return [PROBE, 'station', bw, call, str(registered).lower()]


def provenance():
    chosen = selection()
    return {'requested_ref': chosen.get('requested_ref', PIN),
            'commit': git(PEER, 'rev-parse', 'HEAD'),
            'source_url': chosen.get('source_url', PEER_URL),
            'dirty': git(PEER, 'status', '--porcelain'),
            'source_root': str(PEER),
            'harness_root': str(HERE),
            'probe_sha256': sha256(PROBE)}
