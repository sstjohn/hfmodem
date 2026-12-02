# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Resolve the requested opennmsmodem ref and build its adapter; default to the tested commit."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

from interop_kit import git, sha256, write_receipt
from paths import CACHE, HERE, PEER_URL, PIN, RECEIPT, build_inputs, validate_checkout


def fetch_peer(url, requested_ref=PIN):
    """Resolve only on explicit setup; never reset an existing source checkout."""
    override = os.environ.get('HFMODEM_INTEROP_OPENNMS')
    if override:
        supplied = Path(override).expanduser().resolve()
        if supplied.exists() and not (supplied / '.git').exists():
            raise RuntimeError(f'refusing to replace nonempty directory {supplied}')
    remote = CACHE / 'remotes' / (hashlib.sha256(url.encode()).hexdigest()[:16] + '.git')
    if not remote.exists():
        remote.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'init', '--bare', '--quiet', str(remote)], check=True, timeout=30)
    subprocess.run(['git', '-C', str(remote), 'fetch', '--depth=1', '--no-tags',
                    '--', url, requested_ref], check=True, timeout=600)
    resolved = git(remote, 'rev-parse', 'FETCH_HEAD^{commit}')
    source = Path(override).expanduser().resolve() if override else CACHE / 'checkouts' / resolved
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', '-C', str(remote), 'worktree', 'add', '--detach',
                        str(source), resolved], check=True, timeout=120)
    validate_checkout(source, resolved)
    return {'peer_root': str(source), 'peer_commit': resolved,
            'requested_ref': requested_ref, 'source_url': url}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opennms-url', default=PEER_URL,
                        help='Git URL or local mirror used to resolve the explicitly selected ref')
    parser.add_argument('--opennms-ref', default=PIN,
                        help='branch, full commit hash or remote HEAD (default: the tested commit)')
    args = parser.parse_args(argv)
    try:
        cmake = shutil.which('cmake')
        if not cmake:
            raise RuntimeError('CMake 3.13 or later is required on PATH')
        chosen = fetch_peer(args.opennms_url, args.opennms_ref)
        commit = chosen['peer_commit']
        inputs = build_inputs()
        build = CACHE / 'build' / commit
        subprocess.run([cmake, '-S', str(HERE), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release',
                        f'-DOPENNMSMODEM_SOURCE={chosen["peer_root"]}'], check=True, timeout=600)
        subprocess.run([cmake, '--build', str(build), '--parallel', '1', '--target',
                        'kestrel-opennms-probe'], check=True, timeout=3600)
        validate_checkout(Path(chosen['peer_root']), commit)
        if inputs != build_inputs():
            raise RuntimeError('adapter sources changed during compilation; run setup again')
        probe = CACHE / 'bin' / commit / 'kestrel-opennms-probe'
        probe.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / 'kestrel-opennms-probe', probe)
        receipt = dict(chosen, harness_root=str(HERE), build_inputs=inputs,
                       probe_path=str(probe), probe_sha256=sha256(probe))
        write_receipt(RECEIPT, receipt)
        print(f'Ready: {probe} (requested {args.opennms_ref}, resolved {commit})')
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'setup failed: {error}')
        return 1
