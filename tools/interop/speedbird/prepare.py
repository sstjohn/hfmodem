# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fetch and verify the pinned SPEEDBIRD source archive and prepare its own Python environment."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from interop_kit import sha256, write_receipt
from paths import (ARCHIVE_SHA256, ARCHIVE_URL, CACHE, HERE, MODEM, RECEIPT, REQUIREMENTS, station_env,
                   tree_digest)


def fetch(url, digest):
    """The archive is pinned by its sha256; a download that differs is discarded."""
    archive = CACHE / 'downloads' / f'{digest}.zip'
    if archive.is_file() and sha256(archive) == digest:
        return archive
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as part:
        local = Path(url).expanduser()
        if local.is_file():
            shutil.copyfileobj(local.open('rb'), part)
        else:
            request = urllib.request.Request(url, headers={'User-Agent': 'hfmodem-interop-kit'})
            with urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, part)
    got = sha256(part.name)
    if got != digest:
        os.unlink(part.name)
        raise RuntimeError(f'{url} has sha256 {got}, not the selected {digest}')
    os.replace(part.name, archive)
    return archive


def extract(archive, digest):
    """Unpack once into a directory named by the archive digest; never reset an existing tree.
    An archive whose entries share one top-level folder has its source root there."""
    extracted = CACHE / 'source' / digest
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if not extracted.exists():
            extracted.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(dir=CACHE, prefix='source-'))
            try:
                z.extractall(staging)
                staging.replace(extracted)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    tops = {name.split('/', 1)[0] for name in names}
    root = extracted / tops.pop() if len(tops) == 1 else extracted
    return extracted, names, root if root.is_dir() else extracted


def environment():
    """A venv of its own for the peer's numerical stack, named by interpreter and requirements."""
    key = hashlib.sha256('\n'.join((sys.version, *REQUIREMENTS)).encode()).hexdigest()[:12]
    venv = CACHE / 'venv' / key
    python = venv / 'bin' / 'python'
    if not python.is_file():
        shutil.rmtree(venv, ignore_errors=True)
        subprocess.run([sys.executable, '-m', 'venv', str(venv)], check=True, timeout=300)
        subprocess.run([str(python), '-m', 'pip', 'install', '--quiet', '--no-cache-dir',
                        '--disable-pip-version-check', *REQUIREMENTS], check=True, timeout=3600)
    frozen = subprocess.check_output([str(python), '-m', 'pip', 'freeze', '--all',
                                      '--disable-pip-version-check'], text=True).split()
    missing = set(REQUIREMENTS) - set(frozen)
    if missing:
        raise RuntimeError(f'{venv} lacks {sorted(missing)}; remove it and run setup again')
    version = subprocess.check_output([str(python), '-c', 'import sys; print(sys.version)'], text=True).strip()
    return python, version, frozen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speedbird-url', default=ARCHIVE_URL,
                        help='source archive URL or local file (default: the tested release)')
    parser.add_argument('--speedbird-sha256', default=ARCHIVE_SHA256,
                        help='sha256 the archive must have; required with another --speedbird-url')
    args = parser.parse_args(argv)
    if args.speedbird_url != ARCHIVE_URL and args.speedbird_sha256 == ARCHIVE_SHA256:
        parser.error('another archive needs its own --speedbird-sha256')
    digest = args.speedbird_sha256.lower()
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        archive = fetch(args.speedbird_url, digest)
        extracted, names, source = extract(archive, digest)
        if not (source / MODEM / 'speedbird_python' / 'tnc.py').is_file():
            raise RuntimeError(f'{args.speedbird_url} does not contain {MODEM}/speedbird_python')
        python, version, frozen = environment()
        subprocess.run([str(python), '-I', '-B', '-c', 'import sys; sys.path.insert(0, sys.argv[1]); '
                        'import speedbird_python.tnc, speedbird_python.station.hf', str(source / MODEM)],
                       env=station_env(), check=True, timeout=600)
        tree = tree_digest(names, extracted)
        release = (source / 'VERSION').read_text().strip() if (source / 'VERSION').is_file() else None
        write_receipt(RECEIPT, dict(
            archive_url=args.speedbird_url, archive_sha256=digest, archive_path=str(archive), version=release,
            extract_root=str(extracted), source_root=str(source), source_sha256=tree, python=str(python), python_version=version,
            packages=frozen, harness_root=str(HERE), adapter_sha256=sha256(HERE / 'adapter.py')))
        print(f'Ready: SPEEDBIRD {release or "(unversioned)"} at {source}, environment {python}')
        return 0
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        print(f'setup failed: {error}')
        return 1
