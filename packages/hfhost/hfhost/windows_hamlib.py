# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pinned, user-scope Hamlib installation without shell or PATH changes."""
from contextlib import contextmanager
import errno
import hashlib
import http.client
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

from . import windows_tools


HAMLIB_VERSION = '4.7.2'
HAMLIB_URL = (f'https://github.com/Hamlib/Hamlib/releases/download/{HAMLIB_VERSION}/'
              f'hamlib-w64-{HAMLIB_VERSION}.zip')
# GitHub's release asset digest, checked 2026-12-02:
# https://github.com/Hamlib/Hamlib/releases/tag/4.7.2
# https://api.github.com/repos/Hamlib/Hamlib/releases/tags/4.7.2
HAMLIB_SHA256 = '8553bc6c5c6032e8debf99c017e98f58fed7e07e7c25d04815dc3e8bbe3304c7'
INSTALL_LOCK_TIMEOUT = 60


@contextmanager
def _installation_lock(parent):
    """Serialize repair decisions and publication across setup processes."""
    # Keep this inode/name permanently: unlinking it could let a new opener lock
    # a different file while an existing waiter still holds the original one.
    lock_path = parent / '.install.lock'
    with lock_path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt

            def acquire():
                lock.seek(0)
                # Windows permits locking beyond EOF; no initialization write
                # may race with another setup's mandatory byte-range lock.
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            # Also exercise real file locking in offline tests on macOS.
            import fcntl

            def acquire():
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

        deadline = time.monotonic() + INSTALL_LOCK_TIMEOUT
        while True:
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError(f'Another setup holds the Hamlib installation lock at {lock_path}. '
                                     f'Waited {INSTALL_LOCK_TIMEOUT} seconds; let it finish, then run setup again.') from exc
                time.sleep(min(0.1, remaining))
        try:
            yield
        finally:
            release()


def install_directory(environ=None):
    """Return the managed release directory, never a machine-wide location."""
    environ = os.environ if environ is None else environ
    local = environ.get('LOCALAPPDATA')
    if not local:
        raise ValueError('Hamlib installation needs LOCALAPPDATA to locate your user data directory.')
    return Path(local) / 'hfmodem' / 'hamlib' / HAMLIB_VERSION


def _validated_directories(root, environ):
    directories = windows_tools.hamlib_directories(root)
    # Neither PATH nor HAMLIB_BIN can satisfy validation of this installation.
    env = {**environ, 'PATH': ''}
    if all(windows_tools.executable_path(name, env, directories=directories)
           for name in ('rigctl', 'rigctld')):
        return directories
    return []


def installed_directories(environ=None):
    """Only a complete, runnable managed installation enters the resolver."""
    environ = os.environ if environ is None else environ
    if not environ.get('LOCALAPPDATA'):
        return []
    return _validated_directories(install_directory(environ), environ)


def _recovery_copies(target):
    """List old trees first, then completed staging trees eligible for recovery."""
    prefix = f'{target.name}.old-'
    children = list(target.parent.iterdir())
    old = [(path, path) for path in children
           if path.name.startswith(prefix) and path.name[len(prefix):].isdigit()]
    staged = [(path, path / 'extracted') for path in children
              if path.name.startswith(f'.{target.name}-') and (path / '.verified').is_file()]
    return old + staged


def _recover_and_cleanup(target, environ):
    """Under the lock, restore an interrupted swap before retiring any copies."""
    copies = _recovery_copies(target)
    if not target.exists():
        for _, root in copies:
            if _validated_directories(root, environ):
                root.rename(target)
                break
    if not _validated_directories(target, environ):
        return False
    for retired, _ in copies:
        try:
            shutil.rmtree(retired)
        except OSError:
            # A running rigctld can still hold DLLs in the retired tree.
            pass
    return True


def install(environ=None):
    """Download, check, stage and probe both tools before publishing the release."""
    environ = os.environ if environ is None else environ
    target = install_directory(environ)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with _installation_lock(target.parent):
            if _recover_and_cleanup(target, environ):
                return target
        # On the same filesystem as the destination so the final rename is atomic.
        temporary = Path(tempfile.mkdtemp(prefix=f'.{HAMLIB_VERSION}-', dir=target.parent))
        verified = False
        try:
            archive_path = Path(temporary) / 'hamlib.zip'
            digest = hashlib.sha256()
            try:
                with urllib.request.urlopen(HAMLIB_URL, timeout=60) as response, archive_path.open('wb') as out:
                    while chunk := response.read(1024 * 1024):
                        digest.update(chunk)
                        out.write(chunk)
            except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
                raise ValueError(f'Hamlib download failed from {HAMLIB_URL}: {exc}') from exc
            if digest.hexdigest() != HAMLIB_SHA256:
                raise ValueError(f'Hamlib SHA-256 mismatch: expected {HAMLIB_SHA256}, '
                                 f'got {digest.hexdigest()}. Run setup again to retry the download.')
            staged = Path(temporary) / 'extracted'
            staged.mkdir()
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    for entry in archive.infolist():
                        path = PureWindowsPath(entry.filename)
                        if (path.drive or path.root or '..' in path.parts
                                or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                            raise ValueError(f'Unsafe archive path: {entry.filename}')
                    archive.extractall(staged)
            except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as exc:
                raise ValueError(f'Hamlib extraction failed: {exc}') from exc
            with _installation_lock(target.parent):
                # A pre-lock validation can become stale while another setup
                # publishes. Keep the repair decision and both renames locked.
                if _recover_and_cleanup(target, environ):
                    return target
                # The marker is written only after archive verification and
                # extraction, under the lock. Recovery always probes again;
                # another setup cannot consume staging while we publish it.
                (temporary / '.verified').touch()
                if not _validated_directories(staged, environ):
                    raise ValueError('Hamlib validation failed: rigctl.exe and rigctld.exe must both '
                                     'run --version successfully. Run setup again to retry.')
                verified = True
                old = None
                if target.exists():
                    number = 0
                    old = target.with_name(f'{target.name}.old-{number}')
                    while old.exists() or old.is_symlink():
                        number += 1
                        old = target.with_name(f'{target.name}.old-{number}')
                    try:
                        target.rename(old)
                    except OSError as exc:
                        raise ValueError(f'Hamlib repair could not move the existing installation at {target}. '
                                         'Close rigctld/hfmodem, then run setup again. '
                                         f'The existing installation is untouched: {exc}') from exc
                try:
                    staged.rename(target)
                except OSError:
                    if old is not None:
                        try:
                            old.rename(target)
                        except OSError as exc:
                            raise ValueError('Hamlib publication and rollback failed. '
                                             f'The original installation is preserved at {old}; '
                                             f'verified staging is preserved at {staged}. '
                                             f'Close rigctld/hfmodem, then run setup again to recover: {exc}') from exc
                    raise
                _recover_and_cleanup(target, environ)
        finally:
            # Once verified, staging belongs to locked recovery/retirement.
            # A failed swap must never lose its runnable replacement to
            # temporary-directory cleanup, even if rollback also failed.
            if not verified:
                shutil.rmtree(temporary)
    except OSError as exc:
        raise ValueError(f'Hamlib installation failed at {target}: {exc}') from exc
    return target
