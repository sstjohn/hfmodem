# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Per-user directories: XDG on POSIX, %LOCALAPPDATA%\\hfmodem on Windows."""
from contextlib import contextmanager
import os
import tempfile
from pathlib import Path


def windows_dir(kind):
    return Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local') / 'hfmodem' / kind


def _user_dir(xdg, fallback, kind):
    if os.name == 'nt':
        return windows_dir(kind)
    return Path(os.environ.get(xdg, Path.home() / fallback)) / 'hfmodem'


def installed_data():
    return _user_dir('XDG_DATA_HOME', '.local/share', 'data')


def config_dir():
    return _user_dir('XDG_CONFIG_HOME', '.config', 'config')


def cache_dir():
    return _user_dir('XDG_CACHE_HOME', '.cache', 'cache')


# sun_path holds 104 bytes on macOS (108 on Linux), the terminating NUL included.
SUN_PATH = 104


@contextmanager
def unix_address(path):
    """``path`` as an AF_UNIX address, through a private short alias of its directory when it is too long."""
    path = os.path.abspath(path)
    if len(os.fsencode(path)) < SUN_PATH:
        yield path
        return
    with tempfile.TemporaryDirectory(prefix='hfmodem-', dir='/tmp') as alias:
        os.symlink(os.path.dirname(path), os.path.join(alias, 'd'))
        yield os.path.join(alias, 'd', os.path.basename(path))
