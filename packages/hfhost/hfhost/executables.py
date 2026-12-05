# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Resolve setup and runtime tools to the same validated executable."""
import os
import shutil
import sys

from . import windows_hamlib, windows_tools


def executable_path(name, environ=None, *, required=False):
    """Return a tool path; Windows candidates must pass a version launch probe."""
    if sys.platform == 'win32':
        windows_tools.refresh_path(environ)
        env = os.environ if environ is None else environ
        tool = name.casefold().removesuffix('.exe')
        configured = env.get('HAMLIB_BIN') if tool in ('rigctl', 'rigctld') else None
        directories = windows_tools.hamlib_directories(configured) if configured else ()
        found = (windows_tools.executable_path(name, {**env, 'PATH': ''}, directories=directories)
                 if directories else None)
        if found is None:
            managed = windows_hamlib.installed_directories(env) if tool in ('rigctl', 'rigctld') else ()
            found = windows_tools.executable_path(name, env, directories=managed)
        if found is None and tool in ('rigctl', 'rigctld'):
            local = os.path.expanduser('~/src/radio/hamlib/_install/bin')
            found = windows_tools.executable_path(name, {**env, 'PATH': local})
    else:
        found = (shutil.which(name) if environ is None
                 else shutil.which(name, path=environ.get('PATH', '')))
    if found is None and required:
        raise FileNotFoundError(name + ('.exe' if sys.platform == 'win32' and not name.lower().endswith('.exe') else '')
                                + ' is not installed or has no compatible executable; '
                                'for Hamlib, set HAMLIB_BIN=<bin dir>')
    return found
