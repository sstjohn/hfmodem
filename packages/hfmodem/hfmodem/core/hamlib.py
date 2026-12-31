# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Locate hamlib and isolate a daemon from the caller's console signals."""
from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import subprocess
import time
import tomllib
from pathlib import Path


RIGCTLD_PORT = 4532

#: Hamlib's numbers for a radio that is another rigctld, and for the one that is no radio.
NET_RIGCTL, DUMMY = 2, 1
NET_NAME, DUMMY_NAME = 'NET rigctl', 'Dummy'
K4_READY_S = 30.0


def startup_seconds(model, default=12.0):
    # A K4 reads identification, options and firmware before it listens.
    return K4_READY_S if str(model) == '2047' else default


def address(host, port) -> str:
    return f'{host}:{port}'


def networked(port) -> bool:
    """Whether a CAT port is a network address, with no device to open."""
    return bool(re.fullmatch(r'[^/\\]+:\d+', str(port or '')))


def relayed(rig, profile) -> bool:
    """Whether a generic rig is reached through somebody else's rigctld and keyed by hfmodem.

    `rig` is the station file's [rig] table and `profile` the resolved one."""
    return (profile.get('audio_chain') == 'generic' and rig.get('cat', 'rigctld') == 'rigctld'
            and profile.get('ptt_backend') in ('rts', 'vox') and not profile.get('cat_port')
            and bool({'host', 'port'} & rig.keys()))


def silence(host, port):
    """Have a rigctld that serves another one never key the radio.

    It takes the other's PTT type as it opens, over its own --set-conf."""
    with socket.create_connection((host, port), timeout=2) as connection:
        connection.sendall(b'\\set_conf ptt_type None\n')
        if connection.recv(128).strip() != b'RPRT 0':
            raise OSError('rigctld did not agree to leave the keying to hfmodem')


def rigctld_bind(environ=None) -> str | None:
    """Return the optional process bind address."""
    environ = os.environ if environ is None else environ
    bind = environ.get('RIGCTLD_BIND') or None
    if bind is not None and bind != '127.0.0.1':
        raise ValueError('RIGCTLD_BIND must be 127.0.0.1 or unset')
    return bind


def rigctld_port(station_path: str | Path | None = None, *, rig=None,
                 environ=None) -> int:
    """Resolve the process override, station's [rig] port, then the default.

    Callers holding a loaded configuration pass its rig to keep the same station.
    Reading only the rig table also supports the cleanup tools' legacy files.
    """
    environ = os.environ if environ is None else environ
    if 'RIGCTLD_PORT' in environ:
        return int(environ['RIGCTLD_PORT'])
    if rig is not None:
        return rig.port
    path = station_path if station_path is not None else environ.get('HFMODEM_STATION')
    if path:
        body = tomllib.loads(Path(path).expanduser().read_text(encoding='utf-8'))
        return body.get('rig', {}).get('port', RIGCTLD_PORT)
    return RIGCTLD_PORT


def _runnable(path):
    return os.path.isfile(path) and (os.name == 'nt' or os.access(path, os.X_OK))


def local_bin(environ=None) -> str | None:
    """Return the operator-selected local build, without guessing a location.

    HAMLIB_LOCAL_BIN overrides [hamlib].local_bin in the private executable
    configuration. HAMLIB_BIN remains the override for every lookup.
    """
    environ = os.environ if environ is None else environ
    if directory := environ.get('HAMLIB_LOCAL_BIN'):
        return directory
    config = environ.get('HFMODEM_EXECUTABLES_CONFIG')
    path = (Path(config).expanduser() if config else
            Path(__file__).resolve().parents[4] / 'operator-data' / 'executables.toml')
    if not path.is_file():
        return None
    directory = tomllib.loads(path.read_text(encoding='utf-8')).get('hamlib', {}).get('local_bin')
    if directory is not None and not isinstance(directory, str):
        raise ValueError('[hamlib] local_bin must be a directory string')
    return directory or None


def executable_path(name, environ=None, *, required=True, prefer_local=False) -> str | None:
    """Find a native Hamlib tool, optionally preferring a configured local build."""
    environ = os.environ if environ is None else environ
    if os.name == 'nt':
        from hfhost import executables
        return executables.executable_path(name, environ, required=required)
    names = [name]
    looked = []

    def in_directory(directory):
        for executable in names:
            candidate = os.path.join(os.path.expanduser(directory), executable)
            looked.append(candidate)
            if _runnable(candidate):
                return candidate
        return None

    configured = environ.get('HAMLIB_BIN')
    if configured:
        if found := in_directory(configured):
            return found
    else:
        looked.append('HAMLIB_BIN (unset)')
    local = local_bin(environ)
    local_first = prefer_local and os.name != 'nt'
    if local and local_first and not configured:
        if found := in_directory(local):
            return found
    path = environ.get('PATH', os.defpath)
    if found := shutil.which(name, path=path):
        return found
    looked.append(f'PATH ({name})')
    if local and not local_first:
        if found := in_directory(local):
            return found
    if not required:
        return None
    raise FileNotFoundError(name + ' not found; looked in ' + ', '.join(looked)
                            + '; install hamlib or export HAMLIB_BIN=<bin dir>')


def rigctld_path(environ=None) -> str:
    return executable_path('rigctld', environ)


def spawn_rigctld(args, **popen_kwargs):
    if os.name == 'nt':
        popen_kwargs['creationflags'] = (popen_kwargs.get('creationflags', 0)
                                         | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        popen_kwargs['start_new_session'] = True
    return subprocess.Popen([rigctld_path(), *args], **popen_kwargs)


def serve_receive_only(host, port, profile, *, claim_fd, ready_s=None):
    """A rigctld with no PTT of its own on the configured CAT port, or None where one already serves.

    It ends with this process, however that ends."""
    from . import native
    from .config import cat_line_argv

    def serving():
        try:
            socket.create_connection((host, port), 1).close()
        except OSError:
            return False
        return True
    if serving() or not profile.get('cat_port'):
        return None
    if host not in ('127.0.0.1', 'localhost'):
        raise OSError(f'no rigctld answers at {host}:{port}')
    argv = [rigctld_path(), '-P', 'NONE', '-m', str(profile['model']), '-r', profile['cat_port'],
            '-s', str(profile['baud']), '--set-conf=ptt_type=None', *cat_line_argv(profile),
            '-T', '127.0.0.1', '-t', str(port)]
    null = os.open(os.devnull, os.O_RDWR)
    try:
        child = native.spawn_native(argv, claim_fd=claim_fd, long_lived=True, device=profile['cat_port'],
                                    streams=(null,) * 3, owned=True)
    finally:
        os.close(null)
    try:
        deadline = time.monotonic() + (startup_seconds(profile['model']) if ready_s is None else ready_s)
        while child.alive() and time.monotonic() < deadline:
            if serving():
                if profile['model'] == NET_RIGCTL:
                    silence(host, port)
                return child
            time.sleep(.1)
        raise OSError(f"rigctld did not start on {profile['cat_port']}")
    except BaseException:
        native._end(child)
        raise


def stop_rigctld(proc, timeout):
    if proc.poll() is not None:
        return proc.returncode
    try:
        if os.name == 'nt':
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
    except ProcessLookupError:
        return proc.wait()
    except OSError:
        proc.kill()
        return proc.wait()
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait()
