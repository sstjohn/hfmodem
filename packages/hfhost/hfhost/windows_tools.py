# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Discover newly installed Windows tools without restarting the parent shell."""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import platform
import re
import subprocess
import threading


# Remember only entries we appended, including across inherited environments.
# Caller/venv entries stay at the front; discoveries are rebuilt each refresh.
_DISCOVERED_PATH = '_HFMODEM_WINDOWS_DISCOVERED_PATH'
_VERSION_ARGUMENTS = {'flac': '--version', 'rigctl': '--version',
                      'rigctld': '--version', 'ffmpeg': '-version'}
_PROBE_TIMEOUT = 3
_PROBE_CACHE = {}
_ERROR_MODE_LOCK = threading.Lock()


def _architecture(name):
    for architecture, aliases in (
            ('x64', ('win64', 'x64', 'amd64', 'x86_64')),
            ('arm64', ('arm64', 'aarch64')),
            ('x86', ('win32', 'x86', 'i386', 'i686'))):
        if name.casefold() in aliases:
            return architecture
    return None


def _native_architecture(environ):
    return _architecture(environ.get('PROCESSOR_ARCHITEW6432') or platform.machine())


def _compatible_architectures(native):
    return {'x64': {'x64', 'x86'}, 'arm64': {'arm64', 'x64', 'x86'},
            'x86': {'x86'}}.get(native, set())


def _binary_architecture(path):
    """Read a PE machine type without loading or executing the tool."""
    try:
        with open(path, 'rb') as stream:
            header = stream.read(64)
            if len(header) != 64 or header[:2] != b'MZ':
                return None
            stream.seek(int.from_bytes(header[60:64], 'little'))
            coff = stream.read(6)
    except OSError:
        return None
    if len(coff) != 6 or coff[:4] != b'PE\0\0':
        return None
    return {0x14c: 'x86', 0x8664: 'x64', 0xaa64: 'arm64'}.get(
        int.from_bytes(coff[4:6], 'little'), 'unsupported')


def _architecture_order(architectures, native):
    if native in architectures:
        return 0
    if architectures & _compatible_architectures(native):
        return 1
    return 3 if architectures else 2


def _package_order(relative, native, binary=None):
    """Rank architecture hints and numeric versions; the launch decides usability."""
    architectures = {binary} if binary else {
        arch for part in relative.parts[:-1]
        for token in re.split(r'[^a-z0-9_]+', part.casefold())
        if (arch := _architecture(token)) is not None
    }
    rank = _architecture_order(architectures, native)
    # Inspect only package-relative components: parent paths can contain
    # unrelated version numbers. Archive roots normally carry the release.
    versions = re.findall(r'(?<!\d)\d+(?:\.\d+)+(?!\d)', str(relative.parent))
    version = tuple(map(int, versions[-1].split('.'))) if versions else ()
    # Treat 1.5 and 1.5.0 equally; the full path breaks equal-version ties.
    while version and version[-1] == 0:
        version = version[:-1]
    return rank, version


def refresh_path(environ=None):
    """Preserve the venv/process PATH and append registry and WinGet locations.

    This supplies candidates to executable_path; callers launch its returned
    path rather than asking the OS to search this PATH again.
    """
    environ = os.environ if environ is None else environ
    # Keep the expansion view separate from the caller's process overrides.
    # Inherited values and REG_SZ are literal, even when they contain %tokens%.
    variables = {key.lower(): (value, False) for key, value in environ.items()}

    def expand(value, visiting=()):
        def substitute(match):
            name = match[1].lower()
            if name not in variables or name in visiting:
                return match[0]
            text, expandable = variables[name]
            return expand(text, (*visiting, name)) if expandable else text

        return re.sub(r'%([^%]+)%', substitute, value)

    def path_key(path):
        return path.strip().strip('"').casefold()

    previous = {path_key(path) for path in environ.get(_DISCOVERED_PATH, '').split(';') if path}
    paths = [path for path in environ.get('PATH', '').split(';') if path_key(path) not in previous]
    inherited = {path_key(path) for path in paths if path}
    try:
        import winreg
    except ImportError:
        pass
    else:
        for hive, key in (
                (winreg.HKEY_LOCAL_MACHINE,
                 r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'),
                (winreg.HKEY_CURRENT_USER, 'Environment')):
            registry_paths = []
            try:
                with winreg.OpenKey(hive, key) as handle:
                    index = 0
                    while True:
                        try:
                            name, value, kind = winreg.EnumValue(handle, index)
                        except OSError:
                            break
                        index += 1
                        if kind not in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
                            continue
                        expandable = kind == winreg.REG_EXPAND_SZ
                        if name.lower() == 'path':
                            registry_paths.append((value, expandable))
                        else:
                            # HKCU follows HKLM and overrides it case insensitively.
                            variables[name.lower()] = (value, expandable)
            except OSError:
                # A missing or unreadable hive must not hide other locations.
                continue
            # Freeze the machine environment before applying user overrides,
            # including indirect references used by the user's own PATH.
            resolved = {name: (expand(value, (name,)) if expandable else value, False)
                        for name, (value, expandable) in variables.items()}
            for value, expandable in registry_paths:
                paths.extend((expand(value) if expandable else value).split(';'))
            variables = resolved
    # WinGet's machine roots omit the Microsoft component used by user scope.
    native = _native_architecture(environ)
    candidates = {}
    for variable, relative in (('LOCALAPPDATA', 'Microsoft/WinGet'),
                               ('ProgramFiles', 'WinGet'), ('ProgramFiles(x86)', 'WinGet')):
        if not environ.get(variable):
            continue
        root = Path(environ[variable]) / relative
        paths.append(str(root / 'Links'))
        # Portable packages can be extracted below versioned subdirectories.
        # Restrict traversal to the two packages setup can install.
        for package, executable in (('Xiph.FLAC_*', 'flac.exe'),
                                    ('Gyan.FFmpeg_*', 'ffmpeg.exe')):
            for directory in (root / 'Packages').glob(package):
                for path in directory.rglob(executable):
                    if path.is_file():
                        binary = _binary_architecture(path)
                        order = _package_order(path.relative_to(directory.parent), native, binary)
                        candidates[path] = order
    # Stable sorts keep a deterministic lexical tie-break, then prefer newer
    # releases within each architecture rank across all WinGet scopes.
    ordered = sorted(candidates, key=lambda path: (str(path).casefold(), str(path)))
    ordered.sort(key=lambda path: candidates[path][1], reverse=True)
    ordered.sort(key=lambda path: candidates[path][0])
    paths.extend(str(path.parent) for path in ordered)
    unique = {}
    for path in paths:
        path = path.strip().strip('"')
        if path:
            unique.setdefault(path.casefold(), path)
    environ['PATH'] = ';'.join(unique.values())
    environ[_DISCOVERED_PATH] = ';'.join(path for key, path in unique.items() if key not in inherited)


def hamlib_directories(configured):
    """Accept a bin directory or the parent of a standard Hamlib extraction."""
    root = Path(configured).expanduser()
    return [root, *sorted(root.glob('hamlib-w64-*/bin'))]


@contextmanager
def _probe_error_mode():
    """Children inherit the process error mode unless explicitly overridden."""
    if os.name != 'nt':
        yield
        return
    # SetErrorMode is process-wide. Serialize our probes so their saved modes
    # cannot overlap and leave suppression enabled after the last probe exits.
    with _ERROR_MODE_LOCK:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetErrorMode.restype = ctypes.c_uint
        kernel32.SetErrorMode.argtypes = (ctypes.c_uint,)
        kernel32.SetErrorMode.restype = ctypes.c_uint
        previous = kernel32.GetErrorMode()
        # SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX: CREATE_NO_WINDOW
        # alone does not suppress a loader dialog for a missing Hamlib DLL.
        kernel32.SetErrorMode(previous | 0x0001 | 0x8000)
        try:
            yield
        finally:
            kernel32.SetErrorMode(previous)


def _version_succeeds(candidate):
    """Probe without a console or device arguments, once per file revision."""
    try:
        path = Path(candidate).resolve(strict=True)
        argument = _VERSION_ARGUMENTS.get(path.stem.casefold())
        if argument is None or not path.is_file():
            return False
        stat = path.stat()
        key = (os.path.normcase(str(path)), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False
    if key not in _PROBE_CACHE:
        try:
            with _probe_error_mode():
                result = subprocess.run(
                    [str(path), argument], stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=_PROBE_TIMEOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            _PROBE_CACHE[key] = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _PROBE_CACHE[key] = False
    return _PROBE_CACHE[key]


def executable_path(name, environ=None, *, directories=()):
    """Find a tool whose bounded, device-free version launch succeeds."""
    environ = os.environ if environ is None else environ
    native = _native_architecture(environ)
    if os.path.dirname(name):
        candidates = [name]
    else:
        filename = name if name.lower().endswith('.exe') else name + '.exe'
        candidates = [os.path.join(directory.strip('"'), filename)
                      for directory in [*map(os.fspath, directories),
                                        *environ.get('PATH', '').split(';')] if directory]
    candidates = [candidate for candidate in candidates if os.path.isfile(candidate)]
    candidates.sort(key=lambda path: _architecture_order(
        {_binary_architecture(path)} - {None}, native))
    for candidate in candidates:
        if _version_succeeds(candidate):
            return os.path.abspath(candidate)
    return None
