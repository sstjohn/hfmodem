# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Small, device-free tests run against a wheel installed in a fresh venv."""
from pathlib import Path
import os
import re
import subprocess
import sys

import numpy as np
import pytest


def _installed(path):
    assert Path(path).resolve().is_relative_to(Path(sys.prefix).resolve()), path


def test_dsp():
    from hfmodem.core import _dsp, p1_native

    _installed(_dsp.__file__)
    assert p1_native._dsp is _dsp and p1_native.ABS_VARIANT is not None
    audio = np.random.default_rng(813).normal(size=96)
    tables = [np.exp(2j * np.pi * np.arange(16) * f / 16) for f in (3, 5)]
    output = np.empty((2, 81), dtype=np.float64)
    assert _dsp.sliding_magnitudes(audio, 16, tables, output, p1_native.ABS_VARIANT)
    assert output.shape == (2, 81)
    np.testing.assert_allclose(output, p1_native.magnitudes_numpy(audio, 16, tables),
                               rtol=1e-12, atol=1e-12)


def test_p4long():
    from hfmodem.shrike import p4longnative

    _installed(p4longnative.__file__)
    _installed(p4longnative._library_path())
    assert p4longnative.backend is not None
    assert p4longnative._load() is not None
    # Compares native decoding and stop decisions with the Python reference,
    # keeping bits exact and comparing floating-point priors with tolerance.
    p4longnative.backend.self_test()


def test_tablefit():
    from hfmodem.kestrel.banks import fit

    _installed(fit.__file__)
    _installed(fit._library_path())
    assert fit.backend is not None
    # Known answers plus scan, check-search and resultant layout checks.
    fit.backend.self_test()


def test_ion():
    from hfmodem.kahu import draft, receiver, transmit

    _installed(receiver.__file__)
    frame = bytes(draft.LEVELS[7].frame_bytes - 4)
    burst = transmit.Burst(7, 4, None, (frame + draft.crc32(frame).to_bytes(4, 'little'),))
    heard, = receiver.Receiver().feed(transmit.wave(burst))
    assert heard.frames == burst.frames


def test_every_console_mode_opens(tmp_path):
    script = """
from pathlib import Path
import sys
from hfmodem.operator import bootstrap
root, installed = bootstrap.tools_root()
assert installed
bootstrap.environment(root, installed)
from consolelib import modes
for name in modes.KNOWN:
    assert modes.resolve(name).name == name
import console
commands = {(name,) for name in modes.KNOWN}
for rows in console.commands().values():
    for command, _ in rows:
        first, *rest = command.split()
        verbs = rest[0].split('|') if rest and rest[0].islower() and rest[0][0] != '-' else ['']
        commands |= {(name, verb) for verb in verbs
                     for name in (modes.KNOWN if first == 'MODE' else first.split('|'))}
failed = []
for command in sorted(commands):
    try:
        status = console.main([*filter(None, command), '--help'])
    except SystemExit as stop:
        status = stop.code
    if status:
        failed.append(command)
assert not failed, failed
"""
    env = dict(os.environ, HOME=str(tmp_path), XDG_CACHE_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path),
               HFMODEM_CONSOLE_DIRECT='1')
    result = subprocess.run([sys.executable, '-I', '-c', script], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr


def _check_macos_linkage(path, dependencies, commands, deployment):
    """These three standalone binaries need only Apple's system libraries."""
    identities = re.findall(r'cmd LC_ID_DYLIB\s+cmdsize \d+\s+name (.*?) \(offset', commands)
    assert identities == ['@loader_path/' + path.name] or identities == ['@rpath/' + path.name], identities
    # ctypes and Python load these binaries by their installed paths. There are
    # no inter-library dependencies and hence no runpaths to resolve or vendor.
    assert 'cmd LC_RPATH' not in commands, commands
    linked = [line.strip().split(' (compatibility version ', 1)[0]
              for line in dependencies.splitlines()[1:] if line.strip()]
    assert linked and linked[0] == identities[0], dependencies
    for dependency in linked[1:]:
        assert '..' not in Path(dependency).parts, dependency
        assert dependency.startswith(('/usr/lib/', '/System/Library/Frameworks/')), dependency
    minimums = re.findall(r'\bminos ([\d.]+)', commands)
    minimums += re.findall(r'cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version ([\d.]+)', commands)
    assert len(minimums) == 1, commands
    version = lambda value: tuple(map(int, value.split('.'))) + (0,) * (3 - len(value.split('.')))
    assert version(minimums[0]) <= version(deployment), minimums


@pytest.mark.skipif(sys.platform != 'darwin', reason='Mach-O linkage check requires macOS')
def test_macos_linkage():
    import hfmodem
    from hfmodem.core import _dsp
    from hfmodem.shrike import p4longnative
    from hfmodem.kestrel.banks import fit

    _installed(hfmodem.__file__)
    paths = [Path(_dsp.__file__), p4longnative._library_path(), fit._library_path()]
    for path in paths:
        _installed(path)
        assert subprocess.check_output(['lipo', '-archs', str(path)], text=True).strip() == 'arm64'
        dependencies = subprocess.check_output(['otool', '-L', str(path)], text=True)
        print(dependencies)
        commands = subprocess.check_output(['otool', '-l', str(path)], text=True)
        _check_macos_linkage(path, dependencies, commands,
                             os.environ.get('MACOSX_DEPLOYMENT_TARGET', '11.0'))


def _check_linux_linkage(dynamic, versions, glibc):
    """The three binaries need only the C library and the compiler's runtime."""
    assert not re.search(r'\((?:RPATH|RUNPATH|TEXTREL)\)', dynamic), dynamic
    needed = set(re.findall(r'\(NEEDED\).*\[(.+)\]', dynamic))
    system = r'(?:lib(?:c|m|dl|pthread|rt)\.so\.\d|libgcc_s\.so\.1|ld-linux-(?:x86-64|aarch64)\.so\.\d)'
    assert needed and all(re.fullmatch(system, name) for name in needed), needed
    required = {tuple(map(int, v.split('.'))) for v in re.findall(r'\bGLIBC_([\d.]+)', versions)}
    assert required and max(required) <= glibc, max(required, default=None)


@pytest.mark.skipif(sys.platform != 'linux', reason='ELF linkage check requires Linux')
def test_linux_linkage():
    from hfmodem.core import _dsp
    from hfmodem.shrike import p4longnative
    from hfmodem.kestrel.banks import fit

    policy = os.environ.get('HFMODEM_WHEEL_PLATFORM', '')
    floor = re.match(r'manylinux_(\d+)_(\d+)_', policy)
    assert floor, f'not a manylinux platform: {policy!r}'
    for path in [Path(_dsp.__file__), p4longnative._library_path(), fit._library_path()]:
        _installed(path)
        dynamic, versions = (subprocess.check_output(['readelf', option, str(path)], text=True)
                             for option in ('-dW', '-VW'))
        print(dynamic)
        _check_linux_linkage(dynamic, versions, tuple(map(int, floor.groups())))
