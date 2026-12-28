# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Offline installed-wheel smoke for chat assets and optional Textual imports."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tomllib
import zipfile

import pytest

from hfmodem.kahu import tables
from hfmodem.tests import hermetic
from hfmodem.tests.kahu.conftest import pexit_compiler as pexit_compiler

REPO = Path(__file__).resolve().parents[5]
pytestmark = pytest.mark.wheel

# pip constructs HTTP session headers even with --no-index. On Linux its
# user_agent() calls vendored distro.version(), which launches lsb_release -a
# and uname -rs. These offline children need no host fingerprint or HTTP agent.
# Keep normal Python startup so the hermetic guard still protects pip/builds.
OFFLINE_PIP = '''
import runpy
from pip._internal.network import session
session.user_agent = lambda: 'hfmodem-offline-wheel-test'
runpy.run_module('pip', run_name='__main__')
'''


def test_offline_pip_skips_linux_host_fingerprint(tmp_path):
    # Exercise the Linux user-agent branch on macOS too. Fail before distro
    # can launch anything, so reverting the wrapper cannot escape the guard.
    script = '''
from types import SimpleNamespace
from pip._internal.network import session
from pip._vendor import distro
def fingerprint_refused():
    raise AssertionError('offline pip inspected the host distribution')
distro.name = lambda: 'test-linux'
distro.version = fingerprint_refused
session.sys = SimpleNamespace(platform='linux')
''' + OFFLINE_PIP
    result = subprocess.run([sys.executable, '-c', script, 'download', '--no-index',
                             '--no-deps', '--dest', str(tmp_path), 'hfmodem-hermetic-missing-package'],
                            env=dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1'),
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 1
    assert 'No matching distribution found' in result.stderr
    assert 'offline pip inspected' not in result.stderr


def test_installed_chat_wheel_without_textual(tmp_path, pexit_compiler):
    if subprocess.run([sys._base_executable, '-c', 'import setuptools'], capture_output=True).returncode:
        pytest.skip(f'{sys._base_executable} has no setuptools to build the wheel with')
    source = tmp_path / 'source'
    package = source / 'packages/hfmodem'
    shutil.copytree(REPO / 'packages/hfmodem', package,
                    ignore=shutil.ignore_patterns('tests', 'build', '*.egg-info', '__pycache__'))
    inventory = REPO / 'publish/operator-tools.toml'
    (source / 'publish').mkdir()
    shutil.copy2(inventory, source / 'publish/operator-tools.toml')
    for name in tomllib.loads(inventory.read_text())['operators']['paths']:
        if Path(name).name.startswith('test_') or name.endswith('.md'):
            continue
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
    output = tmp_path / 'wheels'
    # Use locally installed build tools, with network and build isolation
    # disabled. The source copy keeps build artefacts out of the worktree.
    # The chat assets are the subject, so the build takes setup.py's Python fallback
    # for the P4 LONG kernel: no cargo on the child's PATH.
    path = os.pathsep.join(d for d in os.environ.get('PATH', '').split(os.pathsep)
                           if not shutil.which('cargo', path=d))
    env = dict(os.environ, PATH=path, PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
    # A native run's HFMODEM_NATIVE=1 would pull in setuptools-rust, which the base
    # interpreter need not have.
    env.pop('HFMODEM_NATIVE', None)
    env['HFMODEM_PURE'] = '1'
    # The build validates its C2 tables with numpy, which the base interpreter need not have.
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [env.get('PYTHONPATH'), sysconfig.get_paths()['purelib']]))
    # The guard refuses the build's compiler, so it packs these from the user cache.
    ion = tables.load()
    # setuptools-rust, loaded by every setuptools build, probes for a Rust toolchain.
    hermetic.guard.admit(['rustc'], env)
    result = subprocess.run([sys._base_executable, '-c', OFFLINE_PIP, 'wheel', '--no-index',
                             '--no-deps', '--no-build-isolation', '-w', str(output), str(package)],
                            env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    wheels = list(output.glob('hfmodem-*.whl'))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as wheel:
        assert wheel.read('hfmodem/_operator/tools/logbook_view/chat.mjs') == (
            REPO / 'tools/logbook_view/chat.mjs').read_bytes()
        metadata = wheel.read(next(name for name in wheel.namelist() if name.endswith('.dist-info/METADATA'))).decode()
        assert 'Provides-Extra: tui' in metadata
        assert json.loads(wheel.read('hfmodem/kahu/assets/tables.json')) == ion
        assert any('textual' in line and 'extra == "tui"' in line for line in metadata.splitlines())
    installed = tmp_path / 'installed'
    result = subprocess.run([sys.executable, '-c', OFFLINE_PIP, 'install', '--no-index', '--no-deps',
                             '--no-compile', '--target', str(installed), str(wheels[0])],
                            env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    script = r'''
import importlib
import importlib.abc
from pathlib import Path
import socket
import sys
sys.path.insert(0, sys.argv[1])
class NoTextual(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'textual' or fullname.startswith('textual.'):
            raise AssertionError('line console imported optional Textual')
sys.meta_path.insert(0, NoTextual())
try:
    importlib.import_module('textual')
except AssertionError:
    pass
else:
    raise SystemExit('the Textual block does not hold')
def forbidden(*args, **kwargs):
    raise AssertionError('network factory invoked')
class NoSocket(socket.socket):
    def __new__(cls, *args, **kwargs):
        return forbidden(*args, **kwargs)
socket.socket = NoSocket
socket.create_connection = forbidden
import hfmodem
assert Path(hfmodem.__file__).is_relative_to(Path(sys.argv[1]))
from hfmodem.contact.chat_session import SessionAdapter
from hfmodem.station.client import Client
from hfmodem.station.service import Service
for member in (SessionAdapter, Client, Service):
    assert Path(sys.modules[member.__module__].__file__).is_relative_to(Path(sys.argv[1]))
sys.path.insert(0, str(Path(sys.argv[1]) / 'hfmodem/_operator/tools'))
import chat_terminal
assert Path(chat_terminal.__file__).is_relative_to(Path(sys.argv[1]))
assert chat_terminal.parser() is not None
assert not any(name == 'textual' or name.startswith('textual.') for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', script, str(installed)],
                            cwd=tmp_path, env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
