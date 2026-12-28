# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import io
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from hfmodem.core import childproc
from hfmodem.core.childproc import start_program_with_owner


@pytest.mark.skipif(os.name == 'nt', reason='Windows has no nice value')
def test_a_child_at_the_lowest_priority_still_starts():
    code = ('import os; from hfmodem.core.childproc import lower_priority; '
            'os.setpriority(os.PRIO_PROCESS, 0, 20); '
            'before = os.getpriority(os.PRIO_PROCESS, 0); lower_priority(10); '
            'assert os.getpriority(os.PRIO_PROCESS, 0) == before >= 19')
    subprocess.run([sys.executable, '-c', code], check=True, timeout=60)


_OWNER = '''
import multiprocessing, os, socket, time

def hold(port, full):
    from hfmodem.core.childproc import end_with_owner
    end_with_owner()
    held = socket.create_server(('127.0.0.1', 0))
    port.put(held.getsockname()[1])
    while True:
        full.put(b'x' * 65536, timeout=60)

if __name__ == '__main__':
    spawn = multiprocessing.get_context('spawn')
    port, full = spawn.Queue(), spawn.Queue(1)
    children = [spawn.Process(target=hold, args=(port, full), daemon=True) for _ in range(2)]
    for child in children:
        child.start()
    print(*[port.get(timeout=60) for _ in children], flush=True)
    time.sleep(120)
'''


def test_children_end_and_let_go_when_their_owner_is_killed(tmp_path):
    """Two that hold each other's queues, stuck on a full one."""
    script = tmp_path / 'owner.py'
    script.write_text(_OWNER)
    with subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True) as owner:
        try:
            ports = [int(port) for port in owner.stdout.readline().split()]
            assert len(ports) == 2
        finally:
            owner.kill()
    end = time.monotonic() + 5
    while ports:
        try:
            socket.create_connection(('127.0.0.1', ports[-1]), 1).close()
        except OSError:
            ports.pop()
        assert time.monotonic() < end, 'a child outlived its owner'
        time.sleep(.05)


_PROGRAM = """
import signal, socket, sys, time
if sys.argv[1] == 'stubborn':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
held = socket.create_server(('127.0.0.1', 0))
with open(sys.argv[2], 'w') as told:
    told.write(f'{held.getsockname()[1]}\\n')
time.sleep(120)
"""

_STARTER = """
import sys, time
from hfmodem.core.childproc import start_program_with_owner
keeper = start_program_with_owner(sys.argv[1:])
print('started', flush=True)
time.sleep(120)
"""


def _port(path):
    end = time.monotonic() + 30
    while not (path.exists() and path.read_text().endswith('\n')):
        assert time.monotonic() < end, 'the program did not start'
        time.sleep(.05)
    return int(path.read_text())


def _answers(port):
    try:
        socket.create_connection(('127.0.0.1', port), 1).close()
    except OSError:
        return False
    return True


@pytest.mark.parametrize('manner', ['ordinary', 'stubborn'])
def test_a_program_ends_when_its_owner_is_killed_and_another_copy_goes_on(tmp_path, manner):
    program = [sys.executable, '-c', _PROGRAM, manner]
    with subprocess.Popen([*program, str(tmp_path / 'other')]) as other:
        try:
            with subprocess.Popen([sys.executable, '-c', _STARTER, *program, str(tmp_path / 'ours')],
                                  stdout=subprocess.PIPE, text=True) as owner:
                try:
                    assert owner.stdout.readline() == 'started\n'
                    ours = _port(tmp_path / 'ours')
                finally:
                    owner.kill()
            end = time.monotonic() + 12
            while _answers(ours):
                assert time.monotonic() < end, 'the program outlived its owner'
                time.sleep(.05)
            assert _answers(_port(tmp_path / 'other'))
        finally:
            other.kill()


def test_a_program_that_ends_by_itself_ends_its_keeper():
    with start_program_with_owner([sys.executable, '-c', 'raise SystemExit(3)']) as keeper:
        assert keeper.wait(30) == 1


@pytest.mark.posix_only('POSIX process groups')
def test_a_group_that_has_ended_unreaped_is_no_error(monkeypatch):
    waits = []
    keeper = SimpleNamespace(pid=201, returncode=-9, stdin=io.BytesIO(), wait=lambda timeout: waits.append(timeout))
    def killpg(pid, number):
        raise PermissionError
    monkeypatch.setattr(childproc.os, 'killpg', killpg)
    childproc.end_program(keeper)
    assert len(waits) == 2


def test_a_station_loads_its_blas_single_threaded_and_leaves_the_environment_alone():
    out = subprocess.run([sys.executable, '-c', """
import os, sys
os.environ['OMP_NUM_THREADS'] = '3'
before = dict(os.environ)
from hfmodem.core import childproc
assert 'numpy' not in sys.modules
childproc.load_single_threaded()
assert dict(os.environ) == before
import numpy as np
many = np.ones((600, 600))
many @ many
if os.path.isdir('/proc/self/task'):
    assert len(os.listdir('/proc/self/task')) == 1
print('ok')
"""], capture_output=True, text=True)
    assert out.stdout == 'ok\n', out.stderr
