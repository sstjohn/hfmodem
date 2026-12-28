# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The CAT helper on the one socket that Windows gives it in place of pipes.

The helper, its parent and a simulated rigctld are real processes here; only the
launch, which Windows does with calls no other system has, is a stand-in.
"""
import io
import json
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import pytest

from hfmodem.core import claim, native, winproc
from hfmodem.tests.core.test_generic_cat_process import (
    test_a_burst_keys_and_unkeys_through_our_own_daemon as test_a_burst_keys_and_unkeys_through_our_own_daemon,
    test_the_helper_unkeys_when_this_process_goes as test_the_helper_unkeys_when_this_process_goes)
from hfmodem.tests.core.test_x6100_pc_process import (
    PARENT, eventually, fake_daemon as fake_daemon, opened as opened, select_ready,
    test_blocked_dispatcher_keeps_heartbeats_and_does_not_delay_helper_loss as test_blocked_dispatcher_keeps_heartbeats_and_does_not_delay_helper_loss,
    test_helper_persistent_keys_full_cat_surface_and_daemon_reap as test_helper_persistent_keys_full_cat_surface_and_daemon_reap,
    test_helper_sigkill_main_records_loss_then_one_daemon_recovery_off as test_helper_sigkill_main_records_loss_then_one_daemon_recovery_off,
    test_helper_stderr_tail_explains_a_failed_open as test_helper_stderr_tail_explains_a_failed_open,
    test_malformed_control_survives_with_one_off_and_daemon_reap as test_malformed_control_survives_with_one_off_and_daemon_reap,
    test_owned_daemon_loss_is_fatal_to_live_main as test_owned_daemon_loss_is_fatal_to_live_main,
    test_wedged_helper_is_stopped_before_main_takes_recovery as test_wedged_helper_is_stopped_before_main_takes_recovery)

pytestmark = [pytest.mark.posix_only('the stand-in launch uses POSIX claims and process identity')]

HELPER = '''
import json, os, socket, sys
from hfmodem.core import claim, native, x6100_pc
link = socket.socket(fileno=os.dup(0))
native.control_channel = lambda: (claim.inherited(9), link, link)
raise SystemExit(x6100_pc.helper(json.loads(sys.argv[-1])))
'''


def spawn(argv, *, claim_fd):
    """`native.spawn_control_helper` with a TCP connection between the two, as on Windows."""
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        here = socket.create_connection(listener.getsockname())
        there, _ = listener.accept()
    if argv[1] == '-m':
        argv = [sys.executable, '-c', HELPER, argv[-1]]
    admission = claim.inherited(claim_fd, launch=True)
    try:
        with there:
            child = native._start(argv, claim._fd(claim_fd), admission.fd, False,
                                  (there.fileno(), subprocess.DEVNULL, subprocess.PIPE), True)
    finally:
        admission.failed()
    child.stdin = child.stdout = here
    return child


@pytest.fixture(autouse=True)
def socket_channel(monkeypatch):
    monkeypatch.setattr(native, 'spawn_control_helper', spawn)


@pytest.mark.parametrize('stop', ['SIGKILL', 'SIGSTOP'], ids=['killed', 'hung'])
def test_the_key_is_released_when_its_program_is_killed_or_hangs(fake_daemon, stop):
    source = PARENT.replace('import json, os, sys, time', (
        'import json, os, sys, time\nfrom hfmodem.core import native\n'
        f'from {__name__} import spawn\nnative.spawn_control_helper = spawn'))
    parent = subprocess.Popen([sys.executable, '-c', source, fake_daemon.endpoint],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    children = []
    try:
        assert select_ready(parent.stdout, 30), 'parent never published ownership'
        line = parent.stdout.readline()
        assert line, parent.stderr.read().decode()
        info = json.loads(line)
        children = [native.NativeChild(info[f'{who}_pid'], info[f'{who}_started'], None, None, None)
                    for who in ('helper', 'daemon')]
        parent.send_signal(getattr(signal, stop))
        eventually(lambda: not any(native.owner_alive(child, deadline=time.monotonic() + 5) for child in children))
        assert [row['command'] for row in fake_daemon.records() if row.get('command', '').startswith('T ')] == ['T 1', 'T 0']
    finally:
        parent.kill()
        parent.wait(timeout=10)
        for child in children:
            assert native.end_bounded(child, 5)
        for stream in (parent.stdin, parent.stdout, parent.stderr):
            stream.close()


# -- the launch, with Windows' own calls faked ------------------------------

@pytest.fixture
def launch(monkeypatch):
    seen = NS(flags=[], alive=True, killed=False, refuse=(), hello=True, said=b'')

    class Process:
        pid, _handle = 41, 7

        def __init__(self):
            self.stdin, self.stderr = io.BytesIO(), io.BytesIO(seen.said)

        def poll(self):
            return None if seen.alive else 1

        def kill(self):
            seen.killed = True

        def wait(self, timeout):
            return 1

    def start(args, *, creationflags, **options):
        seen.flags.append(creationflags)
        if creationflags & winproc.BREAKAWAY and seen.refuse:
            raise PermissionError(5, 'Access is denied')
        return Process()

    def share(end, pid):
        assert pid == 41
        if seen.hello:
            end.send(b'\n')
        return b'info'
    monkeypatch.setattr(winproc, 'python_suspended', start)
    monkeypatch.setattr(winproc, 'resume', lambda entry: None)
    monkeypatch.setattr(native, 'NativeChild', lambda pid, started, *streams: NS(
        pid=pid, _win_entry=NS(pid=pid), stdin=None, stdout=None, stderr=streams[2]))
    monkeypatch.setattr(native, '_record_launch', lambda entry, claim_fd, role: None)
    monkeypatch.setattr('hfmodem.core.winclaim.process_info', lambda pid, handle: ('win:1', None))
    monkeypatch.setattr(claim, 'inherited', lambda fd, launch: NS(failed=lambda: None))
    monkeypatch.setattr(socket.socket, 'share', share, raising=False)
    return seen


def test_the_helper_is_started_outside_our_jobs(launch):
    child = native._spawn_control_helper_windows(['python', '-m', 'x', '{}'], 9)
    with child.stdin as link:
        assert child.stdout is link and launch.flags[0] & winproc.BREAKAWAY and not launch.killed


def test_a_refused_departure_is_left_to_the_helper_to_judge(launch):
    launch.refuse, launch.hello, launch.alive = True, False, False
    launch.said = native.CAT_KEYING_CONTAINED.encode()
    with pytest.raises(claim.ClaimError, match='Start hfmodem from a Command Prompt'):
        native._spawn_control_helper_windows(['python', '-m', 'x', '{}'], 9)
    assert [bool(flags & winproc.BREAKAWAY) for flags in launch.flags] == [True, False] and launch.killed


@pytest.mark.parametrize('inside,limits,dies', [(False, 0, False), (True, 0x2000, True), (True, 0x1000, False)])
def test_a_job_that_would_end_the_helper_is_recognised(monkeypatch, inside, limits, dies):
    def in_job(process, job, answer):
        answer._obj.value = inside
        return True

    def query(job, kind, answer, size, returned):
        assert inside and job is None and kind == 9
        answer._obj.basic.flags = limits
        return True
    monkeypatch.setattr(winproc, '_api', lambda: NS(
        GetCurrentProcess=lambda: -1, IsProcessInJob=in_job, QueryInformationJobObject=query))
    assert winproc.dies_with_launcher() is dies
