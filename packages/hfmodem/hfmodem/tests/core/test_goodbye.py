# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ctrl-G and the first Ctrl-C ask a call to close its link; the second stops it at once."""
import io
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from hfmodem.core import goodbye

if os.name != 'posix':
    pytest.skip('POSIX only: terminal modes and process signals', allow_module_level=True)


class Stopped(BaseException):
    pass


@pytest.fixture
def unkey():
    """The handler a modem has for SIGTERM: it unkeys and leaves."""
    unkeyed = []

    def handler(signum, frame):
        unkeyed.append(signum)
        raise Stopped

    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR2)}
    signal.signal(signal.SIGTERM, handler)
    yield unkeyed
    signal.signal(signal.SIGTERM, before[signal.SIGTERM])
    assert {sig: signal.getsignal(sig) for sig in before} == before


@pytest.fixture
def terminal():
    import pty
    import termios
    master, slave = pty.openpty()

    def modes():
        found = termios.tcgetattr(slave)
        # Darwin marks pending input for retyping when line mode comes back.
        found[3] &= ~getattr(termios, 'PENDIN', 0)
        return found

    before = modes()
    with os.fdopen(os.dup(slave)) as stdin:
        yield master, stdin, modes
    assert modes() == before
    os.close(master)
    os.close(slave)


def until(condition):
    end = time.monotonic() + 3
    while not condition() and time.monotonic() < end:
        time.sleep(.01)
    assert condition()


@pytest.mark.parametrize('ask', ['key', signal.SIGINT, signal.SIGUSR2])
def test_one_request_only_asks(ask, terminal, unkey, capsys):
    master, stdin, modes = terminal
    with goodbye.flight(stdin=stdin) as leaving:
        assert not leaving.requested
        os.write(master, b'x\x07') if ask == 'key' else os.kill(os.getpid(), ask)
        until(lambda: leaving.requested)
        time.sleep(.2)
        leaving.outcome = goodbye.CLOSED
    assert not unkey
    assert capsys.readouterr().out.splitlines() == [
        goodbye.announcement(30), 'operator QRT: closing the link', 'closed cleanly']


def test_the_first_line_says_what_each_key_does():
    assert goodbye.announcement(60) == (
        'Ctrl-G or Ctrl-C: close the link cleanly (60 s max). Press again: unkey and stop now')
    assert goodbye.announcement(60, ctrl_g=False) == (
        'Ctrl-C: close the link cleanly (60 s max). Press again: unkey and stop now')
    assert goodbye.announcement(30, interrupt_closes=False) == (
        'Ctrl-G: close the link cleanly (30 s max). Ctrl-C: unkey and stop now')


@pytest.mark.parametrize('first,second', [('key', 'key'), (signal.SIGINT, signal.SIGINT),
                                          ('key', signal.SIGINT), (signal.SIGUSR2, signal.SIGINT)])
def test_the_second_request_takes_the_unkeying_handler_at_once(first, second, terminal, unkey, capsys):
    master, stdin, modes = terminal

    def press(what):
        os.write(master, b'\x07') if what == 'key' else os.kill(os.getpid(), what)

    with pytest.raises(Stopped), goodbye.flight(stdin=stdin) as leaving:
        press(first)
        until(lambda: leaving.requested)
        if first == signal.SIGUSR2:
            time.sleep(goodbye.COPY_S)
        asked = time.monotonic()
        press(second)
        time.sleep(5)
    assert time.monotonic() - asked < 1
    assert unkey == [signal.SIGTERM]
    assert capsys.readouterr().out.endswith('stopped at once; the link was not closed\n')


def test_the_launchers_copy_of_a_ctrl_c_is_not_a_second_one(unkey):
    with goodbye.flight(stdin=io.StringIO()) as leaving:
        os.kill(os.getpid(), signal.SIGINT)
        until(lambda: leaving.requested)
        os.kill(os.getpid(), signal.SIGUSR2)
        os.kill(os.getpid(), signal.SIGUSR2)
        time.sleep(.1)
    assert not unkey


def test_a_ctrl_c_that_comes_behind_the_launchers_copy_is_not_a_second_one(unkey):
    with goodbye.flight(stdin=io.StringIO()) as leaving:
        os.kill(os.getpid(), signal.SIGUSR2)
        until(lambda: leaving.requested)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(.1)
        assert not unkey
        with pytest.raises(Stopped):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
    assert unkey == [signal.SIGTERM]


def test_the_end_of_the_time_allowed_unkeys(unkey, capsys):
    with pytest.raises(Stopped), goodbye.flight(.3, .1, stdin=io.StringIO()) as leaving:
        os.kill(os.getpid(), signal.SIGUSR2)
        until(lambda: leaving.overdue)
        assert not unkey
        time.sleep(5)
    assert unkey == [signal.SIGTERM]
    assert capsys.readouterr().out.endswith('QRT not confirmed in 0.3 s; stopped locally\n')


def test_a_wait_for_the_channel_stops_on_the_first_request(unkey, capsys):
    with pytest.raises(Stopped), goodbye.flight(waiting=True, stdin=io.StringIO()):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(5)
    assert unkey == [signal.SIGTERM]
    assert capsys.readouterr().out == f'{goodbye.WAITING}\n{goodbye.NOT_LINKED}\n'


def test_once_the_call_begins_the_line_and_the_first_request_change(unkey, capsys):
    with goodbye.flight(waiting=True, stdin=io.StringIO()) as leaving:
        leaving.begin()
        leaving.begin()
        os.kill(os.getpid(), signal.SIGINT)
        until(lambda: leaving.requested)
        leaving.outcome = goodbye.CLOSED
    assert not unkey
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [goodbye.WAITING, goodbye.announcement(goodbye.SECONDS)] and lines[-1] == goodbye.CLOSED


def test_with_no_unkeying_handler_a_second_ctrl_c_interrupts():
    before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(KeyboardInterrupt), goodbye.flight(stdin=io.StringIO()) as leaving:
            os.kill(os.getpid(), signal.SIGINT)
            until(lambda: leaving.requested)
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
    finally:
        signal.signal(signal.SIGTERM, before)


def test_the_terminal_is_left_alone_by_a_background_process(terminal, monkeypatch):
    master, stdin, modes = terminal
    monkeypatch.setattr(goodbye.os, 'tcgetpgrp', lambda fd: os.getpgrp() + 1)
    before = modes()
    with goodbye.keys(lambda: None, stdin=stdin):
        assert modes() == before


def _call(foreground):
    for sig in (signal.SIGTTIN, signal.SIGTTOU):
        signal.signal(sig, signal.SIG_DFL)
    until(lambda: os.tcgetpgrp(0) == os.getpgrp())
    with goodbye.flight() as leaving:
        until(lambda: os.tcgetpgrp(0) != os.getpgrp())
        if foreground:
            until(lambda: leaving.requested)
            leaving.outcome = goodbye.CLOSED
        else:
            time.sleep(.25)
            assert not leaving.requested


def _shell(master, end):
    import fcntl
    import termios
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    signal.signal(signal.SIGTTOU, signal.SIG_IGN)

    def modes():
        found = termios.tcgetattr(0)
        found[3] &= ~getattr(termios, 'PENDIN', 0)
        return found

    saved = modes()
    code = f'from hfmodem.tests.core.test_goodbye import _call; _call({end == "fg"})'
    job = subprocess.Popen([sys.executable, '-c', code], process_group=0)
    try:
        os.tcsetpgrp(0, job.pid)
        until(lambda: not modes()[3] & termios.ICANON)
        active = modes()
        os.tcsetpgrp(0, os.getpgrp())
        shell = saved.copy()
        shell[3] ^= termios.ECHO
        termios.tcsetattr(0, termios.TCSANOW, shell)
        if end == 'input':
            os.write(master, b'shell\n')
        if end == 'fg':
            time.sleep(.25)
            assert modes() == shell
            os.tcsetpgrp(0, job.pid)
            until(lambda: modes() == active)
            os.write(master, b'\x07')
        assert job.wait(timeout=5) == 0
        assert modes() == (saved if end == 'fg' else shell)
        if end == 'input':
            os.set_blocking(0, False)
            assert os.read(0, 64) == b'shell\n'
    finally:
        if job.poll() is None:
            job.kill()
            job.wait(timeout=3)


@pytest.mark.parametrize('end', ['bg', 'input', 'fg'])
def test_keys_follow_the_foreground_job(end):
    import pty
    master, slave = pty.openpty()
    try:
        code = f'from hfmodem.tests.core.test_goodbye import _shell; _shell({master}, {end!r})'
        subprocess.run([sys.executable, '-c', code], stdin=slave, pass_fds=(master,),
                       start_new_session=True, timeout=20, check=True)
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize('stdin', [io.StringIO(), None])
def test_no_terminal_reads_no_keys(stdin, monkeypatch):
    monkeypatch.setattr(goodbye.sys, 'stdin', None)
    before = threading.active_count()
    with goodbye.keys(lambda: None, stdin=stdin) as restore:
        assert threading.active_count() == before
        restore()


BUSY = """import hashlib, io, signal, sys, time
from hfmodem.core import goodbye
def unkey(*_):
    print('unkeyed', flush=True)
    raise SystemExit(1)
signal.signal(signal.SIGTERM, unkey)
with goodbye.flight(stdin=io.StringIO(), stuck=int(sys.argv[2])) as leaving:
    print('ready', flush=True)
    # In C with the interpreter free: no signal interrupts it and no handler runs.
    rounds = 200_000
    began = time.monotonic()
    hashlib.pbkdf2_hmac('sha256', b'', b'', rounds)
    hashlib.pbkdf2_hmac('sha256', b'', b'', int(rounds * float(sys.argv[1]) / (time.monotonic() - began)))
    print('back', leaving.requested, flush=True)
    leaving.outcome = goodbye.CLOSED
"""


def busy(seconds, presses, stuck=goodbye.STUCK):
    child = subprocess.Popen([sys.executable, '-c', BUSY, str(seconds), str(stuck)],
                             stdout=subprocess.PIPE, text=True)
    try:
        while child.stdout.readline() != 'ready\n':
            assert child.poll() is None
        time.sleep(1)
        began = time.monotonic()
        for _ in range(presses):
            child.send_signal(signal.SIGINT)
            time.sleep(.4)
        said, _ = child.communicate(timeout=60)
        return child.returncode, said, time.monotonic() - began
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


@pytest.mark.parametrize('stuck', [goodbye.STUCK, 8])
def test_a_second_ctrl_c_ends_a_modem_whose_main_thread_is_in_c(stuck):
    status, said, took = busy(40, 2, stuck)
    assert status == stuck and took < 6
    assert 'back' not in said and 'unkeyed' not in said


def test_one_ctrl_c_during_long_work_in_c_still_closes_the_link():
    status, said, _ = busy(6, 1)
    assert status == 0
    assert 'operator QRT: closing the link\nback True\n' in said and said.endswith('closed cleanly\n')

