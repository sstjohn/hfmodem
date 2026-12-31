# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import ExitStack
import inspect
import io
import queue
import sys
from types import SimpleNamespace

import pytest

from hfmodem.tests.contact.parent_console import source


@pytest.mark.parametrize('stdin_tty', (False, True))
@pytest.mark.parametrize('available', (False, True))
def test_terminal_matches_parent_with_redirected_input_and_missing_tty(
        tools, monkeypatch, stdin_tty, available):
    import chat_terminal as launch
    parent = source()
    parent = parent[parent.index('class Terminal:'):parent.index('\n\nclass Diagnostics:')]

    def exercise(source):
        trace = []
        inherited = io.StringIO('/quit\nenclosing command\nsecond enclosing command\n')
        output = SimpleNamespace(flush=lambda: trace.append('flush-log'))
        streams = SimpleNamespace(stdin=inherited, stdout=output)
        screen = io.StringIO()

        def open_tty(path, flags):
            trace.append(('open', path, flags))
            if not available:
                raise OSError('no controlling terminal')
            return 40

        class Reader:
            def __init__(self, *, target, daemon, args=()):
                trace.append(('reader', target.__name__, daemon, args))

            def start(self):
                trace.append('start-reader')

        readline = SimpleNamespace(
            backend='editline', parse_and_bind=lambda value: trace.append(('bind', value)),
            set_history_length=lambda value: trace.append(('history-length', value)),
            read_history_file=lambda value: trace.append(('history-read', value)))
        monkeypatch.setitem(sys.modules, 'readline', readline)
        namespace = dict(
            sys=streams, queue=queue, threading=SimpleNamespace(Thread=Reader), LineEditor=launch.LineEditor,
            os=SimpleNamespace(environ={}, O_RDWR=2, isatty=lambda fd: stdin_tty, open=open_tty,
                               close=lambda fd: trace.append(('close', fd)),
                               dup=lambda fd: trace.append(('dup', fd)) or fd + 100,
                               dup2=lambda a, b: trace.append(('dup2', a, b))),
            termios=SimpleNamespace(TCSANOW=0, tcgetattr=lambda fd: ('attrs', fd),
                                    tcsetattr=lambda *args: trace.append(('restore', args))),
            io=SimpleNamespace(FileIO=lambda fd, mode: (fd, mode)),
            Log=lambda raw, **kwargs: trace.append(('log', raw, kwargs)) or 'evidence-pipe',
            open=lambda fd, mode, **kwargs: screen)
        exec(source, namespace)
        with ExitStack() as held:
            try:
                terminal = namespace['Terminal'](held, 'history')
            except OSError as error:
                trace.append(('error', str(error)))
            else:
                terminal.write('operator screen\n')
                terminal.write_bbs('page')
                terminal.flush()
                trace.append(('screen', screen.getvalue()))
        return trace, streams.stdout is output, inherited.read()

    actual = exercise(inspect.getsource(launch.Terminal))
    assert actual == exercise(parent)
    assert actual[2] == '/quit\nenclosing command\nsecond enclosing command\n'


PROMPT_CHILD = '''
import fcntl, io, os, signal, sys, termios, threading
from types import SimpleNamespace
from consolelib import hflink, sitor

os.setsid()
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
mode = sys.argv[1]
operator = object.__new__(hflink.OperatorStation if mode == 'hflink' else sitor.Operator)
operator._stop = threading.Event()
operator.output = hflink.Output(io.StringIO())
ctl = SimpleNamespace(lqa={('JOE', 0): None})
operator.host = SimpleNamespace(command=lambda line: 'OK ' + line, names=['14109.0'],
                                modem=SimpleNamespace(ctl=ctl))
operator.hosts = {'ale': SimpleNamespace(server=operator.host)}
operator.lanes = {'sitor': SimpleNamespace(active=False)}
signal.signal(signal.SIGINT, lambda *_: operator._stop.set())
flags = termios.ECHO | termios.ICANON | termios.ISIG
attrs = termios.tcgetattr(0)[3] & flags
with operator.prompt(mode):
    worker = threading.Thread(target=operator.read_commands, daemon=True)
    worker.start()
    while not operator._stop.wait(.01):
        if operator.editor._draft() == 'sta':
            operator.output.line(mode, 'incoming')
            operator._stop.wait()
assert termios.tcgetattr(0)[3] & flags == attrs
print('closed', flush=True)
'''


@pytest.mark.posix_only('requires a controlling POSIX pty with fcntl and termios')
@pytest.mark.parametrize('mode', ['hflink', 'sitor-a'])
def test_prompt_redraw_recall_and_history(tmp_path, mode, tools):
    import os
    import pty
    import select
    import subprocess
    import time

    def session(steps):
        master, slave = pty.openpty()
        env = dict(os.environ, HFMODEM_DATA_DIR=str(tmp_path), TERM='xterm',
                   PYTHONPATH=os.pathsep.join([os.environ['PYTHONPATH'], *sys.path, str(tools)]))
        child = subprocess.Popen([sys.executable, '-c', PROMPT_CHILD, mode], env=env,
                                 stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        screen = b''
        try:
            for wanted, keys in [*steps, (b'closed\r\n', b'')]:
                deadline = time.monotonic() + 10
                while wanted not in screen:
                    assert time.monotonic() < deadline and child.poll() is None, screen
                    if select.select([master], [], [], .1)[0]:
                        screen += os.read(master, 4096)
                screen = screen.partition(wanted)[2]
                if keys:
                    os.write(master, keys)
            assert child.wait(10) == 0
        finally:
            os.close(master)
            if child.poll() is None:
                child.kill()
                child.wait(5)

    prompt = (mode + '> ').encode()
    status = (b'OK STATUS', b'')
    session([(prompt, b'sta'), (b'incoming\r\n' + prompt + b'sta', b'tus\r'),
             status, (prompt, b'\x1b[A\r'), status, (prompt, b'quit\r')])
    history = tmp_path / (mode + '-history')
    assert history.read_text().splitlines()[-2:] == ['status', 'quit']
    steps = [(prompt, b'\x1b[A\x1b[A\r'), status]
    if mode == 'hflink':
        steps += [(prompt, b'sou\t 14\t\r'), (b'OK SOUND 14109.0', b''),
                  (prompt, b'call J\t\r'), (b'OK CALL JOE', b''),
                  (prompt, b'\x12sta\x05\r'), status]
    session([*steps, (prompt, b'\x04')])
    if mode == 'hflink':
        session([(prompt, b'sound all\r'), (b'OK SOUND all', b''), (prompt, b'\x03')])
