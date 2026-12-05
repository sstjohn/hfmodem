# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import os
import signal
import sys
from types import SimpleNamespace

import pytest

from hfmodem.core import winproc
from hfmodem.operator import bootstrap


@pytest.mark.parametrize('role,python,own_session,expected', [
    ('native', False, False, 0x08000200),
    ('native', True, False, 0x08000200),
    ('supervisor', True, False, 0x08000200),
    ('one-shot', False, True, 0x08000200),
    ('one-shot', True, True, 0x200),
    ('python', True, True, 0x200),
    ('one-shot', False, False, 0),
    ('python', True, False, 0),
    ('terminal', True, True, 0),
    ('terminal', False, False, 0),
])
def test_creation_flags_by_role(role, python, own_session, expected):
    assert winproc.creation_flags(role, python=python, own_session=own_session) == expected


def test_direct_interpreter_preserves_venv_without_mutating_environment(monkeypatch):
    monkeypatch.setattr(sys, '_base_executable', '/base/python')
    monkeypatch.setattr(sys, 'executable', '/venv/python')
    environment = {'PATH': 'selected', '__PYVENV_LAUNCHER__': 'stale'}
    command, child_env = winproc.python_command(['-m', 'hfmodem', 'console'], env=environment)
    assert command == ['/base/python', '-m', 'hfmodem', 'console']
    assert child_env == {'PATH': 'selected', '__PYVENV_LAUNCHER__': '/venv/python'}
    assert environment['__PYVENV_LAUNCHER__'] == 'stale'


def test_suspended_interpreter_adds_only_the_suspend_flag(monkeypatch):
    seen = []
    monkeypatch.setattr(winproc.subprocess, 'Popen', lambda *a, **kw: seen.append((a, kw)))
    winproc.python_suspended(['-m', 'hfmodem'], creationflags=0x200, env={'test': 'kept'}, stdin=-3)
    assert seen == [(([sys._base_executable, '-m', 'hfmodem'],),
                     dict(env={'test': 'kept', '__PYVENV_LAUNCHER__': sys.executable},
                          close_fds=True, creationflags=0x204, stdin=-3))]


@pytest.mark.parametrize('verb', ['console', 'winlink'])
def test_console_relaunch_is_once_on_same_console_and_returns_status(monkeypatch, verb):
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(signal, 'SIGBREAK', 21, raising=False)
    monkeypatch.delenv('HFMODEM_CONSOLE_DIRECT', raising=False)
    calls, handlers = [], {signal.SIGINT: 'int', signal.SIGBREAK: 'break'}

    def set_handler(sig, handler):
        previous, handlers[sig] = handlers[sig], handler
        return previous

    def wait():
        assert all(handler == signal.SIG_IGN for handler in handlers.values())
        return 37

    def popen(command, **options):
        assert all(handler == signal.SIG_IGN for handler in handlers.values())
        calls.append((command, options))
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(signal, 'signal', set_handler)
    monkeypatch.setattr(bootstrap.subprocess, 'Popen', popen)
    monkeypatch.setattr(bootstrap, 'tools_root', lambda: pytest.fail('parent loaded operator'))
    assert getattr(bootstrap, verb)(['--help', 'non-ASCII é']) == 37
    command, options = calls.pop()
    assert command == [sys._base_executable, '-m', 'hfmodem', verb, '--help', 'non-ASCII é']
    assert options == dict(close_fds=True, creationflags=0, stdin=0, stdout=1, stderr=2,
                          env=dict(os.environ, HFMODEM_CONSOLE_DIRECT='1',
                                   __PYVENV_LAUNCHER__=sys.executable))
    assert handlers == {signal.SIGINT: 'int', signal.SIGBREAK: 'break'}
    monkeypatch.setenv('HFMODEM_CONSOLE_DIRECT', '1')
    assert bootstrap._relaunch(verb, []) is None
    assert not calls


@pytest.mark.parametrize('failure', ['spawn', 'wait', 'second-handler'])
def test_relaunch_restores_handlers_after_failure(monkeypatch, failure):
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(signal, 'SIGBREAK', 21, raising=False)
    monkeypatch.delenv('HFMODEM_CONSOLE_DIRECT', raising=False)
    originals = {signal.SIGINT: 'int', signal.SIGBREAK: 'break'}
    handlers = dict(originals)

    def set_handler(sig, handler):
        if failure == 'second-handler' and sig == signal.SIGBREAK and handler == signal.SIG_IGN:
            raise OSError('second-handler')
        previous, handlers[sig] = handlers[sig], handler
        return previous

    def wait():
        assert all(handler == signal.SIG_IGN for handler in handlers.values())
        raise OSError('wait')

    def popen(*args, **kwargs):
        assert all(handler == signal.SIG_IGN for handler in handlers.values())
        if failure == 'spawn':
            raise OSError('spawn')
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(signal, 'signal', set_handler)
    monkeypatch.setattr(bootstrap.subprocess, 'Popen', popen)
    with pytest.raises(OSError, match=failure):
        bootstrap._relaunch('console', [])
    assert handlers == originals


def test_posix_console_does_not_relaunch(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(bootstrap.subprocess, 'Popen', lambda *a, **kw: pytest.fail('relaunch'))
    assert bootstrap._relaunch('console', []) is None


@pytest.mark.parametrize('retirement_started,retired,same_claim,blocked', [
    (False, False, True, False),
    (True, False, True, True),
    (True, True, True, False),
    (True, False, False, False),
])
def test_claim_admission_checks_retained_unresolved_owners(monkeypatch, retirement_started, retired, same_claim, blocked):
    from hfhost import _winlifecycle
    from hfmodem.core import claim, winownership
    key = (1, 2, 3)
    child = SimpleNamespace(retirement_started=retirement_started, retired=retired, proc=None)
    ownership = SimpleNamespace(child=child)
    owners = {1: (key if same_claim else (4, 5, 6), None, ownership)}
    calls = []
    monkeypatch.setattr(winownership, '_owners', owners)
    monkeypatch.setattr(winownership, '_stopped', set())
    monkeypatch.setattr(winownership, '_identity', lambda descriptor: (key, 99))
    monkeypatch.setattr(winownership.os, 'dup', lambda fd: None)
    monkeypatch.setattr(_winlifecycle, 'spawn', lambda *a, **kw: calls.append(kw))
    if blocked:
        with pytest.raises(claim.ClaimError, match='unresolved'):
            winownership.spawn(object(), ['unused'])
        assert not calls
    else:
        winownership.spawn(object(), ['unused'])
        assert len(calls) == 1


@pytest.mark.parametrize('kind', ['stop', 'int'])
def test_cleanup_event_is_set_before_reading_fallible_record(monkeypatch, kind):
    calls = []
    api = SimpleNamespace(OpenEventW=lambda *a: 17,
                          SetEvent=lambda handle: calls.append('set') or 1)
    def damaged(entry):
        calls.append('read')
        raise OSError('unreadable stop record')
    monkeypatch.setattr(winproc, '_api', lambda: api)
    monkeypatch.setattr(winproc, 'event_name', lambda *a: 'synthetic-event')
    monkeypatch.setattr(winproc, '_target_grace', damaged)
    monkeypatch.setattr(winproc.winclaim, 'close_handle', lambda handle: calls.append('close'))
    with pytest.raises(OSError, match='unreadable stop record'):
        winproc._request(kind, object())
    assert calls == ['set', 'close', 'read']
    # Delivery alone, as the stop ladder uses it, never touches the record.
    del calls[:]
    assert winproc.notify(kind, object())
    assert calls == ['set', 'close']


class _Target:
    """A model process that only TerminateProcess can end, on a model clock."""

    def __init__(self, clock, events, pid=1, fault=None):
        self.clock, self.events, self.pid, self.fault = clock, events, pid, fault
        self.identity, self.gone = (pid, 'win:1'), False

    def wait(self, timeout=0):
        if self.fault is not None:
            raise self.fault
        if not self.gone:
            self.clock[0] += timeout
        return self.gone

    def terminate(self):
        self.events.append(('terminate', self.pid, round(self.clock[0], 2)))
        self.gone = True


@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('fault', ['request', 'declaration', 'stdin declaration', 'report', 'observation'])
def test_unowned_stop_terminates_despite_a_failed_step(monkeypatch, fault, error):
    clock, events = [100.0], []
    def damaged(*args):
        raise error(f'{fault} unavailable')
    def report(channel):
        events.append(channel)
        if fault == 'report':
            damaged()
    stdin = object() if fault == 'stdin declaration' else None
    if fault == 'request':
        monkeypatch.setattr(winproc, 'notify', damaged)
    else:
        monkeypatch.setattr(winproc, 'notify', lambda kind, entry: stdin is None)
    if fault in ('declaration', 'stdin declaration'):
        monkeypatch.setattr(winproc, '_target_grace', damaged)
    else:
        monkeypatch.setattr(winproc, '_target_grace', lambda entry: 2.0)
    monkeypatch.setattr(winproc, 'bounded_write', lambda *a, **k: winproc.IOResult('written'))
    monkeypatch.setattr(winproc, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(winproc, '_sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    target = _Target(clock, events, fault=error('observation unavailable') if fault == 'observation' else None)
    stopper = winproc.Stopper(target, stdin=stdin, reap_grace=1, report=report)
    if error is OSError:
        result = stopper.wait()
        assert f'{fault} unavailable' in result.detail
        # A process that cannot be observed is never certified gone.
        assert result.status == ('unresolved' if fault == 'observation' else 'terminated')
    else:
        with pytest.raises(KeyboardInterrupt, match=f'{fault} unavailable'):
            stopper.wait()
    # Seven seconds is the ordinary unkey allowance; a readable two-second
    # declaration keeps its own three.
    after = 3.0 if fault in ('report', 'observation') else 7.0
    terminated = [event for event in events if event[0] == 'terminate']
    assert len(terminated) == 1 and after <= terminated[0][2] - 100 < after + .1
    assert str(stopper.fault) == f'{fault} unavailable'


@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('site', ['backend wait', 'first observation', 'cleanup wait'])
def test_abandoned_down_gives_every_target_its_own_grace(monkeypatch, site, error):
    from concurrent.futures import Future
    from hfmodem.core import down
    clock, events = [100.0], []
    timer = SimpleNamespace(monotonic=lambda: clock[0])
    monkeypatch.setattr(down, 'time', timer)
    monkeypatch.setattr(winproc, 'time', timer)
    monkeypatch.setattr(winproc, '_sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    graces = {1: 2.0, 2: 45.0}
    monkeypatch.setattr(winproc, 'request_stop', lambda entry: graces[entry.pid])
    targets = [_Target(clock, events, pid) for pid in graces]
    if site == 'first observation':
        targets[0].fault = error('injected first observation failure')

    class Immediate:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, *args):
            future = Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(down, 'ThreadPoolExecutor', Immediate)

    class Backend:
        def issue(self):
            pass

        def inventory(self, deadline):
            return down.Inventory([target for target in targets if not target.gone])

        def stop(self, entry):
            return winproc.Stopper(entry, reap_grace=1)

        def wait(self, stoppers, timeout):
            if stoppers and site != 'first observation':
                if site == 'cleanup wait':
                    # The first target's own wait fails while the abandoned
                    # settle is finishing it.
                    targets[0].fault = error('injected cleanup wait failure')
                raise error(f'injected {site} failure')
            clock[0] += timeout

    # An ordinary observation failure leaves the first target unresolved, which
    # is this command's refusal; the other target is then left as found.
    refused = site == 'first observation' and error is OSError
    with pytest.raises(down.Refusal if refused else error, match='unresolved' if refused else f'injected {site} failure'):
        down.Flow(None, Backend()).settle()
    ended = {event[1]: event[2] - 100 for event in events}
    assert 3 <= ended[1] < 3.2, 'the first target left its own deadline'
    if refused:
        assert 2 not in ended
    else:
        assert 46 <= ended[2] < 46.2, 'another target\'s failure moved this deadline'
