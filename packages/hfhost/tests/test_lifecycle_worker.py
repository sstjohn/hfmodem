# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Caller interruptions cannot enter lifecycle code; all witnesses are device-free."""
import inspect
import os
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from hfhost import lifecycle, supervisor as module
from hfhost._lifecycle_worker import Request, worker
from hfhost.config import ModemConfig, SpawnGroupConfig
from hfhost.supervisor import ModemProcess, SpawnError, Supervisor

SLEEPER = (sys.executable, '-c', 'import time; time.sleep(60)')


def test_worker_shutdown_attempts_every_owned_child_after_failures(monkeypatch):
    import queue
    from hfhost import _lifecycle_worker
    from hfhost._lifecycle_worker import LifecycleWorker
    isolated = LifecycleWorker.__new__(LifecycleWorker)
    isolated.thread = threading.current_thread()
    isolated.requests = queue.SimpleQueue()
    from collections import deque
    isolated.pending = deque([None])
    attempts, logged = [], []
    monkeypatch.setattr(_lifecycle_worker._LOG, 'exception', logged.append)
    def stop(name, failure=None):
        def call(grace, reap_timeout):
            attempts.append((name, grace, reap_timeout))
            if failure:
                raise failure(name)
        return call
    # A stable sequence makes the healthy child last, after both failure types.
    isolated.children = [SimpleNamespace(stop=stop('first', RuntimeError)),
                         SimpleNamespace(stop=stop('second', KeyboardInterrupt)),
                         SimpleNamespace(stop=stop('last'))]
    isolated._run()
    assert attempts == [(name, 7.0, 5.0) for name in ('first', 'second', 'last')]
    assert logged == ['lifecycle shutdown could not prove retirement'] * 2


@pytest.mark.parametrize('failure', [None, ValueError, KeyboardInterrupt])
def test_checkpoints_never_execute_queued_requests(failure):
    entered, resume = threading.Event(), threading.Event()
    events = []

    def first():
        events.append('first entered')
        entered.set()
        assert resume.wait(10)
        worker.checkpoint()
        events.append('first completed')
        if failure:
            raise failure('first request failed')

    def following(name):
        assert first_request.done.is_set()
        if name == 'third':
            assert second.done.is_set()
        events.append(name + ' entered')
        worker.checkpoint()
        events.append(name + ' completed')

    first_request = worker.submit(first)
    try:
        assert entered.wait(5)
        second = worker.submit(following, 'second')
        third = worker.submit(following, 'third')
        resume.set()
        if failure:
            with pytest.raises(failure, match='first request failed'):
                first_request.result(10)
        else:
            first_request.result(10)
        for request in (second, third):
            request.result(10)
        assert events == ['first entered', 'first completed', 'second entered',
                          'second completed', 'third entered', 'third completed']
    finally:
        resume.set()
        worker.call(lambda: None)


@pytest.mark.parametrize('operation', ['start', 'operator', 'ensure', 'recycle'])
@pytest.mark.parametrize('later_start', [False, True])
def test_another_modems_checkpoint_cannot_bypass_queued_stop(monkeypatch, operation, later_start):
    a, b = (ModemProcess(name, SLEEPER) for name in ('a', 'b'))
    if operation == 'recycle':
        b.start()
    old_child = b._launch_ownership.child
    entered, resume = threading.Event(), threading.Event()
    events, launches = [], []
    terminate = module._terminate
    monkeypatch.setattr(module, '_terminate', lambda p, grace: terminate(p, .02))

    def pause_a():
        entered.set()
        assert resume.wait(10)

    def launch_b():
        launches.append('b')
        assert a._transition_owner is None, 'B ran inside A checkpoint'

    monkeypatch.setattr(a, '_open_log', pause_a)
    monkeypatch.setattr(b, '_open_log', launch_b)
    first = worker.submit(a.start)
    try:
        assert entered.wait(5)
        action = {'start': b.start, 'operator': b.start,
                  'ensure': b.ensure_running, 'recycle': b.kill_and_respawn}[operation]
        pending = worker.submit(action, **({'operator': True} if operation == 'operator' else {}))
        stopping = worker.submit(b.stop, term_timeout_s=.02)
        barrier = worker.submit(lambda: events.append((list(launches), b.start_blocked, b.pid)))
        starting = worker.submit(b.start, operator=True) if later_start else None
        resume.set()
        first.result(10)
        try:
            pending.result(10)
        except SpawnError:
            pass
        stopping.result(10)
        barrier.result(10)
        if starting:
            starting.result(10)
        assert events == [([], True, None)], 'stop must supersede earlier queued launches'
        assert launches == (['b'] if later_start else [])
        assert b.alive == later_start
        if old_child:
            assert old_child.retired and old_child.proc.poll() is not None
    finally:
        resume.set()
        a.stop(term_timeout_s=.02)
        b.stop(term_timeout_s=.02)


@pytest.mark.parametrize('releases', [('b',), ('b', 'b'), ('b', 'c')])
@pytest.mark.parametrize('queued_acquire', [False, True])
def test_queued_shared_session_releases_cancel_only_the_last_holder(tmp_path, monkeypatch,
                                                                  releases, queued_acquire):
    configs = tuple(ModemConfig(name=name, cmd_port=i + 1, data_port=0, spawn_group='pair')
                    for i, name in enumerate(('b', 'c')))
    config = SimpleNamespace(modems=configs, modem=lambda name: next(m for m in configs if m.name == name),
                             spawn_groups=(SpawnGroupConfig('pair', SLEEPER),))
    sup = Supervisor(config, str(tmp_path))
    monkeypatch.setattr(module, 'probe', lambda *a: False)
    terminate = module._terminate
    monkeypatch.setattr(module, '_terminate', lambda p, grace: terminate(p, .02))
    b = sup.acquire('b')
    assert sup.acquire('c') is b
    old_child = b._launch_ownership.child
    entered, resume = threading.Event(), threading.Event()
    launches = []

    def pause():
        entered.set()
        assert resume.wait(10)
        worker.checkpoint()

    monkeypatch.setattr(b, '_open_log', lambda: launches.append('launch'))
    first = worker.submit(pause)
    try:
        assert entered.wait(5)
        recycle = worker.submit(sup.kill_and_respawn, 'b')
        acquire = worker.submit(sup.acquire, 'b') if queued_acquire else None
        cancellations = [worker.submit(sup.release, name) for name in releases]
        resume.set()
        first.result(10)
        try:
            recycle.result(10)
        except SpawnError:
            assert not queued_acquire and releases == ('b', 'c')
        if acquire:
            assert acquire.result(10) is b
        for request in cancellations:
            request.result(10)
        cancelled = not queued_acquire and releases == ('b', 'c')
        assert launches == ([] if cancelled else ['launch'])
        assert b.alive != cancelled and not b.start_blocked
        assert old_child.retired and old_child.proc.poll() is not None
    finally:
        resume.set()
        sup.stop_all()


@pytest.mark.parametrize('arguments,error', [(('unknown',), KeyError), ((), TypeError)])
def test_invalid_queued_release_cannot_fail_an_active_start(tmp_path, monkeypatch, arguments, error):
    config = ModemConfig(name='m', cmd_port=1, data_port=0, spawn=SLEEPER)
    sup = Supervisor(SimpleNamespace(modems=(config,), modem={'m': config}.__getitem__,
                                     spawn_groups=()), str(tmp_path))
    modem = sup.process_for('m')
    entered, resume = threading.Event(), threading.Event()

    def pause():
        entered.set()
        assert resume.wait(10)

    monkeypatch.setattr(modem, '_open_log', pause)
    first = worker.submit(modem.start)
    try:
        assert entered.wait(5)
        invalid = worker.submit(sup.release, *arguments)
        resume.set()
        first.result(10)
        with pytest.raises(error):
            invalid.result(10)
        assert modem.alive and modem._transition_owner is None
    finally:
        resume.set()
        modem.stop(term_timeout_s=.02)


def wait_lines():
    lines, first = inspect.getsourcelines(Request.result)
    return [first + i for i, line in enumerate(lines)
            if line.strip().startswith(('if not self.done.wait', 'if self.error', 'return self.value'))]


@pytest.mark.parametrize('line', wait_lines())
@pytest.mark.parametrize('background', [False, True])
@pytest.mark.parametrize('operation', ['spawn', 'start', 'operator', 'ensure', 'stop', 'release',
                                      'recycle', 'child_stop', 'acquire', 'last_release', 'stop_all'])
def test_interrupt_at_every_callers_wait_keeps_worker_ownership(tmp_path, monkeypatch, line, background, operation):
    config = ModemConfig(name='m', cmd_port=1, data_port=0, spawn=SLEEPER)
    sup = Supervisor(SimpleNamespace(modem=lambda name: config, modems=(config,), spawn_groups=()), str(tmp_path))
    modem = sup.process_for('m')
    monkeypatch.setattr(module, 'probe', lambda *a: False)
    terminate = module._terminate
    monkeypatch.setattr(module, '_terminate', lambda p, grace: terminate(p, .02))
    ownership = lifecycle.LaunchOwnership()
    if operation not in ('spawn', 'start', 'ensure', 'acquire'):
        sup.acquire('m')
    previous = modem._launch_ownership.child
    if operation == 'operator':
        modem.stop(term_timeout_s=.02)
    actions = {'spawn': lambda: lifecycle.spawn_child(SLEEPER, ownership=ownership, stdout=subprocess.DEVNULL),
               'start': modem.start, 'operator': lambda: modem.start(operator=True),
               'ensure': modem.ensure_running, 'stop': modem.stop, 'release': modem.release,
               'recycle': lambda: modem.kill_and_respawn(grace=.02),
               'child_stop': lambda: previous.stop(.02, 5), 'acquire': lambda: sup.acquire('m'),
               'last_release': lambda: sup.release('m'), 'stop_all': sup.stop_all}
    injected, errors = [], []
    def call():
        def trace(frame, event, arg):
            if frame.f_code is Request.result.__code__ and event == 'line' and frame.f_lineno == line:
                injected.append(threading.get_ident())
                raise KeyboardInterrupt('caller only')
            return trace
        try:
            sys.settrace(trace)
            actions[operation]()
        except KeyboardInterrupt:
            pass
        except BaseException as exc:
            errors.append(exc)
        finally:
            sys.settrace(None)
    try:
        if background:
            caller = threading.Thread(target=call)
            caller.start()
            caller.join(10)
            assert not caller.is_alive()
        else:
            call()
        worker.call(lambda: None)
        assert len(injected) == 1 and injected[0] != worker.thread.ident and not errors
        assert modem._transition_owner is None
        if operation == 'spawn':
            assert ownership.child in worker.children and ownership.child.proc.poll() is None
        elif operation in ('stop', 'release', 'last_release', 'stop_all'):
            assert previous.retired and modem.pid is None
        elif operation == 'child_stop':
            assert previous.retired and previous.proc.poll() is not None
        else:
            assert modem.alive and modem._launch_ownership.child in worker.children
            if operation == 'recycle':
                assert previous.retired and previous is not modem._launch_ownership.child
        if operation in ('acquire', 'last_release', 'stop_all'):
            assert bool(sup._holders.get('modem:m')) == (operation == 'acquire')
    finally:
        sup.stop_all()
        if ownership.child:
            ownership.child.stop(.02, 5)


def test_bounded_wait_does_not_cancel_pending_stop(monkeypatch):
    modem = ModemProcess('timeout', SLEEPER)
    modem.start()
    child = modem._launch_ownership.child
    entered, resume = threading.Event(), threading.Event()
    terminate = module._terminate
    def retirement(proc, grace):
        assert threading.current_thread() is worker.thread
        entered.set()
        assert resume.wait(10)
        return terminate(proc, .02)
    monkeypatch.setattr(module, '_terminate', retirement)
    request = worker.submit(modem.stop)
    try:
        assert entered.wait(5)
        with pytest.raises(TimeoutError, match='ownership retained'):
            request.result(.01)
        assert modem._proc is child.proc and not request.done.is_set()
        resume.set()
        request.result(10)
        assert child.retired and modem.pid is None and modem.start_blocked
    finally:
        resume.set()
        modem.stop(term_timeout_s=.02)


def test_signal_inside_popen_initializer_cannot_interrupt_worker(tmp_path, monkeypatch):
    """Windows pauses immediately after CreateProcess, before Popen stores hp.

    On POSIX use the initializer return. The Windows witness remains suspended
    throughout the interruption, then is assigned before its first instruction.
    """
    marker = tmp_path / 'executed'
    modem = ModemProcess('creation-gap', (sys.executable, '-c',
        f'import pathlib,time; pathlib.Path({str(marker)!r}).touch(); time.sleep(60)'))
    created, resume = threading.Event(), threading.Event()
    observed = []
    if os.name == 'nt':
        import _winapi
        from hfhost import _winlifecycle as win
        create = _winapi.CreateProcess
        assign = win.api().AssignProcessToJobObject
        resuming = win.resume
        def creation(*args, **kwargs):
            result = create(*args, **kwargs)
            assert threading.current_thread() is worker.thread
            observed.append(('created', result[2]))
            # This is the reviewers' exact gap: native creation has succeeded,
            # but CPython has not retained hp or set _child_created yet.
            assert not modem._launch_ownership.child.proc._child_created
            assert not hasattr(modem._launch_ownership.child.proc, '_handle')
            assert args[5] & 4, 'creation must be suspended'
            created.set()
            assert resume.wait(60)
            assert not marker.exists(), 'child executed before Job assignment'
            return result
        def assignment(job, handle):
            assert not marker.exists()
            result = assign(job, handle)
            observed.append(('assigned', result))
            return result
        def contained_resume(proc):
            owned = win.W.BOOL()
            assert win.api().IsProcessInJob(int(proc._handle), proc._hfhost_child.job, win.C.byref(owned))
            assert owned.value and not marker.exists()
            observed.append(('contained_before_resume', True))
            return resuming(proc)
        monkeypatch.setattr(win, 'resume', contained_resume)
        monkeypatch.setattr(_winapi, 'CreateProcess', creation)
        monkeypatch.setattr(win.api(), 'AssignProcessToJobObject', assignment)
    else:
        initialize = subprocess.Popen.__init__
        def creation(proc, *args, **kwargs):
            initialize(proc, *args, **kwargs)
            assert threading.current_thread() is worker.thread
            observed.append(('created', proc.pid))
            created.set()
            assert resume.wait(60)
        monkeypatch.setattr(subprocess.Popen, '__init__', creation)
    original_result = Request.result
    def interrupted_result(request, timeout=30):
        assert created.wait(60)
        # A real Python signal is dispatched on this main thread while the
        # lifecycle worker is between native creation and handle publication.
        signal.raise_signal(signal.SIGINT)
        return original_result(request, timeout)
    try:
        with monkeypatch.context() as scope:
            scope.setattr(Request, 'result', interrupted_result)
            with pytest.raises(KeyboardInterrupt):
                modem.start()
        assert observed[0][0] == 'created' and not resume.is_set()
        resume.set()
        worker.call(lambda: None)
        assert modem.alive and modem._transition_owner is None
        if os.name == 'nt':
            assert observed[1:] == [('assigned', 1), ('contained_before_resume', True)]
            assert modem._launch_ownership.child.assigned
        child = modem._launch_ownership.child
        modem.stop(term_timeout_s=.02)
        assert child.retired and child.proc.poll() is not None
    finally:
        resume.set()
        modem.stop(term_timeout_s=.02)


def test_failed_request_result_interrupt_does_not_kill_worker(monkeypatch):
    request = worker.submit(lambda: (_ for _ in ()).throw(ValueError('callback failed')))
    assert request.done.wait(5)
    lines, first = inspect.getsourcelines(Request.result)
    target = first + next(i for i, line in enumerate(lines) if 'raise self.error' in line)
    def trace(frame, event, arg):
        if frame.f_code is Request.result.__code__ and event == 'line' and frame.f_lineno == target:
            raise KeyboardInterrupt('error delivery')
        return trace
    try:
        sys.settrace(trace)
        with pytest.raises(KeyboardInterrupt):
            request.result()
    finally:
        sys.settrace(None)
    with pytest.raises(ValueError, match='callback failed'):
        request.result()
    assert worker.call(threading.get_ident) == worker.thread.ident


def test_unhandled_caller_interrupt_drains_worker_before_parent_exit(tmp_path):
    """An abandoned spawn still gets cooperative retirement at interpreter exit."""
    ready, stop, cleaned = (tmp_path / name for name in ('ready', 'stop', 'cleaned'))
    code = ("import pathlib,time\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            f"while not pathlib.Path({str(stop)!r}).exists(): time.sleep(.01)\n"
            f"pathlib.Path({str(cleaned)!r}).touch()\n")
    parent = ("import pathlib,sys,time\n"
              "from hfhost.lifecycle import spawn_child\n"
              "from hfhost._lifecycle_worker import Request\n"
              "def interrupted(self, timeout=30):\n"
              "    raise KeyboardInterrupt('abandoned result')\n"
              "Request.result = interrupted\n"
              f"spawn_child([sys.executable, '-c', {code!r}], "
              f"request_stop=lambda p: pathlib.Path({str(stop)!r}).touch())\n")
    result = subprocess.run([sys.executable, '-c', parent], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=15)
    assert result.returncode != 0 and b'KeyboardInterrupt' in result.stderr
    assert ready.exists() and cleaned.exists(), result.stderr.decode(errors='replace')


def test_launch_admission_ignores_a_replaced_subprocess_popen(monkeypatch):
    from hfhost.lifecycle import spawn_child

    class Owned(subprocess.Popen):
        pass

    class Replacement(subprocess.Popen):
        pass

    monkeypatch.setattr(subprocess, 'Popen', Replacement)
    child = spawn_child([sys.executable, '-c', 'pass'], process_type=Owned,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
    try:
        assert type(child.proc) is Owned
    finally:
        child.stop(5, 5)
    assert child.retired


def test_a_substituted_launch_function_fails_with_its_own_error(monkeypatch):
    from hfhost.lifecycle import LaunchOwnership, spawn_child

    def refused(*args, **kwargs):
        raise OSError('substitute refused')

    monkeypatch.setattr(subprocess, 'Popen', refused)
    ownership = LaunchOwnership()
    with pytest.raises(OSError, match='substitute refused'):
        spawn_child([sys.executable, '-c', 'pass'], ownership=ownership)
    assert ownership.child.retired
