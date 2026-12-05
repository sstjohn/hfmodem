# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stop/release orderings, interruption boundaries, and no-radio witnesses."""
from contextlib import contextmanager
import inspect
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from hfhost import supervisor as module
from hfhost._lifecycle_worker import worker as lifecycle_worker, Request
from hfhost.config import ModemConfig
from hfhost.supervisor import ModemProcess, SpawnError, Supervisor


@pytest.mark.parametrize('intent', ['stop', 'release'])
@pytest.mark.parametrize('entry,boundary',
    [(entry, boundary)
     for entry in ('start', 'operator', 'ensure_running', 'recycle')
     for boundary in ('admitted', 'retiring', 'retired', 'log_open', 'log_close', 'completed', 'finalizing')]
    + [(entry, boundary) for entry in ('stop', 'release')
       for boundary in ('admitted', 'retiring', 'retired', 'finalizing')]
    + [('health_running', boundary) for boundary in ('admitted', 'finalizing')])
@pytest.mark.parametrize('failure', [None, RuntimeError, KeyboardInterrupt])
def test_cancellation_at_every_transition_boundary(monkeypatch, intent, entry, boundary, failure):
    modem = ModemProcess('matrix', (sys.executable, '-c', 'pass'))
    children, budgets, errors, results = [], [], [], []
    def spawn(*args, ownership, **kwargs):
        child = SimpleNamespace(retired=False, live=True)
        child.proc = SimpleNamespace(pid=len(children) + 1, poll=lambda: None if child.live else 0)
        ownership.child = child
        children.append(child)
        return child
    def terminate(proc, grace):
        child = next(c for c in children if c.proc is proc)
        budgets.append(grace)
        child.live = False
        child.retired = True
    monkeypatch.setattr(module, 'spawn_child', spawn)
    monkeypatch.setattr(module, '_terminate', terminate)
    modem.start()
    if entry in ('start', 'operator', 'ensure_running'):
        children[0].live = False
    entered, resume = threading.Event(), threading.Event()
    paused = False
    def pause(where):
        nonlocal paused
        if where == boundary and not paused:
            paused = True
            entered.set()
            assert resume.wait(5)
            if failure:
                raise failure('transition boundary')
    transition, retire, start, finish = modem._transition, modem._retire_owned, modem._start_owned, modem._finish_transition
    @contextmanager
    def admission(**kwargs):
        with transition(**kwargs) as generation:
            if generation is not None:
                pause('admitted')
            yield generation
    def retirement(*args):
        pause('retiring')
        result = retire(*args)
        pause('retired')
        return result
    def open_log():
        pause('log_open')
        return SimpleNamespace(close=lambda: pause('log_close'))
    def starting(*args):
        result = start(*args)
        pause('completed')
        return result
    def finishing(*args):
        # A callback fault is raised inside the transition body; finalization
        # itself has no async interruption points on the lifecycle worker.
        try:
            pause('finalizing')
        finally:
            finish(*args)
    monkeypatch.setattr(modem, '_transition', admission)
    monkeypatch.setattr(modem, '_retire_owned', retirement)
    monkeypatch.setattr(modem, '_open_log', open_log)
    monkeypatch.setattr(modem, '_start_owned', starting)
    monkeypatch.setattr(modem, '_finish_transition', finishing)
    def work():
        try:
            results.append({'start': modem.start, 'operator': lambda: modem.start(operator=True),
                'ensure_running': modem.ensure_running, 'recycle': modem.kill_and_respawn,
                'stop': modem.stop, 'release': modem.release,
                'health_running': modem.ensure_running}[entry]())
        except BaseException as exc:
            errors.append(exc)
    # Ensure's exited-owner bookkeeping has a backoff; force this matrix to
    # reach its launch boundaries in the same transition.
    modem.backoff_initial_s = modem._backoff = 0
    worker = threading.Thread(target=work)
    worker.start()
    try:
        assert entered.wait(5)
        cancellation = lifecycle_worker.submit(getattr(modem, intent))
        assert not cancellation.done.is_set()
        assert modem._transition_owner is not None
        resume.set()
        worker.join(5)
        cancellation.result(5)
        assert not worker.is_alive()
        assert all(isinstance(exc, (SpawnError, RuntimeError, KeyboardInterrupt)) for exc in errors)
        assert failure is None or errors
        assert all(c.retired and not c.live for c in children)
        assert modem.pid is None and modem.state == 'stopped'
        assert modem._transition_owner is None
        assert all(grace == module._UNKEY_GRACE_S for grace in budgets)
        launched = (entry in ('start', 'operator', 'ensure_running', 'recycle')
                    and boundary in ('log_close', 'completed', 'finalizing'))
        assert len(children) == (2 if launched else 1)
        latched = intent == 'stop' or entry == 'stop'
        assert modem.start_blocked == latched
        if entry in ('ensure_running', 'health_running'):
            assert not any(results)
        if not latched:
            assert modem.ensure_running(), 'a later session must remain authorized'
        else:
            assert not modem.ensure_running()
    finally:
        resume.set()
        worker.join(5)
        modem.stop()


def _wait_boundaries():
    lines, first = inspect.getsourcelines(Request.result)
    return [first + i for i, line in enumerate(lines)
            if line.strip().startswith(('if not self.done.wait', 'if self.error', 'return self.value'))]


def interrupt_wait(monkeypatch, action, line):
    injected = False
    def trace(frame, event, arg):
        nonlocal injected
        if frame.f_code is Request.result.__code__ and event == 'line' and frame.f_lineno == line and not injected:
            injected = True
            raise KeyboardInterrupt('calling thread wait boundary')
        return trace
    try:
        sys.settrace(trace)
        with pytest.raises(KeyboardInterrupt):
            action()
    finally:
        sys.settrace(None)
    assert injected
    lifecycle_worker.call(lambda: None)  # FIFO completion barrier, never cancellation


@pytest.mark.parametrize('line', _wait_boundaries())
@pytest.mark.parametrize('pending_stop', [False, True])
def test_keyboard_interrupt_at_each_admission_boundary(monkeypatch, line, pending_stop):
    modem = ModemProcess('interrupt', (sys.executable, '-c', 'import time; time.sleep(60)'))
    terminate = module._terminate
    monkeypatch.setattr(module, '_terminate', lambda proc, grace: terminate(proc, .02))
    try:
        interrupt_wait(monkeypatch, modem.start, line)
        assert modem.alive and modem._transition_owner is None
        child = modem._launch_ownership.child
        if pending_stop:
            interrupt_wait(monkeypatch, modem.stop, line)
        else:
            modem.stop()
        assert child.retired and child.proc.poll() is not None and modem.pid is None
    finally:
        modem.stop(term_timeout_s=.02)


@pytest.mark.parametrize('intent', ['stop', 'release'])
@pytest.mark.parametrize('failure', [None, RuntimeError, KeyboardInterrupt])
def test_post_publication_cancellation_retires_real_child(tmp_path, monkeypatch, intent, failure):
    ready, stopped, cleanup = (tmp_path / name for name in ('ready', 'intent', 'cleaned'))
    src = ("import pathlib,time\n"
           f"pathlib.Path({str(ready)!r}).touch()\n"
           f"while not pathlib.Path({str(stopped)!r}).exists(): time.sleep(.01)\n"
           f"time.sleep(.15)\npathlib.Path({str(cleanup)!r}).touch()\n")
    def request_stop(proc):
        stopped.touch()
        return True
    modem = ModemProcess('witness', (sys.executable, '-c', src), request_stop=request_stop)
    entered, resume = threading.Event(), threading.Event()
    errors, children = [], []
    log = open(tmp_path / 'log', 'wb')
    class Log:
        def fileno(self):
            return log.fileno()
        def close(self):
            log.close()
            entered.set()
            assert resume.wait(10)
            if failure:
                raise failure('post-publication cleanup')
    monkeypatch.setattr(modem, '_open_log', Log)
    spawn = module.spawn_child
    def tracked(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(module, 'spawn_child', tracked)
    def start():
        try:
            modem.start()
        except BaseException as exc:
            errors.append(exc)
    worker = threading.Thread(target=start)
    worker.start()
    try:
        assert entered.wait(10)
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert time.monotonic() < deadline
            time.sleep(.01)
        cancellation = lifecycle_worker.submit(getattr(modem, intent))
        resume.set()
        worker.join(10)
        cancellation.result(10)
        assert not worker.is_alive()
        assert bool(errors) == bool(failure)
        assert cleanup.exists(), 'cooperative cleanup was skipped'
        assert children[0].retired and children[0].proc.poll() is not None
        assert children[0].result.cooperative and not children[0].result.forced
        assert modem.pid is None and modem.state == 'stopped'
    finally:
        resume.set()
        worker.join(10)
        log.close()
        modem.stop(term_timeout_s=.2)
        for child in children:
            child.stop(.2, 5)


@pytest.mark.parametrize('intent', ['stop_all', 'release'])
@pytest.mark.parametrize('boundary', ['before_admission', 'retiring', 'published', 'completed'])
def test_last_holder_cancels_recycle_in_every_order(tmp_path, monkeypatch, intent, boundary):
    argv = (sys.executable, '-c', 'import time; time.sleep(60)')
    modem = ModemConfig(name='m', cmd_port=1, data_port=2, spawn=argv)
    config = SimpleNamespace(modem=lambda name: modem, spawn_groups=(), modems=(modem,))
    sup = Supervisor(config, str(tmp_path))
    monkeypatch.setattr(module, 'probe', lambda *args: False)
    terminate = module._terminate
    monkeypatch.setattr(module, '_terminate', lambda proc, grace: terminate(proc, .02))
    proc = sup.acquire('m')
    # Non-last release is not a cancellation.
    sup.acquire('m')
    sup.release('m')
    assert proc.alive
    children, errors = [proc._launch_ownership.child], []
    entered, resume = threading.Event(), threading.Event()
    retire, retire_owned, start_owned = proc._retire, proc._retire_owned, proc._start_owned
    paused = False
    def pause(where):
        nonlocal paused
        if where == boundary and not paused:
            paused = True
            entered.set()
            assert resume.wait(10)
    def retirement(*args, **kwargs):
        if kwargs.get('restart'):
            pause('before_admission')
        lifecycle_worker.checkpoint()
        result = retire(*args, **kwargs)
        if kwargs.get('restart'):
            pause('completed')
        return result
    def owned(*args):
        pause('retiring')
        return retire_owned(*args)
    def starting(*args):
        result = start_owned(*args)
        children.append(proc._launch_ownership.child)
        pause('published')
        return result
    monkeypatch.setattr(proc, '_retire', retirement)
    monkeypatch.setattr(proc, '_retire_owned', owned)
    monkeypatch.setattr(proc, '_start_owned', starting)
    def recycle():
        try:
            proc.kill_and_respawn(grace=.02)
        except BaseException as exc:
            errors.append(exc)
    worker = threading.Thread(target=recycle, name='recycle')
    worker.start()
    try:
        assert entered.wait(10)
        cancellation = (lifecycle_worker.submit(sup.stop_all) if intent == 'stop_all'
                        else lifecycle_worker.submit(sup.release, 'm'))
        resume.set()
        worker.join(10)
        cancellation.result(10)
        assert not worker.is_alive() and not errors
        assert all(c.retired and c.proc.poll() is not None for c in children)
        assert proc.pid is None and proc.state == 'stopped'
        assert not sup._holders.get('modem:m')
        assert len(children) == (2 if boundary in ('published', 'completed') else 1)
        if intent == 'release':
            assert sup.acquire('m') is proc and proc.alive
            sup.release('m')
        else:
            assert not sup.ensure('m')
    finally:
        resume.set()
        worker.join(10)
        sup.stop_all()
        for child in children:
            child.stop(.02, 5)


@pytest.mark.parametrize('intent', ['stop', 'release'])
def test_cancelled_transition_retains_failed_cleanup_until_retry(monkeypatch, intent):
    modem = ModemProcess('unresolved-cancel', (sys.executable, '-c', 'pass'))
    live, fail = True, True
    owner = SimpleNamespace(pid=123, poll=lambda: None if live else 0)
    modem._proc, modem._owner_generation = owner, 0
    def terminate(proc, grace):
        nonlocal live
        if fail:
            raise RuntimeError('cleanup unresolved')
        live = False
    monkeypatch.setattr(module, '_terminate', terminate)
    with pytest.raises(RuntimeError, match='unresolved'):
        def transition():
            with modem._transition():
                getattr(modem, intent)()
        lifecycle_worker.call(transition)
    assert live and modem._proc is owner and modem.state == 'unresolved'
    assert modem._transition_owner is None
    assert not modem.ensure_running()
    fail = False
    getattr(modem, intent)()
    assert not live and modem.pid is None
    assert modem.start_blocked == (intent == 'stop')


@pytest.mark.parametrize('intent', ['stop', 'release'])
def test_interrupt_immediately_after_lock_entry_honors_pending_intent(monkeypatch, intent):
    # Admission now lives on the worker; interrupt the caller after queue entry.
    modem = ModemProcess('lock-entry', (sys.executable, '-c', 'import time; time.sleep(60)'))
    modem.start()
    child = modem._launch_ownership.child
    try:
        interrupt_wait(monkeypatch, lambda: getattr(modem, intent)(term_timeout_s=.02), _wait_boundaries()[0])
        assert modem._transition_owner is None
        assert child.retired and child.proc.poll() is not None
        assert modem.pid is None and modem.start_blocked == (intent == 'stop')
    finally:
        modem.stop(term_timeout_s=.02)


@pytest.mark.parametrize('intent', ['stop', 'release'])
@pytest.mark.parametrize('failure', [None, RuntimeError, KeyboardInterrupt])
def test_request_waiting_for_spawn_publication_is_honored(tmp_path, monkeypatch, intent, failure):
    modem = ModemProcess('spawn-race', (sys.executable, '-c', 'import time; time.sleep(60)'))
    spawned, resume_spawn, requesting, requested = (threading.Event() for _ in range(4))
    children, errors = [], []
    spawn, terminate = module.spawn_child, module._terminate
    monkeypatch.setattr(module, '_terminate', lambda proc, grace: terminate(proc, .02))
    log = open(tmp_path / 'log', 'wb')
    class Log:
        def fileno(self):
            return log.fileno()
        def close(self):
            log.close()
            assert requesting.is_set()
    monkeypatch.setattr(modem, '_open_log', Log)
    def spawning(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        spawned.set()
        assert resume_spawn.wait(10)
        if failure:
            raise failure('spawn return')
        return child
    monkeypatch.setattr(module, 'spawn_child', spawning)
    def starting():
        try:
            modem.start()
        except BaseException as exc:
            errors.append(exc)
    def cancelling():
        requesting.set()
        try:
            getattr(modem, intent)()
        except BaseException as exc:
            errors.append(exc)
        finally:
            requested.set()
    worker, canceller = threading.Thread(target=starting), threading.Thread(target=cancelling)
    worker.start()
    try:
        assert spawned.wait(10)
        canceller.start()
        assert requesting.wait(10)
        assert not requested.is_set(), 'publication must remain atomic with admission'
        resume_spawn.set()
        worker.join(10)
        canceller.join(10)
        assert not worker.is_alive() and not canceller.is_alive()
        assert len(errors) == bool(failure)
        assert len(children) == 1 and children[0].retired
        assert children[0].proc.poll() is not None and modem.pid is None
        assert modem.state == 'stopped' and modem.start_blocked == (intent == 'stop')
        assert modem._transition_owner is None
    finally:
        resume_spawn.set()
        requested.set()
        worker.join(10)
        if canceller.ident:
            canceller.join(10)
        log.close()
        modem.stop(term_timeout_s=.02)
        for child in children:
            child.stop(.02, 5)


@pytest.mark.parametrize('intent', ['stop', 'release'])
@pytest.mark.parametrize('boundary', ['before_native', 'after_native'])
def test_interrupted_acquire_return_cannot_strand_lock_or_child(monkeypatch, intent, boundary):
    modem = ModemProcess('acquire-return', (sys.executable, '-c', 'import time; time.sleep(60)'))
    modem.start()
    child = modem._launch_ownership.child
    line = _wait_boundaries()[0 if boundary == 'before_native' else -1]
    try:
        interrupt_wait(monkeypatch, lambda: getattr(modem, intent)(term_timeout_s=.02), line)
        assert modem._transition_owner is None
        assert child.retired and child.proc.poll() is not None
        assert modem.pid is None and modem.start_blocked == (intent == 'stop')
    finally:
        modem.stop(term_timeout_s=.02)


@pytest.mark.parametrize('intent', ['stop', 'release'])
@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt])
def test_new_intent_during_failed_retirement_gets_its_own_attempt(monkeypatch, intent, failure):
    modem = ModemProcess('retire-fault', (sys.executable, '-c', 'import time; time.sleep(60)'))
    modem.start()
    child = modem._launch_ownership.child
    entered, resume = threading.Event(), threading.Event()
    terminate = module._terminate
    calls, errors = [], []
    def retirement(proc, grace):
        calls.append(grace)
        if len(calls) == 1:
            entered.set()
            assert resume.wait(10)
            raise failure('in-flight retirement failed')
        return terminate(proc, .02)
    monkeypatch.setattr(module, '_terminate', retirement)
    def recycle():
        try:
            modem.kill_and_respawn()
        except BaseException as exc:
            errors.append(exc)
    worker = threading.Thread(target=recycle)
    worker.start()
    try:
        assert entered.wait(10)
        cancellation = lifecycle_worker.submit(getattr(modem, intent))
        resume.set()
        worker.join(10)
        cancellation.result(10)
        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], failure)
        assert calls == [module._UNKEY_GRACE_S, module._UNKEY_GRACE_S]
        assert child.retired and child.proc.poll() is not None
        assert modem.pid is None and modem.state == 'stopped'
        assert modem.start_blocked == (intent == 'stop')
        assert modem._transition_owner is None
    finally:
        resume.set()
        worker.join(10)
        monkeypatch.setattr(module, '_terminate', terminate)
        modem.stop(term_timeout_s=.02)
        child.stop(.02, 5)
