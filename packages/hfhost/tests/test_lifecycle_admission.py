# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Barriers for every automatic launch entry; no device or audio access."""
import ast
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from hfhost import supervisor as module
from hfhost._lifecycle_worker import worker as lifecycle_worker
from hfhost.config import ModemConfig
from hfhost.supervisor import ModemProcess, SpawnError, Supervisor

SLEEPER = (sys.executable, '-c', 'import time; time.sleep(60)')


def supervisor(tmp_path):
    modem = ModemConfig(name='m', cmd_port=1, data_port=2, spawn=SLEEPER)
    config = SimpleNamespace(modem=lambda name: modem, spawn_groups=(), modems=(modem,))
    sup = Supervisor(config, str(tmp_path))
    return sup, sup.process_for('m')


@pytest.mark.parametrize('entry', ['start', 'ensure_running', 'recycle', 'ensure', 'acquire'])
@pytest.mark.parametrize('had_owner', [False, True])
def test_deliberate_stop_blocks_every_launch_entry(tmp_path, monkeypatch, entry, had_owner):
    sup, proc = supervisor(tmp_path)
    monkeypatch.setattr(module, 'probe', lambda *args: False)
    if had_owner:
        proc.start()
    proc.stop(term_timeout_s=.1)
    calls = []
    def forbidden_spawn(*args, **kwargs):
        calls.append(args)
        raise SpawnError('unexpected launch')
    monkeypatch.setattr(module, 'spawn_child', forbidden_spawn)
    action = {'start': proc.start, 'ensure_running': proc.ensure_running,
              'recycle': proc.kill_and_respawn, 'ensure': lambda: sup.ensure('m'),
              'acquire': lambda: sup.acquire('m')}[entry]
    try:
        result = action()
    except SpawnError:
        result = False
    assert not calls, f'{entry} admitted a launch after deliberate stop'
    assert not result and proc.pid is None and proc.state == 'stopped'


@pytest.mark.parametrize('boundary', ['exited_ensure', 'empty_ensure', 'probe', 'start_lock', 'ensure_lock', 'recycle_lock', 'acquire'])
def test_pending_health_or_start_observes_completed_stop(tmp_path, monkeypatch, boundary):
    sup, proc = supervisor(tmp_path)
    entered, release = threading.Event(), threading.Event()
    errors, results = [], []
    if boundary == 'exited_ensure':
        proc.argv = [sys.executable, '-c', 'pass']
        proc.start()
        proc._proc.wait(5)
    original = sup.ensure if boundary == 'acquire' else proc.ensure_running
    def delayed(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)
    def probe(*args):
        if boundary == 'probe':
            entered.set()
            assert release.wait(5)
            return True
        return False
    monkeypatch.setattr(module, 'probe', probe)
    if boundary in {'exited_ensure', 'empty_ensure'}:
        monkeypatch.setattr(proc, 'ensure_running', delayed)
    if boundary == 'acquire':
        monkeypatch.setattr(sup, 'ensure', delayed)
    def work():
        try:
            if boundary.endswith('_lock'):
                entered.set()
                action = {'start_lock': proc.start, 'ensure_lock': proc.ensure_running,
                          'recycle_lock': proc.kill_and_respawn}[boundary]
                results.append(action())
            elif boundary == 'acquire':
                results.append(sup.acquire('m'))
            else:
                results.append(sup.ensure('m'))
        except BaseException as exc:
            errors.append(exc)
    if boundary.endswith('_lock'):
        proc._lock.acquire()
    worker = threading.Thread(target=work)
    worker.start()
    try:
        assert entered.wait(5)
        cancellation = lifecycle_worker.submit(proc.stop, term_timeout_s=.1)
        if boundary.endswith('_lock'):
            proc._lock.release()
        release.set()
        worker.join(5)
        cancellation.result(5)
        assert not worker.is_alive()
        assert all(isinstance(exc, SpawnError) for exc in errors)
        assert not any(results)
        assert proc.state == 'stopped' and proc.pid is None
    finally:
        release.set()
        worker.join(5)
        proc.stop(term_timeout_s=.1)


def test_only_explicit_operator_start_clears_stop(tmp_path, monkeypatch):
    sup, proc = supervisor(tmp_path)
    monkeypatch.setattr(module, 'probe', lambda *args: False)
    proc.stop()
    assert not proc.ensure_running()
    try:
        sup.start('m')
        assert proc.alive and sup.ensure('m')
        proc.stop(term_timeout_s=.1)
        assert not proc.ensure_running()
        proc.start(operator=True)
        assert proc.alive
    finally:
        proc.stop(term_timeout_s=.1)


def test_all_supervisor_start_callers_are_enumerated():
    # Changes to this inventory require a barrier test and an admission review.
    tree = ast.parse(Path(module.__file__).read_text())
    callers = {}
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute) and n.func.attr == 'start']
            if calls:
                callers[f'{cls.name}.{fn.name}'] = len(calls)
                for call in calls:
                    operator = [k.value for k in call.keywords if k.arg == 'operator']
                    assert bool(operator) == (cls.name == 'Supervisor' and fn.name == 'start')
                    if operator:
                        assert isinstance(operator[0], ast.Constant) and operator[0].value is True
    assert callers == {'Supervisor.start': 1}
    # Internal launch is legal only inside the owning lifecycle transition.
    owned_callers = {f'{cls.name}.{fn.name}': sum(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == '_start_owned' for n in ast.walk(fn))
        for cls in tree.body if isinstance(cls, ast.ClassDef)
        for fn in cls.body if isinstance(fn, ast.FunctionDef)}
    assert {fn: count for fn, count in owned_callers.items() if count} == {
        'ModemProcess.start': 1, 'ModemProcess.ensure_running': 1, 'ModemProcess._retire': 1}
    # No second spawn primitive may bypass the guarded entry.
    spawning = [fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
                and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                        and n.func.id == 'spawn_child' for n in ast.walk(fn))]
    assert spawning == ['_start_owned']


@pytest.mark.parametrize('failure', ['log_close', 'interrupt'])
def test_supervisor_failure_after_spawn_uses_retained_retirement(monkeypatch, failure):
    state = {'alive': True, 'allow_retirement': False}
    proc = SimpleNamespace(pid=123, poll=lambda: None if state['alive'] else 0)
    def retire(grace, timeout):
        if not state['allow_retirement']:
            raise RuntimeError('descendant not signalled')
        state['alive'] = False
        return module.child_for(proc).result
    child = SimpleNamespace(proc=proc, stop=retire, result=None)
    proc._hfhost_child = child
    modem = ModemProcess('log', SLEEPER)
    def close():
        raise OSError('log close failed')
    monkeypatch.setattr(modem, '_open_log', lambda: SimpleNamespace(close=close))
    monkeypatch.setattr(module, 'spawn_child', lambda *a, **kw: child)
    if failure == 'interrupt':
        def close():
            raise KeyboardInterrupt('post-spawn interruption')
        monkeypatch.setattr(modem, '_open_log', lambda: SimpleNamespace(close=close))
    with pytest.raises((SpawnError, KeyboardInterrupt)):
        modem.start()
    assert modem._proc is proc and modem.state == 'unresolved'
    assert not modem.ensure_running()
    state['allow_retirement'] = True
    modem.stop()
    assert modem.pid is None and modem.state == 'stopped'


def test_stop_all_cancels_health_before_lazy_process_lookup(tmp_path, monkeypatch):
    modem = ModemConfig(name='m', cmd_port=1, data_port=2, spawn=SLEEPER)
    config = SimpleNamespace(modem=lambda name: modem, spawn_groups=(), modems=(modem,))
    sup = Supervisor(config, str(tmp_path))
    entered, release = threading.Event(), threading.Event()
    lookup = sup.process_for
    result = []
    def delayed(name):
        entered.set()
        assert release.wait(5)
        return lookup(name)
    monkeypatch.setattr(sup, 'process_for', delayed)
    monkeypatch.setattr(module, 'probe', lambda *args: False)
    worker = threading.Thread(target=lambda: result.append(sup.ensure('m')))
    worker.start()
    try:
        assert entered.wait(5)
        cancellation = lifecycle_worker.submit(sup.stop_all)
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        cancellation.result(5)
        assert result == [False]
        proc = lookup('m')
        assert proc.pid is None and proc.state == 'stopped'
    finally:
        release.set()
        worker.join(5)
        sup.stop_all()


def test_overlapping_recycle_finalizers_never_displace_an_owner(monkeypatch):
    proc = ModemProcess('overlap', SLEEPER)
    children = []
    published, release = threading.Event(), threading.Event()
    spawn, finish, terminate = module.spawn_child, proc._finish_transition, module._terminate
    monkeypatch.setattr(module, '_terminate', lambda p, grace: terminate(p, .05))
    def tracked(*args, **kwargs):
        assert all(child.retired for child in children)
        child = spawn(*args, **kwargs)
        children.append(child)
        return child
    def finalizing(generation):
        if len(children) == 2:
            published.set()
            assert release.wait(10)
        finish(generation)
    monkeypatch.setattr(module, 'spawn_child', tracked)
    monkeypatch.setattr(proc, '_finish_transition', finalizing)
    proc.start()
    first = lifecycle_worker.submit(proc.kill_and_respawn, grace=.05)
    try:
        assert published.wait(10)
        second = lifecycle_worker.submit(proc.kill_and_respawn, grace=.05)
        third = lifecycle_worker.submit(proc.kill_and_respawn, grace=.05)
        generation = proc._transition_owner
        assert generation is not None and not second.done.is_set() and not third.done.is_set()
        release.set()
        first.result(10)
        for contender in (second, third):
            contender.result(10)
        assert proc._transition_owner is None and len(children) == 4
        proc.stop(term_timeout_s=.05)
        assert all(child.retired and child.proc.poll() is not None for child in children)
    finally:
        release.set()
        first.result(10)
        proc.stop(term_timeout_s=.05)


@pytest.mark.parametrize('intent', ['stop', 'release'])
def test_delayed_recycle_cannot_retire_a_new_operator_owner(monkeypatch, intent):
    proc = ModemProcess('stale-recycle', SLEEPER)
    proc.start()
    entered, release = threading.Event(), threading.Event()
    errors = []
    retire = proc._retire

    def delayed(grace, **kwargs):
        if kwargs.get('restart'):
            entered.set()
            assert release.wait(5)
        return retire(grace, **kwargs)

    def recycle():
        try:
            proc.kill_and_respawn(grace=.05)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(proc, '_retire', delayed)
    worker = threading.Thread(target=recycle)
    worker.start()
    try:
        assert entered.wait(5)
        cancellation = lifecycle_worker.submit(getattr(proc, intent), term_timeout_s=.05)
        starting = lifecycle_worker.submit(proc.start, operator=intent == 'stop')
        release.set()
        cancellation.result(10)
        starting.result(10)
        owner = proc._proc
        worker.join(5)
        assert not worker.is_alive() and not errors
        assert proc._proc is owner and owner.poll() is None
    finally:
        release.set()
        worker.join(5)
        proc.stop(term_timeout_s=.05)


@pytest.mark.parametrize('operation', ['start', 'ensure_running', 'recycle', 'retire', 'stop'])
def test_all_retirement_entries_keep_one_transition_through_completion(monkeypatch, operation):
    proc = ModemProcess('serialized', SLEEPER, backoff_initial_s=0)
    proc.start(now=0)
    if operation in ('start', 'ensure_running'):
        # A real exited root still needs ownership retirement before launch.
        module.child_for(proc._proc).stop(.05, 5)
    entered, release = threading.Event(), threading.Event()
    terminate = module._terminate
    seen, errors = [], []

    def delayed(owner, grace):
        seen.append(owner)
        entered.set()
        assert release.wait(5)
        if not checks:
            inspect_owner()
        return terminate(owner, .05)

    def work():
        try:
            {'start': proc.start, 'ensure_running': proc.ensure_running,
             'recycle': proc.kill_and_respawn, 'retire': lambda: proc._retire(.05),
             'stop': proc.stop}[operation]()
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(module, '_terminate', delayed)
    worker = threading.Thread(target=work)
    worker.start()
    try:
        assert entered.wait(5)
        generation = proc._transition_owner
        owner_generation = proc._owner_generation
        assert generation is not None and owner_generation is not None
        checks = []
        def inspect_owner():
            assert not proc.ensure_running()
            for action in (proc.start, lambda: proc.start(operator=True),
                           proc.kill_and_respawn, lambda: proc._retire(.05)):
                with pytest.raises(SpawnError, match='stopping'):
                    action()
            with pytest.raises(SpawnError, match='stale'):
                proc._retire_owned(generation - 1, .05)
            checks.append(True)
        # Inspect inside this request's retirement hook. An independently
        # queued observation must wait until the entire transition is done.
        observation = lifecycle_worker.submit(lambda: proc._transition_owner)
        assert proc._transition_owner == generation
        assert proc._owner_generation == owner_generation
        assert proc.state == 'stopping' and len(seen) == 1
        release.set()
        worker.join(5)
        assert not worker.is_alive() and not errors
        assert observation.result(5) is None
        assert checks == [True]
        assert proc._transition_owner is None
        if operation in ('start', 'ensure_running', 'recycle'):
            assert proc.alive and proc._owner_generation == generation
    finally:
        release.set()
        worker.join(5)
        proc.stop(term_timeout_s=.05)


@pytest.mark.parametrize('prior_stops', [0, 2])
@pytest.mark.parametrize('new_stops', [1, 3])
def test_admitted_operator_start_cannot_erase_newer_stop(monkeypatch, prior_stops, new_stops):
    from contextlib import contextmanager
    proc = ModemProcess('counter', SLEEPER)
    for _ in range(prior_stops):
        proc.stop()
    entered, release = threading.Event(), threading.Event()
    transition = proc._transition
    errors, launches = [], []

    @contextmanager
    def paused(**kwargs):
        with transition(**kwargs) as generation:
            if kwargs.get('operator') and not entered.is_set():
                entered.set()
                assert release.wait(5)
            yield generation

    def start():
        try:
            proc.start(operator=True)
        except BaseException as exc:
            errors.append(exc)

    spawn = module.spawn_child
    def tracked(*args, **kwargs):
        launches.append(args)
        return spawn(*args, **kwargs)
    monkeypatch.setattr(proc, '_transition', paused)
    monkeypatch.setattr(module, 'spawn_child', tracked)
    worker = threading.Thread(target=start, name='admitted-start')
    worker.start()
    try:
        assert entered.wait(5)
        cancellations = [lifecycle_worker.submit(proc.stop) for _ in range(new_stops)]
        release.set()
        worker.join(5)
        for cancellation in cancellations:
            cancellation.result(5)
        assert not worker.is_alive()
        assert not launches, 'an older admitted start erased newer stop intent'
        assert len(errors) == 1 and isinstance(errors[0], SpawnError)
        assert proc._stop_requested and proc.state == 'stopped' and proc.pid is None
        assert proc._stop_requests == prior_stops + new_stops
        assert not proc.ensure_running()
        proc.start(operator=True)  # A genuinely later operator may acknowledge it.
        assert proc.alive and not proc._stop_requested
        assert proc._stop_requests == prior_stops + new_stops
    finally:
        release.set()
        worker.join(5)
        proc.stop(term_timeout_s=.05)


@pytest.mark.parametrize('failure', [OSError, KeyboardInterrupt])
def test_post_spawn_cleanup_receives_full_unkey_grace(monkeypatch, failure):
    seen = []
    proc = SimpleNamespace(pid=123, poll=lambda: None)
    child = SimpleNamespace(proc=proc, stop=lambda grace, timeout: seen.append(grace))
    proc._hfhost_child = child
    modem = ModemProcess('cleanup-budget', SLEEPER)
    def close():
        raise failure('log close failed')
    monkeypatch.setattr(modem, '_open_log', lambda: SimpleNamespace(close=close))
    monkeypatch.setattr(module, 'spawn_child', lambda *a, **kw: child)
    with pytest.raises((SpawnError, KeyboardInterrupt)):
        modem.start()
    assert seen == [module._UNKEY_GRACE_S]
    assert modem.pid is None


def test_stop_during_log_open_cancels_admitted_start(monkeypatch):
    proc = ModemProcess('prelaunch', SLEEPER)
    opened, release, stopped = threading.Event(), threading.Event(), threading.Event()
    launches, errors = [], []
    def open_log():
        opened.set()
        assert release.wait(5)
    def spawn(*args, **kwargs):
        launches.append(args)
        raise OSError('unexpected launch')
    def start():
        try:
            proc.start(operator=True)
        except SpawnError as exc:
            errors.append(exc)
    def stop():
        try:
            proc.stop()
        except SpawnError:
            pass
        finally:
            stopped.set()
    monkeypatch.setattr(proc, '_open_log', open_log)
    monkeypatch.setattr(module, 'spawn_child', spawn)
    worker = threading.Thread(target=start)
    stopper = threading.Thread(target=stop)
    worker.start()
    try:
        assert opened.wait(5)
        stopper.start()
        # Submission is independent of the busy worker; completion waits until
        # the worker can admit and finish the cancellation.
        assert not stopped.is_set()
        release.set()
        worker.join(5)
        assert not launches and errors and proc._stop_requested
        assert proc.pid is None and proc.state == 'stopped'
    finally:
        release.set()
        worker.join(5)
        if stopper.ident:
            stopper.join(5)
        proc.stop(term_timeout_s=.05)
