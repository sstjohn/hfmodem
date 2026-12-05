# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Portable, deterministic model of the native empty-list/unsignalled window."""
import ctypes as C
from types import SimpleNamespace

import pytest

from hfhost import _winlifecycle as win


@pytest.mark.parametrize('late_count', [1, 3])
def test_late_unpinned_exit_cannot_be_certified_by_empty_inventory(monkeypatch, late_count):
    state = {'total': 1, 'active': [10], 'late_wait': 258}
    closed = []

    def terminate(job, code):
        # A descendant is born AFTER pin_members captured the root, then the
        # active list empties BEFORE its retained process object is signalled.
        state.update(total=1 + late_count, active=[])
        proc.returncode = 1
        return 1

    def query(job, kind, data, size, returned):
        assert kind == 1  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        C.c_uint32.from_address(C.addressof(data._obj) + 36).value = state['total']
        return 1

    proc = SimpleNamespace(pid=10, returncode=None,
                           poll=lambda: proc.returncode,
                           wait=lambda timeout: 1,
                           _handle=SimpleNamespace(Close=lambda: closed.append('root')))
    api = SimpleNamespace(TerminateJobObject=terminate, QueryInformationJobObject=query,
                          CloseHandle=lambda h: closed.append(h) or 1,
                          WaitForSingleObject=lambda h, ms: state['late_wait'])
    monkeypatch.setattr(win, 'api', lambda: api)
    monkeypatch.setattr(win, 'reap', lambda *args: None)
    child = win.WindowsChild(proc, job=20, request=lambda proc: False)
    monkeypatch.setattr(child, 'members', lambda: list(state['active']))
    with pytest.raises(RuntimeError, match='unaccounted'):
        child.stop(0, 1)
    assert state['late_wait'] == 258 and state['active'] == []
    assert not child.retired and child.job == 20 and closed == []
    # A later empty snapshot cannot erase the lifetime accounting deficit.
    state['late_wait'] = 0
    with pytest.raises(RuntimeError, match='unaccounted'):
        child.stop(0, 1)
    assert not child.retired and closed == []


@pytest.mark.parametrize('failure', [None, 'wait', 'accounting'])
def test_accounted_descendants_require_signalled_wait_and_successful_query(monkeypatch, failure):
    calls = []

    def query(job, kind, data, size, returned):
        calls.append('accounting')
        if failure == 'accounting':
            raise OSError('accounting unavailable')
        C.c_uint32.from_address(C.addressof(data._obj) + 36).value = 2
        return 1

    def wait(handle, milliseconds):
        calls.append('wait')
        return 258 if failure == 'wait' else 0

    proc = SimpleNamespace(pid=10, returncode=0, poll=lambda: 0,
                           wait=lambda timeout: calls.append('root wait'),
                           _handle=SimpleNamespace(Close=lambda: calls.append('close root')))
    api = SimpleNamespace(QueryInformationJobObject=query, WaitForSingleObject=wait,
                          CloseHandle=lambda h: calls.append(('close', h)) or 1)
    monkeypatch.setattr(win, 'api', lambda: api)
    monkeypatch.setattr(win, 'reap', lambda *args: calls.append('reap'))
    child = win.WindowsChild(proc, job=20)
    child.pins[11] = 30
    monkeypatch.setattr(child, 'members', lambda: [])
    if failure:
        with pytest.raises(RuntimeError, match='unresolved'):
            child.stop(0, 1)
        assert not child.retired and child.job == 20 and child.pins == {11: 30}
        assert not any(isinstance(call, tuple) for call in calls)
    else:
        child.stop(0, 1)
        assert child.retired and child.job is None and child.pins == {}
        assert calls == ['root wait', 'wait', 'accounting', 'reap',
                         ('close', 30), ('close', 20), 'close root']


@pytest.mark.parametrize('failure', ['descendant_wait', 'root_wait', 'inventory',
                                    'accounting', 'reap', 'close_pin', 'close_job', 'close_root'])
@pytest.mark.parametrize('launch_failure', [False, True])
def test_all_exit_paths_retain_owner_until_proof_and_handle_cleanup(monkeypatch, failure, launch_failure):
    from hfhost import supervisor as module
    from hfhost.supervisor import ModemProcess, SpawnError
    state = {'root': None, 'active': [10, 11], 'fault': True, 'closed': []}

    class Handle(int):
        closed = False

        def Close(self):
            # CPython's Windows Handle marks itself closed before the API call.
            if self.closed:
                return
            self.closed = True
            if state['fault'] and failure == 'close_root':
                raise OSError('root handle close failed')
            state['closed'].append('root')

    def wait(timeout):
        if state['fault'] and failure == 'root_wait':
            raise RuntimeError('root wait failed')
        return state['root']

    proc = SimpleNamespace(pid=10, returncode=None, _handle=Handle(10),
                           stdin=None, stdout=None, stderr=None,
                           poll=lambda: state['root'], wait=wait)
    def kill():
        state['root'] = proc.returncode = 1
    proc.kill = kill

    def terminate(job, code):
        kill()
        state['active'] = []
        return 1

    def members(child):
        if state['fault'] and failure == 'inventory':
            raise RuntimeError('inventory failed')
        return list(state['active'])

    def query(job, kind, data, size, returned):
        if state['fault'] and failure == 'accounting':
            raise OSError('accounting failed')
        data._obj.total = 2
        return 1

    def close(handle):
        if state['fault'] and ((failure == 'close_pin' and handle == 30)
                               or (failure == 'close_job' and handle == 20)):
            raise OSError('handle close failed')
        state['closed'].append(handle)
        return 1

    def reap(*args):
        if state['fault'] and failure == 'reap':
            raise RuntimeError('output still held')

    def owned(handle, job, output):
        output._obj.value = 1
        return 1

    api = SimpleNamespace(CreateJobObjectW=lambda *a: 20,
                          SetInformationJobObject=lambda *a: 1,
                          AssignProcessToJobObject=lambda *a: 1,
                          TerminateJobObject=terminate, QueryInformationJobObject=query,
                          OpenProcess=lambda *a: 30, IsProcessInJob=owned,
                          WaitForSingleObject=lambda *a: 258 if state['fault'] and failure == 'descendant_wait' else 0,
                          CloseHandle=close)
    monkeypatch.setattr(win, 'api', lambda: api)
    monkeypatch.setattr(win, 'reap', reap)
    monkeypatch.setattr(win.WindowsChild, 'members', members)
    monkeypatch.setattr(win.WindowsChild, 'start_tracking', lambda self: None)
    def create(child, *args, **kwargs):
        child.proc = proc
        proc._child_created = True
        proc._hfhost_child = child
        return proc
    monkeypatch.setattr(win, 'create_process', create)
    def resumed_then_failed(proc):
        raise OSError('post-resume handle close failed')
    monkeypatch.setattr(win, 'resume', resumed_then_failed)
    monkeypatch.setattr(module, 'spawn_child', win.spawn)
    monkeypatch.setattr(win, 'python_command', lambda argv, env: (argv, env))
    modem = ModemProcess('rollback', ('test-child', 'arg'))
    if launch_failure:
        with pytest.raises((SpawnError, RuntimeError)):
            modem.start()
    else:
        child = win.WindowsChild(proc, job=20, request=lambda p: False)
        proc._hfhost_child = child
        modem._proc = proc
        with pytest.raises((RuntimeError, OSError)):
            modem.stop(term_timeout_s=0)
    assert modem.state == 'unresolved' and modem._proc is proc
    child = proc._hfhost_child
    assert not child.retired
    assert not modem.ensure_running()
    for action in (modem.start, modem.kill_and_respawn):
        with pytest.raises(SpawnError, match='unresolved'):
            action()
    if failure in {'descendant_wait', 'root_wait', 'inventory', 'accounting', 'reap'}:
        assert child.job == 20 and state['closed'] == []
    state['fault'] = False
    if failure == 'inventory':
        # Model an independently retained witness: no reconstruction from a PID.
        child.pins[11] = 30
    modem.stop(term_timeout_s=0)
    assert child.retired and modem.pid is None
    assert sorted(map(str, state['closed'])) == ['20', '30', 'root']


@pytest.mark.parametrize('name', ['python.exe', 'pythonw.exe'])
@pytest.mark.parametrize('relative', [False, True])
def test_venv_command_resolves_interpreter_before_selecting_stop_root(tmp_path, monkeypatch, name, relative):
    import os
    environment = tmp_path / 'space ü venv'
    scripts = environment / 'Scripts'
    scripts.mkdir(parents=True)
    interpreter = scripts / name
    interpreter.touch()
    home = tmp_path / 'base'
    home.mkdir()
    (home / name).touch()
    (environment / 'pyvenv.cfg').write_text(f'home = {home}\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    launch = os.path.relpath(interpreter) if relative else str(interpreter)
    argv, env = win.python_command([launch, '-c', 'pass'], {'kept': 'yes'})
    assert argv == [str(home / name), '-c', 'pass']
    assert env == {'kept': 'yes', '__PYVENV_LAUNCHER__': str(interpreter)}


@pytest.mark.parametrize('name', ['python', 'pythonw', 'PYTHON.EXE', 'PYTHONW.EXE'])
@pytest.mark.parametrize('location', ['absolute', 'relative', 'parent'])
def test_every_admitted_python_spelling_is_normalized(tmp_path, monkeypatch, name, location):
    import os
    scripts = tmp_path / 'space ü venv' / 'Scripts'
    scripts.mkdir(parents=True)
    filename = name if name.lower().endswith('.exe') else name + '.exe'
    launcher = scripts / filename
    launcher.touch()
    home = tmp_path / 'base'
    home.mkdir()
    (home / filename).touch()
    (scripts.parent / 'pyvenv.cfg').write_text(f'home = {home}\n', encoding='utf-8')
    parent = tmp_path / 'parent'
    parent.mkdir()
    monkeypatch.chdir(parent if location == 'parent' else tmp_path)
    spelling = scripts / name
    launch = str(spelling) if location == 'absolute' else os.path.relpath(spelling)
    argv, env = win.python_command([launch, '-c', 'pass'], {})
    assert argv[0] == str(home / filename)
    assert env['__PYVENV_LAUNCHER__'] == str(launcher)


@pytest.mark.parametrize('command', ['python', 'python.exe', 'pythonw', 'pythonw.exe',
    'py', 'py.exe', 'pyw', 'pyw.exe', './py', './py.exe', './pyw', './pyw.exe',
    'C:/launch/py', 'C:/launch/py.exe', 'C:/launch/pyw', 'C:/launch/pyw.exe',
    '//server/share/python.exe', r'\\?\C:\launch\python.exe', './python3.exe', './python.exe.', './python.exe ',
    './python.cmd', './cmd.exe', './renamed.exe', 'C:python.exe'])
def test_ambiguous_launcher_is_refused_before_creation(monkeypatch, command):
    calls = []
    monkeypatch.setattr(win, 'api', lambda: calls.append('kernel') or None)
    with pytest.raises(OSError, match='interpreter|launcher|executable'):
        win.spawn([command, '-c', 'pass'])
    assert calls == []


@pytest.mark.parametrize('failure', ['absent', 'request_error', 'wait_error', 'early_timeout'])
def test_stop_fault_cannot_shorten_grace(monkeypatch, failure):
    import subprocess
    clock = [0.0]
    forced_at, requests = [], []
    proc = SimpleNamespace(pid=10, returncode=None, poll=lambda: proc.returncode,
                           _handle=SimpleNamespace(Close=lambda: None))
    def wait(timeout):
        if proc.returncode is not None:
            return proc.returncode
        if failure == 'wait_error':
            raise OSError('wait unavailable')
        if failure == 'early_timeout':
            raise subprocess.TimeoutExpired('child', timeout)
        clock[0] += timeout
        raise subprocess.TimeoutExpired('child', timeout)
    proc.wait = wait
    def kill():
        forced_at.append(clock[0])
        proc.returncode = 1
    proc.kill = kill
    def request(proc):
        requests.append(clock[0])
        if failure == 'request_error':
            raise OSError('request unavailable')
        return failure in ('wait_error', 'early_timeout')
    monkeypatch.setattr(win.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(win.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(win, 'reap', lambda *args: None)
    child = win.WindowsChild(proc, request=request)
    if failure.endswith('error'):
        with pytest.raises(RuntimeError, match='unresolved'):
            child.stop(1, 5)
    else:
        child.stop(1, 5)
    assert forced_at and forced_at[0] >= 1, 'force bypassed the grace deadline'
    assert requests


def test_late_channel_receives_full_cleanup_grace(monkeypatch):
    import subprocess
    clock, forced = [0.0], []
    proc = SimpleNamespace(pid=10, returncode=None, poll=lambda: proc.returncode,
                           _handle=SimpleNamespace(Close=lambda: None))
    def wait(timeout):
        if proc.returncode is not None:
            return proc.returncode
        clock[0] += timeout
        if timeout < 1:
            raise subprocess.TimeoutExpired('child', timeout)
        proc.returncode = 0
        return 0
    def kill():
        forced.append(clock[0])
        proc.returncode = 1
    proc.wait, proc.kill = wait, kill
    monkeypatch.setattr(win.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(win.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(win, 'reap', lambda *args: None)
    child = win.WindowsChild(proc, request=lambda proc: clock[0] >= .75)
    result = child.stop(1, 5)
    assert not forced and result.cooperative
    assert 1.75 <= clock[0] <= 2


@pytest.mark.parametrize('updated_after_delivery', [False, True])
def test_late_declared_grace_is_refreshed_without_sliding_deadline(monkeypatch, updated_after_delivery):
    import subprocess
    clock, forced, delivered = [0.0], [], []
    proc = SimpleNamespace(pid=10, returncode=None, poll=lambda: proc.returncode,
                           _handle=SimpleNamespace(Close=lambda: None))
    def wait(timeout):
        if proc.returncode is not None:
            return proc.returncode
        clock[0] += timeout
        raise subprocess.TimeoutExpired('child', timeout)
    def request(proc):
        if clock[0] < .5:
            return False
        delivered.append(clock[0])
        return True
    def kill():
        forced.append(clock[0])
        proc.returncode = 1
    proc.wait, proc.kill = wait, kill
    monkeypatch.setattr(win.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(win.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(win, 'reap', lambda *args: None)
    child = win.WindowsChild(proc, request=request)
    child.minimum_grace = lambda: 46 if clock[0] >= (1 if updated_after_delivery else .5) else 1
    child.stop(1, 5)
    assert len(delivered) == 1
    assert delivered[0] + 46 <= forced[0] < delivered[0] + 46.1


@pytest.mark.parametrize('fault', [None, 'missing_identity', 'foreign_identity', 'observer', 'close_port'])
def test_lifetime_observer_retains_completed_identity_and_closes_after_proof(monkeypatch, fault):
    import queue
    import threading
    messages, observed, local = queue.Queue(), threading.Event(), threading.local()
    calls, closed = [], []
    for pid in (10, 11, 11):
        messages.put(pid)
    def get(port, message, key, pid, timeout):
        try:
            value = messages.get(timeout=timeout / 1000)
        except queue.Empty:
            local.error = 258
            observed.set()
            return 0
        if fault == 'observer':
            observed.set()
            raise OSError('observer unavailable')
        message._obj.value, pid._obj.value = 6, value
        return 1
    def open_process(rights, inherit, pid):
        calls.append(('open', pid))
        local.error = 87
        return 0 if fault == 'missing_identity' else 30
    def owned(handle, job, output):
        output._obj.value = fault != 'foreign_identity'
        return 1
    def query(job, kind, data, size, returned):
        data._obj.total = 2
        return 1
    def close(handle):
        if fault == 'close_port' and handle == 40 and not closed:
            closed.append('port failure')
            raise OSError('port close failed')
        closed.append(handle)
        return 1
    proc = SimpleNamespace(pid=10, returncode=None, poll=lambda: proc.returncode,
                           wait=lambda timeout: proc.returncode,
                           _handle=SimpleNamespace(Close=lambda: closed.append('root')))
    api = SimpleNamespace(CreateIoCompletionPort=lambda *a: 40,
                          SetInformationJobObject=lambda *a: 1,
                          GetQueuedCompletionStatus=get, OpenProcess=open_process,
                          IsProcessInJob=owned, QueryInformationJobObject=query,
                          WaitForSingleObject=lambda *a: calls.append('wait') or 0,
                          CloseHandle=close)
    monkeypatch.setattr(win, 'api', lambda: api)
    monkeypatch.setattr(C, 'get_last_error', lambda: local.error, raising=False)
    monkeypatch.setattr(win, 'reap', lambda *a: None)
    child = win.WindowsChild(proc, job=20)
    monkeypatch.setattr(child, 'members', lambda: [])
    child.start_tracking()
    assert observed.wait(2), 'observer did not consume lifetime notifications'
    proc.returncode = 0  # Every descendant has disappeared before stop begins.
    if fault in ('missing_identity', 'foreign_identity', 'observer'):
        with pytest.raises(RuntimeError, match='unaccounted|observation failed'):
            child.stop(0, 1)
        assert not child.retired and closed in ([], [30, 30])
        # Retry still cannot invent a missing identity from an empty inventory.
        with pytest.raises(RuntimeError, match='unaccounted'):
            child.stop(0, 1)
        assert child.job == 20
    else:
        assert child.pins == {11: 30}
        assert calls == [('open', 11)]
        if fault == 'close_port':
            with pytest.raises(OSError, match='port close failed'):
                child.stop(0, 1)
            assert child.exit_proven and not child.retired
        child.stop(0, 1)
        assert child.retired and child.tracker is None
        assert calls.count('wait') == 1
        assert closed[-4:] == [40, 30, 20, 'root']
    assert child.tracker is None


@pytest.mark.parametrize('option', [{'shell': True}, {'executable': 'py.exe'}])
def test_spawn_cannot_override_normalized_interpreter(monkeypatch, option):
    calls = []
    monkeypatch.setattr(win, 'api', lambda: calls.append('kernel') or None)
    with pytest.raises(OSError, match='override'):
        win.spawn(['./python.exe', '-c', 'pass'], **option)
    assert calls == []


@pytest.mark.parametrize('case', ['base', 'nested', 'cycle', 'relative_home', 'missing_home', 'alias'])
def test_interpreter_identity_and_invalid_venv_are_closed(tmp_path, monkeypatch, case):
    scripts = tmp_path / 'venv' / 'Scripts'
    scripts.mkdir(parents=True)
    launcher = scripts / 'python.exe'
    launcher.touch()
    base = tmp_path / 'base'
    base.mkdir()
    (base / 'python.exe').touch()
    config = scripts.parent / 'pyvenv.cfg'
    if case != 'base':
        home = {'cycle': scripts, 'relative_home': 'relative',
                'missing_home': tmp_path / 'missing'}.get(case, base)
        config.write_text(f'home = {home}\n', encoding='utf-8')
    if case == 'nested':
        final = tmp_path / 'final'
        final.mkdir()
        (final / 'python.exe').touch()
        (base / 'pyvenv.cfg').write_text(f'home = {final}\n', encoding='utf-8')
    if case == 'alias':
        # Model an alias/junction without requiring Windows symlink privilege.
        resolve = type(launcher).resolve
        monkeypatch.setattr(type(launcher), 'resolve',
                            lambda path: base / 'python.exe' if path == launcher else resolve(path))
    if case in ('cycle', 'relative_home', 'missing_home', 'alias'):
        with pytest.raises(OSError, match='interpreter|launcher|executable'):
            win.python_command([str(launcher)], {})
    else:
        argv, env = win.python_command([str(launcher)], {'__PYVENV_LAUNCHER__': 'foreign'})
        assert argv == [str(launcher if case == 'base' else final / 'python.exe')]
        assert env == ({} if case == 'base' else {'__PYVENV_LAUNCHER__': str(launcher)})


@pytest.mark.parametrize('failure_at', ['initial', 'delivered'])
def test_failed_grace_lookup_uses_safe_budget_before_force(monkeypatch, failure_at):
    import subprocess
    clock, requested, forced = [0.0], [], []
    proc = SimpleNamespace(pid=10, returncode=None, poll=lambda: proc.returncode,
                           _handle=SimpleNamespace(Close=lambda: None))
    def wait(timeout):
        if proc.returncode is not None:
            return proc.returncode
        clock[0] += timeout
        raise subprocess.TimeoutExpired('child', timeout)
    def request(proc):
        requested.append(clock[0])
        return True
    def minimum():
        if failure_at == 'initial' or requested:
            raise OSError('stop record unavailable')
        return .05
    def kill():
        forced.append(clock[0])
        proc.returncode = 1
    proc.wait, proc.kill = wait, kill
    monkeypatch.setattr(win.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(win.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(win, 'reap', lambda *args: None)
    child = win.WindowsChild(proc, request=request)
    child.minimum_grace = minimum
    with pytest.raises(RuntimeError, match='stop record unavailable'):
        child.stop(.05, 5)
    assert len(requested) == 1
    assert requested[0] + win.UNKEY_GRACE_S <= forced[0] < requested[0] + win.UNKEY_GRACE_S + .1
    assert not child.retired
    child.minimum_grace = None
    child.stop(0, 5)
    assert child.retired


@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('step', ['poll', 'declared grace', 'stop request', 'grace wait', 'job inventory',
                                  'between steps'])
def test_no_failing_step_can_skip_or_hasten_job_termination(monkeypatch, step, error):
    import subprocess
    clock, terminated, delivered = [0.0], [], []
    state = {'active': [10, 11], 'broken': True}

    def fault(name):
        if state['broken'] and name == step:
            raise error(f'{name} unavailable')

    def poll():
        fault('poll')
        return proc.returncode

    def wait(timeout):
        if proc.returncode is not None:
            return proc.returncode
        fault('grace wait')
        clock[0] += timeout
        raise subprocess.TimeoutExpired('child', timeout)

    def request(proc):
        fault('stop request')
        delivered.append(clock[0])
        return True

    def declaration():
        fault('declared grace')
        return .5

    def members(child):
        fault('job inventory')
        return list(state['active'])

    def terminate(job, code):
        terminated.append(clock[0])
        proc.returncode = 1
        state['active'] = []
        return 1

    def owned(handle, job, output):
        output._obj.value = 1
        return 1

    def query(job, kind, data, size, returned):
        data._obj.total = 2
        return 1

    proc = SimpleNamespace(pid=10, returncode=None, poll=poll, wait=wait,
                           _handle=SimpleNamespace(Close=lambda: None))
    api = SimpleNamespace(TerminateJobObject=terminate, QueryInformationJobObject=query,
                          OpenProcess=lambda *a: 30, IsProcessInJob=owned,
                          WaitForSingleObject=lambda *a: 0, CloseHandle=lambda h: 1)
    monkeypatch.setattr(win, 'api', lambda: api)
    monkeypatch.setattr(win, 'reap', lambda *args: None)
    monkeypatch.setattr(win.WindowsChild, 'members', members)
    def sleep(delay):
        # Not a guarded step: an interrupt can land anywhere in the grace loop.
        if state.pop('interruptible', False):
            fault('between steps')
        clock[0] += delay

    state['interruptible'] = True
    monkeypatch.setattr(win.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(win.time, 'sleep', sleep)
    child = win.WindowsChild(proc, job=20, request=request)
    child.minimum_grace = declaration
    # An ordinary failure is reported as an unresolved attempt; anything else
    # (interrupt, exit) is re-raised as itself, in both cases after the force rung.
    with pytest.raises(RuntimeError if error is OSError else error, match=f'{step} unavailable'):
        child.stop(1, 5)
    grace = win.UNKEY_GRACE_S if step == 'declared grace' else 1
    assert len(terminated) == 1 and terminated[0] >= grace, 'force skipped or ahead of the grace'
    assert delivered == ([] if step == 'stop request' else [0.0])
    assert not child.retired and child.retirement_started and child.job == 20
    state['broken'] = False
    if step == 'job inventory':
        # Model an independently retained witness: no reconstruction from a PID.
        child.pins[11] = 30
    child.stop(1, 5)
    assert child.retired and len(terminated) == 1


@pytest.mark.parametrize('listed, forced', [([10], False), ([10, 11], True)])
def test_exited_root_still_listed_is_not_a_forced_outcome(monkeypatch, listed, forced):
    state = {'active': list(listed)}
    terminated = []

    def terminate(job, code):
        terminated.append(job)
        state['active'] = []
        return 1

    def query(job, kind, data, size, returned):
        data._obj.total = len(listed)
        return 1

    def owned(handle, job, output):
        output._obj.value = 1
        return 1

    proc = SimpleNamespace(pid=10, returncode=None, poll=lambda: proc.returncode,
                           wait=lambda timeout: setattr(proc, 'returncode', 0),
                           _handle=SimpleNamespace(Close=lambda: None))
    api = SimpleNamespace(TerminateJobObject=terminate, QueryInformationJobObject=query,
                          OpenProcess=lambda *a: 30, IsProcessInJob=owned,
                          WaitForSingleObject=lambda *a: 0, CloseHandle=lambda h: 1)
    monkeypatch.setattr(win, 'api', lambda: api)
    monkeypatch.setattr(win, 'reap', lambda *args: None)
    monkeypatch.setattr(win.WindowsChild, 'members', lambda self: list(state['active']))
    result = win.WindowsChild(proc, job=20, request=lambda proc: True).stop(1, 5)
    assert terminated == [20]
    assert (result.cooperative, result.forced) == (not forced, forced)
