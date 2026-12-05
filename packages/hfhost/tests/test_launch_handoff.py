# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Interruptions at launch handoffs use real, device-free children."""
import os
import inspect
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hfhost import lifecycle, supervisor as module
from hfhost._lifecycle_worker import worker
from hfhost.config import ModemConfig, SpawnGroupConfig
from hfhost.supervisor import ModemProcess, SpawnError, Supervisor


@pytest.mark.parametrize('failure', [KeyboardInterrupt, RuntimeError])
@pytest.mark.parametrize('boundary', ['spawn_return', 'popen_return', 'supervisor_assignment', 'owner_generation'])
@pytest.mark.parametrize('unresolved', [False, True])
def test_interrupted_handoff_retains_and_retires_child(monkeypatch, boundary, failure, unresolved):
    modem = ModemProcess('handoff', (sys.executable, '-c', 'import time; time.sleep(60)'))
    children = []
    if boundary == 'spawn_return':
        original = module.spawn_child
        def interrupted(*args, **kwargs):
            child = original(*args, **kwargs)
            children.append(child)
            raise failure('handoff fault')
        monkeypatch.setattr(module, 'spawn_child', interrupted)
    elif boundary == 'popen_return':
        original = subprocess.Popen.__init__
        def interrupted(proc, *args, **kwargs):
            original(proc, *args, **kwargs)
            children.append(lifecycle.child_for(proc))
            raise failure('handoff fault')
        monkeypatch.setattr(subprocess.Popen, '__init__', interrupted)
    else:
        lines, first_line = inspect.getsourcelines(ModemProcess._start_owned)
        statement = ('self._proc = child.proc' if boundary == 'supervisor_assignment'
                     else 'self._owner_generation = generation')
        target = first_line + next(i for i, line in enumerate(lines) if line.strip() == statement)
        def trace(frame, event, arg):
            if frame.f_code is ModemProcess._start_owned.__code__ and event == 'line' and frame.f_lineno == target:
                children.append(frame.f_locals['child'])
                raise failure('handoff fault')
            return trace
        worker.call(sys.settrace, trace)
    # A portable short grace keeps real sleepers cheap; full-grace rollback has
    # its own existing cooperative-marker tests.
    monkeypatch.setattr(module, '_UNKEY_GRACE_S', .02)
    monkeypatch.setattr(lifecycle, 'UNKEY_GRACE_S', .02)
    if os.name == 'nt':
        from hfhost import _winlifecycle as win
        monkeypatch.setattr(win, 'UNKEY_GRACE_S', .02)
    cls = lifecycle.PosixChild if os.name != 'nt' else win.WindowsChild
    stop = cls.stop
    def retirement(child, *args):
        if unresolved:
            raise RuntimeError('retirement fault')
        return stop(child, *args)
    monkeypatch.setattr(cls, 'stop', retirement)
    try:
        with pytest.raises((KeyboardInterrupt, SpawnError)):
            modem.start()
        assert len(children) == 1
        child = children[0]
        if unresolved:
            assert modem.pid == child.proc.pid and modem.state == 'unresolved'
            assert not modem.ensure_running()
            with pytest.raises(SpawnError):
                modem.start(operator=True)
        else:
            assert child.retired and child.proc.poll() is not None
            assert modem.pid is None
        monkeypatch.setattr(cls, 'stop', stop)
        modem.stop(term_timeout_s=.02)
        assert child.retired and child.proc.poll() is not None
        assert modem.pid is None
    finally:
        worker.call(sys.settrace, None)
        monkeypatch.setattr(cls, 'stop', stop)
        for child in children:
            stop(child, .02, 5)
        modem.stop(term_timeout_s=.02)


@pytest.mark.parametrize('grouped', [False, True])
def test_session_release_allows_reacquire_but_station_stop_stays_latched(tmp_path, monkeypatch, grouped):
    argv = (sys.executable, '-c', 'import time; time.sleep(60)')
    modems = tuple(ModemConfig(name=n, cmd_port=i + 1, data_port=0,
                    spawn=None if grouped else argv, spawn_group='pair' if grouped else None)
                   for i, n in enumerate(('a', 'b')))
    config = SimpleNamespace(modems=modems, modem=lambda n: next(m for m in modems if m.name == n),
                             spawn_groups=(SpawnGroupConfig('pair', argv),) if grouped else ())
    sup = Supervisor(config, str(tmp_path))
    monkeypatch.setattr(module, 'probe', lambda *args: False)
    terminate = module._terminate
    monkeypatch.setattr(module, '_terminate', lambda p, grace: terminate(p, .02))
    try:
        first = sup.acquire('a')
        old = first._proc
        if grouped:
            assert sup.acquire('b') is first
            sup.release('a')
            assert first.alive
            sup.release('b')
        else:
            sup.release('a')
        assert old.poll() is not None and first.pid is None
        assert not first.start_blocked and first.state == 'stopped'
        assert sup.ensure('a')
        assert sup.acquire('a') is first and first._proc is not old
        sup.stop_all()
        sup.release('a')
        assert not sup.ensure('a')
        with pytest.raises(SpawnError):
            sup.acquire('a')
    finally:
        sup.stop_all()
