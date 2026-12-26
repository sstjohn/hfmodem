# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native process fixtures only: marker files stand in for cleanup, never devices."""
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from hfhost.supervisor import ModemProcess, SpawnError

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools'))

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='native Windows job and event APIs')


def ready(path):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        if path.exists() and path.read_text():
            return path.read_text()
        time.sleep(.01)
    pytest.fail('child never published readiness')


def test_owned_output_holding_grandchild_is_reaped(tmp_path):
    from hfhost.lifecycle import spawn_child
    marker = tmp_path / 'grandchild'
    src = ("import subprocess,sys,time\n"
           "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
           f"open({str(marker)!r},'w').write(str(p.pid))\n"
           "time.sleep(60)\n")
    child = spawn_child([sys.executable, '-c', src], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    from hfhost import _winlifecycle as win
    handle = None
    try:
        pid = int(ready(marker))
        handle = win.api().OpenProcess(0x100000, False, pid)
        assert handle
        started = time.monotonic()
        result = child.stop(.3, 5)
        assert time.monotonic() - started < 6
        assert result.forced and not result.ptt_confirmed
        assert win.api().WaitForSingleObject(handle, 0) == 0
        assert child.proc.returncode is not None
        assert child.retired
    finally:
        child.stop(.01, 5)
        if handle:
            win.api().CloseHandle(handle)


@pytest.mark.parametrize('failure', ['AssignProcessToJobObject', 'ResumeThread'])
def test_failed_launch_never_executes_and_releases_handles(tmp_path, monkeypatch, failure):
    import gc
    from hfhost import _winlifecycle as win
    from tools.windows_contract.harness import handle_snapshot, require_clean, prepare_process_runtime
    prepare_process_runtime(tmp_path)
    marker = tmp_path / 'must-not-execute'
    win.api()
    # Match OwnedJob's pre-measurement setup: earlier tests' cyclic Popen
    # objects must not be collected halfway through pinning this baseline.
    gc.collect()
    before = handle_snapshot()
    p = ModemProcess('fail', (sys.executable, '-c', f'open({str(marker)!r},"w").write("ran")'))
    with monkeypatch.context() as patch:
        patch.setattr(win.api(), failure, lambda *args: 0 if failure.startswith('Assign') else 0xffffffff)
        with pytest.raises(SpawnError):
            p.start()
    assert not marker.exists()
    assert p.pid is None
    require_clean(before, handle_snapshot(before), [])


@pytest.mark.parametrize('operation', ['OpenEventW', 'SetEvent', 'TerminateJobObject', 'QueryInformationJobObject'])
def test_stop_api_errors_are_bounded_and_retained(tmp_path, monkeypatch, operation):
    from hfhost import _winlifecycle as win
    marker = tmp_path / 'ready'
    src = ("import signal,time\nfrom hfmodem.core import winproc\n"
           "signal.signal(signal.SIGTERM,signal.SIG_IGN)\nwinproc.declare_grace(7)\nwinproc.install_channels()\n"
           f"open({str(marker)!r},'w').write('ready')\ntime.sleep(60)")
    p = ModemProcess('fault', (sys.executable, '-c', src))
    p.start()
    try:
        ready(marker)
        old = p.pid
        def denied(*args):
            C.set_last_error(5)
            return 0
        started = time.monotonic()
        with monkeypatch.context() as patch:
            patch.setattr(win.api(), operation, denied)
            with pytest.raises(RuntimeError):
                p.kill_and_respawn(grace=.1)
        assert time.monotonic() - started < 6
        assert p.state == 'unresolved' and p.pid == old
        assert not p.ensure_running()
        with pytest.raises(SpawnError):
            p.start()
    finally:
        p.stop(term_timeout_s=.1)


def test_parent_crash_closes_job_and_retires_descendants(tmp_path):
    from hfhost import _winlifecycle as win
    marker = tmp_path / 'child'
    release = tmp_path / 'release'
    src = ("from hfhost.supervisor import ModemProcess\nimport os,sys,time\n"
           "p=ModemProcess('child',(sys.executable,'-c','import time;time.sleep(60)'))\np.start()\n"
           f"open({str(marker)!r},'w').write(str(p.pid))\n"
           f"while not os.path.exists({str(release)!r}): time.sleep(.01)\n"
           "os._exit(23)")
    parent = subprocess.Popen([sys.executable, '-c', src])
    handle = None
    try:
        pid = int(ready(marker))
        handle = win.api().OpenProcess(0x100000, False, pid)
        assert handle
        release.touch()
        assert parent.wait(5) == 23
        assert win.api().WaitForSingleObject(handle, 5000) == 0
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.wait(5)
        if handle:
            win.api().CloseHandle(handle)


def test_real_venv_redirector_preserves_prefix_and_cooperative_stop(tmp_path):
    import venv
    environment = tmp_path / 'space ü venv'
    venv.EnvBuilder(with_pip=False).create(environment)
    marker = tmp_path / 'cleanup'
    prefix = tmp_path / 'prefix'
    src = ("import sys,signal,time\nfrom hfmodem.core import winproc\n"
           f"def stop(*args):\n open({str(marker)!r},'w').write('retired')\n raise SystemExit(0)\n"
           "signal.signal(signal.SIGTERM,stop)\nwinproc.declare_grace(7)\nwinproc.install_channels()\n"
           f"open({str(prefix)!r},'w').write(sys.prefix)\nwhile True: time.sleep(.02)")
    p = ModemProcess('venv', (str(environment / 'Scripts/python.exe'), '-c', src))
    p.start()
    try:
        assert Path(ready(prefix)) == environment
        p.stop()
        assert marker.read_text() == 'retired'
        assert p.last_stop.cooperative and not p.last_stop.forced
        assert not p.last_stop.ptt_confirmed
    finally:
        p.stop(term_timeout_s=.1)


@pytest.mark.parametrize('mode', ['gil', 'finalizing', 'lost-channel'])
def test_unresponsive_child_still_observes_grace_and_is_contained(tmp_path, mode):
    marker = tmp_path / 'ready'
    setup = ("import ctypes,signal,sys,time,atexit\nfrom hfmodem.core import winproc\n"
             "signal.signal(signal.SIGTERM,signal.SIG_IGN)\nwinproc.declare_grace(7)\nwinproc.install_channels()\n")
    block = "ctypes.PyDLL('kernel32').Sleep(60000)"
    if mode == 'lost-channel':
        setup = 'import time\n'
        block = 'time.sleep(60)'
    if mode == 'finalizing':
        setup += f'atexit.register(lambda: {block})\n'
        block = 'sys.exit(0)'
    src = setup + f"open({str(marker)!r},'w').write('ready')\n" + block
    p = ModemProcess('blocked', (sys.executable, '-c', src))
    p.start()
    try:
        ready(marker)
        started = time.monotonic()
        p.stop(term_timeout_s=.3)
        elapsed = time.monotonic() - started
        assert elapsed < 6
        assert elapsed >= .3
        assert p.last_stop.forced and not p.last_stop.ptt_confirmed
        assert not p.alive and p.pid is None
    finally:
        p.stop(term_timeout_s=.1)


def test_stop_uses_pinned_handle_not_reused_pid(tmp_path):
    from types import SimpleNamespace
    from hfhost import _winlifecycle as win
    procs = []
    for name in ('target', 'decoy'):
        marker = tmp_path / name
        src = ("import signal,time\nfrom hfmodem.core import winproc\n"
               f"def stop(*args):\n open({str(marker)+'.stopped'!r},'w').write('retired')\n raise SystemExit(0)\n"
               "signal.signal(signal.SIGTERM,stop)\nwinproc.declare_grace(7)\nwinproc.install_channels()\n"
               f"open({str(marker)!r},'w').write('ready')\nwhile True: time.sleep(.02)")
        p = ModemProcess(name, (sys.executable, '-c', src))
        p.start()
        procs.append(p)
    try:
        for name in ('target', 'decoy'):
            ready(tmp_path / name)
        target, decoy = procs
        stale = SimpleNamespace(pid=decoy.pid, _handle=target._proc._handle)
        assert win.request_stop(stale)
        ready(tmp_path / 'target.stopped')
        assert decoy.alive and not (tmp_path / 'decoy.stopped').exists()
    finally:
        for p in procs:
            p.stop(term_timeout_s=.3)


def test_failed_grace_wait_still_forces_and_observes_tree(tmp_path, monkeypatch):
    from hfhost.lifecycle import spawn_child
    child = spawn_child([sys.executable, '-c', 'import time;time.sleep(60)'],
                        request_stop=lambda proc: True, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    wait = child.proc.wait
    calls = []
    def failed_once(timeout=None):
        calls.append(timeout)
        if len(calls) == 1:
            raise OSError(5, 'wait access denied')
        return wait(timeout)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(child.proc, 'wait', failed_once)
            with pytest.raises(RuntimeError, match='unresolved'):
                child.stop(.1, 5)
        assert len(calls) >= 2
        assert child.proc.poll() is not None
        assert child.members() == []
        assert not child.retired
    finally:
        child.stop(.1, 5)


def test_natural_root_exit_retires_descendant_before_port_probe(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hfhost import _winlifecycle as win
    import hfhost.supervisor as module
    from hfhost.config import ModemConfig
    marker = tmp_path / 'descendant'
    src = ("import subprocess,sys\n"
           "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
           f"open({str(marker)!r},'w').write(str(p.pid))\n")
    modem = ModemConfig(name='natural', cmd_port=1, data_port=2,
                        spawn=(sys.executable, '-c', src))
    config = SimpleNamespace(modem=lambda name: modem, spawn_groups=(), modems=(modem,))
    sup = module.Supervisor(config, str(tmp_path))
    p = sup.process_for('natural')
    p.start()
    handle = None
    try:
        pid = int(ready(marker))
        handle = win.api().OpenProcess(0x100000, False, pid)
        assert handle
        p._proc.wait(5)
        probes = []
        monkeypatch.setattr(module, 'probe', lambda *args: probes.append(args) or True)
        assert not sup.ensure('natural')
        assert probes == [] and p.pid is None
        assert win.api().WaitForSingleObject(handle, 0) == 0
    finally:
        p.stop(term_timeout_s=.1)
        if handle:
            win.api().CloseHandle(handle)


def test_late_descendant_after_pin_snapshot_blocks_retirement(tmp_path, monkeypatch):
    from hfhost import _winlifecycle as win
    release, marker = tmp_path / 'create', tmp_path / 'late'
    src = ("import os,subprocess,sys,time\n"
           f"while not os.path.exists({str(release)!r}): time.sleep(.005)\n"
           "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
           f"open({str(marker)!r},'w').write(str(p.pid))\n"
           "time.sleep(60)\n")
    modem = ModemProcess('late', (sys.executable, '-c', src), request_stop=lambda p: False)
    modem.start()
    child = modem._proc._hfhost_child
    handle = None
    pin = child.pin_members

    def delayed(deadline):
        nonlocal handle
        members = pin(deadline)
        assert members == [child.proc.pid]
        release.touch()
        pid = int(ready(marker))
        handle = win.checked(win.api().OpenProcess(0x100000, False, pid), 'OpenProcess witness')
        assert win.api().WaitForSingleObject(handle, 0) == 258
        assert pid not in child.pins
        return members

    try:
        with monkeypatch.context() as patch:
            # Model a lost lifetime notification as well as the late snapshot.
            # The accounting gate must still reject the unknown identity.
            patch.setattr(child, 'pin_process', lambda pid: None)
            patch.setattr(child, 'pin_members', delayed)
            with pytest.raises(RuntimeError, match='unaccounted'):
                modem.kill_and_respawn(grace=0)
        assert not child.retired and child.job is not None
        assert modem.state == 'unresolved' and modem.pid == child.proc.pid
        assert not modem.ensure_running()
        with pytest.raises(SpawnError, match='unresolved'):
            modem.start()
        assert child.members() == []
        assert win.api().WaitForSingleObject(handle, 5000) == 0
        with pytest.raises(RuntimeError, match='unaccounted'):
            modem.stop(term_timeout_s=0)
        assert not child.retired
    finally:
        # The fixture holds the missing identity independently. Production
        # must retain unresolved ownership; only this witness can prove exit.
        if child.job is not None:
            win.checked(win.api().TerminateJobObject(child.job, 1), 'TerminateJobObject cleanup')
        child.proc.wait(5)
        child.finish_tracking(time.monotonic() + 5)
        if child.completion_port is not None:
            win._close(child.completion_port)
            child.completion_port = None
        if handle:
            assert win.api().WaitForSingleObject(handle, 5000) == 0
            win._close(handle)
        for pinned in child.pins.values():
            assert win.api().WaitForSingleObject(pinned, 5000) == 0
            win._close(pinned)
        child.pins.clear()
        if child.job is not None:
            win._close(child.job)
            child.job = None
            child.proc._handle.Close()


@pytest.mark.parametrize('attempt', range(5))
def test_post_resume_failure_retains_live_descendant_ownership(tmp_path, monkeypatch, attempt):
    from hfhost import _winlifecycle as win
    marker = tmp_path / 'descendant'
    src = ("import subprocess,sys,time\n"
           "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
           f"open({str(marker)!r},'w').write(str(p.pid))\n"
           "time.sleep(60)\n")
    modem = ModemProcess('failed-launch', (sys.executable, '-c', src))
    resume, terminate = win.resume, win.api().TerminateJobObject
    witness, launched = None, None

    def after_resume(proc):
        nonlocal witness, launched
        launched = proc
        resume(proc)
        pid = int(ready(marker))
        witness = win.checked(win.api().OpenProcess(0x100000, False, pid), 'OpenProcess witness')
        assert win.api().WaitForSingleObject(witness, 0) == 258
        raise OSError('injected post-resume close failure')

    def delayed_termination(job, code):
        # Keep the real descendant unsignalled until the fixture releases it.
        # This forces the same ownership interval as delayed kernel teardown.
        launched.kill()
        return 1

    try:
        with monkeypatch.context() as patch:
            patch.setattr(win, 'resume', after_resume)
            patch.setattr(win.api(), 'TerminateJobObject', delayed_termination)
            with pytest.raises(SpawnError):
                modem.start()
        assert modem.state == 'unresolved' and modem._proc is launched
        child = launched._hfhost_child
        assert child.job is not None and not child.retired
        assert win.api().WaitForSingleObject(witness, 0) == 258
        assert not modem.ensure_running()
        for action in (modem.start, modem.kill_and_respawn, lambda: modem.start(operator=True)):
            with pytest.raises(SpawnError, match='unresolved'):
                action()
        modem.stop(term_timeout_s=0)
        assert win.api().WaitForSingleObject(witness, 0) == 0
        assert child.retired and modem.pid is None
    finally:
        child = getattr(launched, '_hfhost_child', None)
        if child is not None and child.job is not None:
            terminate(child.job, 1)
            child.stop(0, 5)
        if launched is not None:
            if launched.poll() is None:
                launched.kill()
            launched.wait(5)
        if witness:
            assert win.api().WaitForSingleObject(witness, 5000) == 0
            win._close(witness)


def pin_identity(handle):
    """Pin the kernel object; closed handle slots can be reused by the worker."""
    from tools.windows_contract.harness import kernel, _own_handle_identities
    from ctypes import wintypes as W
    api = kernel()
    pin = W.HANDLE()
    assert api.DuplicateHandle(api.GetCurrentProcess(), handle, api.GetCurrentProcess(),
                               C.byref(pin), 0, False, 2)
    return pin.value, _own_handle_identities()[handle]


def assert_identity_closed(handle, identity):
    from tools.windows_contract.harness import _own_handle_identities
    assert _own_handle_identities().get(handle) != identity


@pytest.mark.parametrize('target', ['thread', 'snapshot'])
def test_resume_handle_close_failure_is_owned_and_retried(tmp_path, monkeypatch, target):
    from hfhost import _winlifecycle as win
    marker, cleanup = tmp_path / 'ready', tmp_path / 'cleanup'
    src = ("import signal,time\nfrom hfmodem.core import winproc\n"
           f"def stop(*args):\n time.sleep(.15)\n open({str(cleanup)!r},'w').write('retired')\n raise SystemExit(0)\n"
           "signal.signal(signal.SIGTERM,stop)\nwinproc.declare_grace(7)\nwinproc.install_channels()\n"
           f"open({str(marker)!r},'w').write('ready')\nwhile True: time.sleep(.02)")
    modem = ModemProcess('close-fault', (sys.executable, '-c', src))
    close, resume_thread = win.api().CloseHandle, win.api().ResumeThread
    handles, pins, resumed, failed = {}, {}, False, False
    create_snapshot, open_thread = win.api().CreateToolhelp32Snapshot, win.api().OpenThread
    def snapshot(*args):
        handles['snapshot'] = create_snapshot(*args)
        pins['snapshot'] = pin_identity(handles['snapshot'])
        return handles['snapshot']
    def thread(*args):
        handles['thread'] = open_thread(*args)
        pins['thread'] = pin_identity(handles['thread'])
        return handles['thread']
    def resume(handle):
        nonlocal resumed
        result = resume_thread(handle)
        ready(marker)
        resumed = True
        return result
    def fault(handle):
        nonlocal failed
        if resumed and handle == handles[target] and not failed:
            failed = True
            C.set_last_error(5)
            return 0
        return close(handle)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(win.api(), 'CreateToolhelp32Snapshot', snapshot)
            patch.setattr(win.api(), 'OpenThread', thread)
            patch.setattr(win.api(), 'ResumeThread', resume)
            patch.setattr(win.api(), 'CloseHandle', fault)
            with pytest.raises(SpawnError):
                modem.start()
        assert failed and modem.pid is None
        assert cleanup.exists(), f'{target} close bypassed cooperative cleanup'
        # Neither launch handle may be leaked even if the first close failed.
        for name, handle in handles.items():
            assert_identity_closed(handle, pins[name][1])
    finally:
        modem.stop(term_timeout_s=0)
        # Close only our retained pins, never a possibly reused handle slot.
        for pin, identity in pins.values():
            win._close(pin)


def test_root_handle_close_failure_can_be_retried(tmp_path, monkeypatch):
    import _winapi
    from hfhost import _winlifecycle as win
    modem = ModemProcess('root-close', (sys.executable, '-c', 'import time;time.sleep(60)'))
    modem.start()
    child = modem._proc._hfhost_child
    root = int(child.proc._handle)
    witness, identity = pin_identity(root)
    close = _winapi.CloseHandle
    close_owner = child.proc._handle.Close
    def denied(handle):
        if int(handle) == root:
            raise OSError(5, 'injected root handle close failure')
        return close(handle)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(child.proc._handle, 'Close', lambda: close_owner(CloseHandle=denied))
            with pytest.raises(OSError, match='root handle close'):
                modem.stop(term_timeout_s=0)
        assert modem.state == 'unresolved' and not child.retired
        assert win.api().WaitForSingleObject(root, 0) == 0
        assert not modem.ensure_running()
        modem.stop(term_timeout_s=0)
        assert child.retired and modem.pid is None
        assert_identity_closed(root, identity)
    finally:
        modem.stop(term_timeout_s=0)
        close(witness)


@pytest.mark.parametrize('name', ['python.exe', 'pythonw.exe', 'python', 'pythonw', 'PYTHON.EXE', 'PYTHONW.EXE'])
@pytest.mark.parametrize('location', ['absolute', 'relative', 'parent', 'child_cwd', 'forward_slash', 'root_relative', 'base'])
def test_relative_venv_retains_actual_interpreter_and_cleanup(tmp_path, monkeypatch, name, location):
    import json
    import venv
    environment = tmp_path / 'space ü venv'
    venv.EnvBuilder(with_pip=False).create(environment)
    parent = tmp_path / 'parent'
    parent.mkdir()
    monkeypatch.chdir(parent if location == 'parent' else tmp_path)
    launch = (str(environment / 'Scripts' / name) if location == 'absolute'
              else os.path.relpath(environment / 'Scripts' / name))
    if location == 'forward_slash':
        launch = launch.replace('\\', '/')
    if location == 'root_relative':
        launch = str(environment / 'Scripts' / name)[2:]
    if location == 'base':
        launch = str(Path(sys._base_executable).parent / name)
    marker, identity = tmp_path / 'cleanup', tmp_path / 'identity'
    src = ("import os,sys,json,signal,time\nfrom hfmodem.core import winproc\n"
           f"def stop(*args):\n time.sleep(.15)\n open({str(marker)!r},'w').write('retired')\n raise SystemExit(0)\n"
           "signal.signal(signal.SIGTERM,stop)\nwinproc.declare_grace(1)\nwinproc.install_channels()\n"
           f"open({str(identity)!r},'w').write(json.dumps([os.getpid(),sys.prefix,os.getcwd()]))\n"
           "while True: time.sleep(.02)")
    cwd = str(parent) if location == 'child_cwd' else None
    p = ModemProcess('relative-venv', (launch, '-c', src), cwd=cwd)
    p.start()
    try:
        pid, prefix, actual_cwd = json.loads(ready(identity))
        root_pid = p.pid
        started = time.monotonic()
        p.stop(term_timeout_s=1)
        elapsed = time.monotonic() - started
        assert marker.exists(), f'cleanup skipped: root={root_pid}, interpreter={pid}, stop={elapsed:.6f}s'
        assert pid == root_pid, 'retained a redirector instead of the channel owner'
        assert Path(prefix) == (Path(sys.base_prefix) if location == 'base' else environment)
        assert Path(actual_cwd) == (parent if cwd or location == 'parent' else tmp_path)
        assert elapsed >= .15
        assert p.last_stop.cooperative and not p.last_stop.forced
        assert not p.last_stop.ptt_confirmed
    finally:
        p.stop(term_timeout_s=.1)


@pytest.mark.parametrize('failure', ['normal', 'resume_cleanup', 'resume_callback', 'log_close', 'interrupt', 'delayed_channel'])
def test_every_resumed_cleanup_allows_cooperative_unkey(tmp_path, monkeypatch, failure):
    from hfhost import _winlifecycle as win
    marker, identity, release = tmp_path / 'cleaned', tmp_path / 'ready', tmp_path / 'release'
    src = ("import os,signal,time\nfrom hfmodem.core import winproc\n"
           f"def stop(*args):\n time.sleep(.15)\n open({str(marker)!r},'w').write('retired')\n raise SystemExit(0)\n"
           "signal.signal(signal.SIGTERM,stop)\n"
           + (f"open({str(identity)!r},'w').write('ready')\n"
              f"while not os.path.exists({str(release)!r}): time.sleep(.005)\n"
              "time.sleep(.15)\n" if failure == 'delayed_channel' else '')
           + "winproc.declare_grace(1)\nwinproc.install_channels()\n"
           + ('' if failure == 'delayed_channel' else f"open({str(identity)!r},'w').write('ready')\n")
           + "while True: time.sleep(.02)")
    callback = None
    if failure == 'resume_callback':
        request = tmp_path / 'stop-request'
        src = ("import os,time\n"
               f"open({str(identity)!r},'w').write('ready')\n"
               f"while not os.path.exists({str(request)!r}): time.sleep(.01)\n"
               f"time.sleep(.15)\nopen({str(marker)!r},'w').write('retired')\n")
        def callback(proc):
            request.write_text('stop')
            return True
    modem = ModemProcess('cleanup', (sys.executable, '-c', src), request_stop=callback)
    children = []
    resume = win.resume
    def resumed(proc):
        children.append(proc._hfhost_child)
        resume(proc)
        ready(identity)
        if failure in ('resume_cleanup', 'resume_callback'):
            raise OSError('post-resume cleanup failed')
    monkeypatch.setattr(win, 'resume', resumed)
    if failure in ('log_close', 'interrupt'):
        log = open(tmp_path / 'log', 'wb')
        class FailingLog:
            def fileno(self):
                return log.fileno()
            def close(self):
                log.close()
                raise (KeyboardInterrupt if failure == 'interrupt' else OSError)('log close failed')
        monkeypatch.setattr(modem, '_open_log', FailingLog)
    try:
        if failure in ('resume_cleanup', 'resume_callback', 'log_close', 'interrupt'):
            with pytest.raises((SpawnError, KeyboardInterrupt)):
                modem.start()
        else:
            modem.start()
            release.touch()
            modem.stop(term_timeout_s=.25 if failure == 'delayed_channel' else 1)
        assert marker.exists(), f'{failure} forced before cooperative cleanup'
        assert children[0].retired
        assert children[0].result.cooperative and not children[0].result.forced
        assert modem.pid is None
    finally:
        release.touch()
        modem.stop(term_timeout_s=.1)
        for child in children:
            child.stop(.1, 5)


@pytest.fixture
def radio_claim(tmp_path, monkeypatch):
    from hfmodem.core import claim
    monkeypatch.setenv('HFMODEM_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('HFMODEM_COEXIST_HARNESS', 'pytest')
    monkeypatch.delenv('RIG_CLAIMED', raising=False)
    descriptor = claim.acquire('test', 'slice-b', devices=claim.Devices())
    admission = claim.inherited(descriptor, launch=True)
    yield descriptor
    admission.failed()
    try:
        os.fstat(descriptor.fd)
    except OSError:
        pass
    else:
        claim.release(descriptor)


def test_claim_launch_uses_lifecycle_worker_and_job(radio_claim, monkeypatch):
    import threading
    from hfhost._lifecycle_worker import worker
    from hfmodem.core import claim, coexist
    threads = []
    event = coexist.event
    def record(name, **kwargs):
        if name == 'launch_created':
            threads.append(threading.current_thread())
        return event(name, **kwargs)
    monkeypatch.setattr(coexist, 'event', record)
    launched = claim.spawn(radio_claim, [sys.executable, '-c', 'import time;time.sleep(60)'], role='python',
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert threads == [worker.thread]
        owner = launched.process._hfhost_child
        assert owner.job and owner.assigned and owner in worker.children
    finally:
        owner = getattr(launched.process, '_hfhost_child', None)
        if owner is not None:
            owner.stop(.1, 5)
        else:
            launched.process.kill()
            launched.process.wait(5)
        launched.child.close()


def test_claim_release_waits_for_output_holding_descendant(radio_claim, tmp_path):
    from hfhost import _winlifecycle as win
    from hfmodem.core import claim
    marker = tmp_path / 'grandchild'
    code = ("import subprocess,sys,time\n"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
            f"open({str(marker)!r},'w').write(str(p.pid))\n"
            "time.sleep(60)\n")
    launched = claim.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    handle = None
    try:
        pid = int(ready(marker))
        handle = win.api().OpenProcess(0x100001, False, pid)
        assert handle
        claim.release(radio_claim)
        assert launched.process.poll() is not None, 'claim was released before root retirement'
        assert win.api().WaitForSingleObject(handle, 0) == 0, 'claim was released before descendant retirement'
        assert launched.process._hfhost_child.retired
    finally:
        if handle:
            import ctypes
            kill = ctypes.WinDLL('kernel32').TerminateProcess
            kill.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            kill(handle, 1)
            win.api().WaitForSingleObject(handle, 5000)
            win.api().CloseHandle(handle)
        owner = getattr(launched.process, '_hfhost_child', None)
        if owner is not None:
            owner.stop(.1, 5)
        elif launched.process.poll() is None:
            launched.process.kill()
            launched.process.wait(5)
        if launched.process.stdout:
            launched.process.stdout.close()
        launched.child.close()


def test_native_launch_uses_worker_and_job(radio_claim, tmp_path, monkeypatch):
    import threading
    from hfhost._lifecycle_worker import worker
    from hfmodem.core import native, coexist
    from hfcapture import stop_native, close_native
    marker = tmp_path / 'cleanup'
    prepared = tmp_path / 'prepared'
    code = ("import sys,time\n"
            f"open({str(prepared)!r},'w').write('ready')\n"
            "assert sys.stdin.readline() == 'q\\n'\n"
            "time.sleep(.2)\n"
            f"open({str(marker)!r},'w').write('down')\n")
    threads = []
    event = coexist.event
    def record(name, **kwargs):
        if name == 'native_spawn':
            threads.append(threading.current_thread())
        return event(name, **kwargs)
    monkeypatch.setattr(coexist, 'event', record)
    child = native.spawn_native([sys.executable, '-c', code], claim_fd=radio_claim)
    try:
        ready(prepared)
        stop_native(child)
        assert marker.read_text() == 'down'
        assert threads == [worker.thread]
        assert child._process._hfhost_child.retired
        assert not child._process._hfhost_child.result.ptt_confirmed
    finally:
        close_native(child)


def test_failed_claim_retirement_preserves_claim_and_blocks_launch(radio_claim, tmp_path, monkeypatch):
    from hfhost import _winlifecycle as win
    from hfmodem.core import claim
    marker = tmp_path / 'ready'
    launched = claim.spawn(radio_claim, [sys.executable, '-c',
        f"open({str(marker)!r},'w').write('ready');import time;time.sleep(60)"], role='python',
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ready(marker)
    before = radio_claim.pread()
    owner = getattr(launched.process, '_hfhost_child', None)
    try:
        def denied(*args):
            raise PermissionError('injected Job retirement denial')
        with monkeypatch.context() as patch:
            # Failure after the cooperative phase must not truncate the claim.
            patch.setattr(win.WindowsChild, 'stop', denied)
            with pytest.raises(BaseExceptionGroup, match='retirement unresolved'):
                claim.release(radio_claim)
        assert radio_claim.pread() == before
        with pytest.raises(claim.ClaimError, match='deliberately stopped'):
            claim.spawn(radio_claim, [sys.executable, '-c', 'raise SystemExit(0)'], role='python')
    finally:
        if owner is not None:
            owner.stop(.1, 5)
        elif launched.process.poll() is None:
            launched.process.kill()
            launched.process.wait(5)
        launched.child.close()


def test_release_queued_during_claim_handoff_prevents_resume(radio_claim, tmp_path, monkeypatch):
    import threading
    from hfhost._lifecycle_worker import worker
    from hfmodem.core import claim, winproc
    marker = tmp_path / 'must-not-run'
    entered, release = threading.Event(), threading.Event()
    failures = []
    launches = []
    checkpoint = winproc._inspect_checkpoint
    def paused(name):
        if name == 'launch_after_resuming':
            entered.set()
            assert release.wait(5)
        return checkpoint(name)
    monkeypatch.setattr(winproc, '_inspect_checkpoint', paused)
    def launch():
        try:
            launches.append(claim.spawn(radio_claim, [sys.executable, '-c',
                f"open({str(marker)!r},'w').write('ran')"], role='python',
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        except BaseException as exc:
            failures.append(exc)
    thread = threading.Thread(target=launch)
    thread.start()
    try:
        assert entered.wait(5)
        retirement = worker.submit(claim.release, radio_claim)
        release.set()
        thread.join(5)
        retirement.result(5)
        assert not thread.is_alive()
        assert failures and 'cancelled' in str(failures[0])
        assert not launches
        assert not marker.exists()
    finally:
        release.set()
        thread.join(5)
        for launched in launches:
            launched.process.wait(5)
            launched.child.close()


def test_native_long_lived_listener_is_owned_until_stop(radio_claim, tmp_path, monkeypatch):
    import socket
    from hfmodem.core import native
    from hfcapture import stop_native, close_native
    marker = tmp_path / 'retired'
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    code = ("import socket,sys,threading\n"
            "s=socket.socket();s.bind(('127.0.0.1',int(sys.argv[1])));s.listen()\n"
            "def serve():\n"
            " while True:\n"
            "  c,_=s.accept()\n"
            "  with c:\n"
            "   c.recv(4096);c.sendall(b'ptt_type=None\\n')\n"
            "threading.Thread(target=serve,daemon=True).start()\n"
            "assert sys.stdin.readline() == 'q\\n'\n"
            f"open({str(marker)!r},'w').write('down')\n")
    monkeypatch.setattr(native, '_observation', lambda argv, device:
                        native._Observation((), None, False, ('127.0.0.1', port)))
    child = native.spawn_native([sys.executable, '-c', code, str(port)], claim_fd=radio_claim,
                                long_lived=True)
    try:
        assert child._process is not None, 'long-lived helper escaped its lifecycle owner'
        assert child._process._hfhost_child.job
        stop_native(child)
        assert marker.read_text() == 'down'
        assert child._process._hfhost_child.retired
    finally:
        close_native(child)


def test_claim_interrupt_keeps_cooperative_interrupt_route(radio_claim, tmp_path):
    from hfmodem.core import claim
    from consolelib import claim as console
    marker, started = tmp_path / 'cleanup', tmp_path / 'ready'
    code = ("import signal,time\nfrom hfmodem.core import winproc\n"
            "def end(value):\n"
            f" open({str(marker)!r},'w').write(value)\n"
            " raise SystemExit(0)\n"
            "signal.signal(signal.SIGINT,lambda *a:end('interrupt'))\n"
            "signal.signal(signal.SIGTERM,lambda *a:end('terminate'))\n"
            "winproc.install_channels()\n"
            f"open({str(started)!r},'w').write('ready')\n"
            "while True: time.sleep(.01)\n")
    launched = claim.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    process = console.remember(launched.process, entry=launched.child)
    try:
        ready(started)
        assert console.end_child(process, interrupt=True)
        assert marker.read_text() == 'interrupt'
        assert process._hfhost_child.retired
    finally:
        console.end_child(process)
        launched.child.close()


def test_claim_parent_crash_retires_descendant_tree(tmp_path):
    from hfhost import _winlifecycle as win
    marker, crash = tmp_path / 'descendant', tmp_path / 'crash'
    grandchild = "import time;time.sleep(60)"
    child = ("import subprocess,sys,time\n"
             f"p=subprocess.Popen([sys.executable,'-c',{grandchild!r}])\n"
             f"open({str(marker)!r},'w').write(str(p.pid))\n"
             "time.sleep(60)\n")
    parent = ("import os,sys,time\nfrom pathlib import Path\n"
              "from hfmodem.core import claim\n"
              "d=claim.acquire('test','crash',devices=claim.Devices())\n"
              "a=claim.inherited(d,launch=True)\n"
              f"p=claim.spawn(a,[sys.executable,'-c',{child!r}],role='python')\n"
              f"while not Path({str(crash)!r}).exists():time.sleep(.01)\n"
              "os._exit(17)\n")
    process = subprocess.Popen([sys.executable, '-c', parent],
        env=dict(os.environ, HFMODEM_STATE_DIR=str(tmp_path / 'state'), HFMODEM_COEXIST_HARNESS='pytest'),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    handle = None
    try:
        pid = int(ready(marker))
        handle = win.api().OpenProcess(0x100001, False, pid)
        assert handle
        crash.touch()
        assert process.wait(5) == 17
        assert win.api().WaitForSingleObject(handle, 5000) == 0, 'claim launcher crash left a descendant alive'
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(5)
        if handle:
            import ctypes
            terminate = ctypes.WinDLL('kernel32').TerminateProcess
            terminate.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            terminate(handle, 1)
            win.api().WaitForSingleObject(handle, 5000)
            win.api().CloseHandle(handle)


def test_native_force_retires_output_holding_descendant(radio_claim, tmp_path):
    from hfhost import _winlifecycle as win
    from hfmodem.core import native
    from hfcapture import close_native
    marker = tmp_path / 'grandchild'
    code = ("import subprocess,sys,time\n"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
            f"open({str(marker)!r},'w').write(str(p.pid))\n"
            "time.sleep(60)\n")
    child = native.spawn_native([sys.executable, '-c', code], claim_fd=radio_claim)
    handle = None
    try:
        handle = win.api().OpenProcess(0x100000, False, int(ready(marker)))
        assert handle
        child.kill()
        assert child.wait_gone(5)
        assert win.api().WaitForSingleObject(handle, 5000) == 0
        assert child._process._hfhost_child.retired
    finally:
        close_native(child)
        if handle:
            win.api().CloseHandle(handle)


def test_claim_worker_retirement_keeps_child_declared_grace(radio_claim, tmp_path):
    from hfmodem.core import claim
    marker, started = tmp_path / 'cleanup', tmp_path / 'ready'
    code = ("import signal,time\nfrom hfmodem.core import winproc\n"
            "def end(*a):\n time.sleep(.5)\n"
            f" open({str(marker)!r},'w').write('down')\n"
            " raise SystemExit(0)\n"
            "signal.signal(signal.SIGTERM,end)\nwinproc.declare_grace(1)\nwinproc.install_channels()\n"
            f"open({str(started)!r},'w').write('ready')\n"
            "while True: time.sleep(.01)\n")
    launched = claim.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ready(started)
        # Shutdown and rollback enter through the worker's Child directly.
        result = launched.process._hfhost_child.stop(.1, 5)
        assert marker.read_text() == 'down'
        assert result.cooperative and not result.forced
    finally:
        launched.process._hfhost_child.stop(.1, 5)
        launched.child.close()


def test_completed_nested_claim_children_retire_with_outer_owner(radio_claim, tmp_path):
    from hfmodem.core import claim
    marker = tmp_path / 'nested-retired'
    code = ("import subprocess,sys\nfrom hfmodem.core import claim\n"
            "d=claim.received(launch=True)\n"
            "for i in range(8):\n"
            " p=claim.spawn(d,[sys.executable,'-c','pass'],role='python',"
            "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
            " assert p.process.wait(5)==0\n"
            " p.process._hfhost_child.stop(0,5)\n"
            " assert p.process._hfhost_child.retired\n"
            " p.child.close()\n"
            "d.failed()\n"
            f"open({str(marker)!r},'w').write('all nested owners retired')\n")
    launched = claim.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        output, _ = launched.process.communicate(timeout=20)
        assert launched.process.returncode == 0, output
        assert marker.read_text() == 'all nested owners retired'
        claim.release(radio_claim)
        assert launched.process._hfhost_child.retired
    finally:
        launched.child.close()


@pytest.mark.parametrize('updated_after_delivery', [False, True])
def test_console_honors_late_45_second_declaration(radio_claim, tmp_path, monkeypatch, updated_after_delivery):
    from hfhost._winlifecycle import request_stop
    from consolelib import claim as console
    marker, started, stopping = [tmp_path / name for name in ('cleanup', 'ready', 'stopping')]
    code = ("import os,signal,time\nfrom hfmodem.core import winproc\n"
            "def end(*a):\n"
            + (" winproc.declare_grace(45)\n" if updated_after_delivery else "") +
            " time.sleep(15)\n"
            f" open({str(marker)!r},'w').write('down')\n"
            " raise SystemExit(0)\n"
            "signal.signal(signal.SIGTERM,end)\nsignal.signal(signal.SIGINT,end)\n"
            + ("winproc.declare_grace(1)\nwinproc.install_channels()\n" if updated_after_delivery else "") +
            f"open({str(started)!r},'w').write('ready')\n"
            f"while not os.path.exists({str(stopping)!r}): time.sleep(.01)\n"
            + ("" if updated_after_delivery else "winproc.declare_grace(45)\nwinproc.install_channels()\n") +
            "while True: time.sleep(.01)\n")
    process = console.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    owner = process._hfhost_child
    request = owner.request or request_stop
    def begin(proc):
        stopping.touch()
        return request(proc)
    try:
        ready(started)
        monkeypatch.setattr(owner, 'request', begin)
        # Interrupt delivery exercises an updated declaration without arming
        # the child's independent, deliberately non-extendable stop deadman.
        assert console.end_child(process, interrupt=updated_after_delivery)
        assert marker.read_text() == 'down'
        assert owner.retired and owner.result.cooperative and not owner.result.forced
    finally:
        owner.stop(.1, 5)


def test_console_registration_and_exit_publication_use_worker(radio_claim, monkeypatch):
    import threading
    from hfhost._lifecycle_worker import worker
    from hfmodem.core import winproc
    from consolelib import claim as console
    threads = []
    child_type = console.NativeChild
    class ObservedChild(child_type):
        def __post_init__(self):
            threads.append(threading.current_thread())
            super().__post_init__()
    monkeypatch.setattr(console, 'NativeChild', ObservedChild)
    process = console.spawn(radio_claim, [sys.executable, '-c', 'import time;time.sleep(60)'], role='python',
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    update = winproc.advance_launch
    def advanced(entry, phase, **fields):
        if phase == 'exited':
            threads.append(threading.current_thread())
        return update(entry, phase, **fields)
    monkeypatch.setattr(winproc, 'advance_launch', advanced)
    try:
        console.end_child(process)
        assert threads and all(thread is worker.thread for thread in threads)
    finally:
        console.end_child(process)


def test_native_wait_publishes_exit_on_worker(radio_claim, monkeypatch):
    import threading
    from hfhost._lifecycle_worker import worker
    from hfmodem.core import native, winproc
    from hfcapture import close_native
    child = native.spawn_native([sys.executable, '-c',
        "import sys; print('ready',flush=True);sys.stdin.buffer.read(1)"], claim_fd=radio_claim)
    threads = []
    update = winproc._update_launch
    def updated(entry, phase, **fields):
        if phase == 'exited':
            threads.append(threading.current_thread())
        return update(entry, phase, **fields)
    monkeypatch.setattr(winproc, '_update_launch', updated)
    try:
        assert child.stdout.readline().strip() == b'ready'
        assert child._process.communicate(b'x', timeout=5) == (b'', b'')
        assert threads == [worker.thread]
    finally:
        close_native(child)


def test_launcher_rigctld_surrogate_round_trip_and_retirement(radio_claim, tmp_path, monkeypatch):
    import socket
    from consolelib import launch
    source = tmp_path / 'Rigctld.cs'
    binary = tmp_path / 'rigctld.exe'
    marker = tmp_path / 'retired'
    source.write_text(r'''
using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
class Fixture {
  static volatile bool running = true;
  static int Main(string[] args) {
    if (args.Length != 9 || string.Join(" ", args, 0, 8) !=
        "-P NONE -m 1 --set-conf=ptt_type=None -T 127.0.0.1 -t") return 17;
    var listener = new TcpListener(IPAddress.Loopback, int.Parse(args[8]));
    listener.Start();
    var server = new Thread(() => {
      while (running) {
        try {
          using (var client = listener.AcceptTcpClient())
          using (var reader = new StreamReader(client.GetStream()))
          using (var writer = new StreamWriter(client.GetStream())) {
            writer.AutoFlush = true;
            if (reader.ReadLine() != "\\get_conf ptt_type") throw new Exception("unexpected request");
            writer.WriteLine("ptt_type=None");
          }
        } catch (SocketException) { if (running) throw; }
      }
    });
    server.IsBackground = true;
    server.Start();
    if (Console.ReadLine() != "q") return 18;
    running = false;
    listener.Stop();
    server.Join();
    File.WriteAllText(Environment.GetEnvironmentVariable("HFMODEM_TEST_RETIRE_MARKER"), "down");
    return 0;
  }
}
''')
    compiler = Path(os.environ['WINDIR']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    assert compiler.is_file(), 'native surrogate requires the installed .NET Framework C# compiler'
    subprocess.run([str(compiler), '/nologo', '/target:exe', '/out:' + str(binary), str(source)],
                   check=True, capture_output=True, timeout=30)
    monkeypatch.setenv('HFMODEM_TEST_RETIRE_MARKER', str(marker))
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    monkeypatch.setattr(launch.Launcher, 'cat_keying', property(lambda self: False))
    monkeypatch.setattr(launch.Launcher, 'rigctld_port', property(lambda self: port))
    monkeypatch.setattr(launch.hamlib, 'rigctld_path', lambda: str(binary))
    launcher = launch.Launcher.__new__(launch.Launcher)
    launcher.daemon = None
    launcher.daemon_readers = []
    launcher.descriptor = radio_claim
    launcher.require_cat_unkey = lambda: None
    launcher.stop_daemons = lambda: None
    try:
        launcher.start_daemon(dummy=True)
        child = launcher.daemon
        assert child._process is not None and child._process._hfhost_child.job
        assert launcher.tcp('\\get_conf ptt_type\nq\n').strip() == 'ptt_type=None'
        launcher.close_daemon()
        assert marker.read_text() == 'down'
        assert child._process._hfhost_child.retired
        with pytest.raises(launch.Failure, match='deliberately stopped'):
            launcher.start_daemon(dummy=True)
    finally:
        launcher.close_daemon()


def test_claim_retirement_closes_undelivered_launch_pin(radio_claim):
    from hfhost._lifecycle_worker import worker
    from hfmodem.core import claim
    request = worker.submit(claim.spawn, radio_claim, [sys.executable, '-c', 'raise SystemExit(0)'],
                            role='python', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert request.done.wait(5)
    claim.release(radio_claim)
    launched = request.result()
    try:
        assert launched.process._hfhost_child.retired
        assert launched.child.handle is None, 'abandoned launch result retained a process handle'
    finally:
        launched.child.close()


def test_native_release_during_observation_cancels_acknowledgement(radio_claim, tmp_path, monkeypatch):
    import threading
    from hfhost._lifecycle_worker import worker
    from hfmodem.core import claim, native
    entered, resume = threading.Event(), threading.Event()
    marker = tmp_path / 'ready'
    def observe(child, config, cancelled):
        ready(marker)
        entered.set()
        assert resume.wait(5)
    monkeypatch.setattr(native, '_observe_windows', observe)
    monkeypatch.setattr(native, '_observation', lambda argv, device:
                        native._Observation((), None, False, ('127.0.0.1', 1)))
    results, failures = [], []
    code = ("import signal,sys,time\nfrom hfmodem.core import winproc\n"
            "signal.signal(signal.SIGTERM,lambda *a:sys.exit(0))\n"
            "winproc.install_channels()\n"
            f"open({str(marker)!r},'w').write('ready')\n"
            "while True:time.sleep(.01)\n")
    def start():
        try:
            results.append(native.spawn_native([sys.executable, '-c', code], claim_fd=radio_claim,
                                                long_lived=True))
        except BaseException as exc:
            failures.append(exc)
    thread = threading.Thread(target=start)
    thread.start()
    try:
        assert entered.wait(5)
        retirement = worker.submit(claim.release, radio_claim)
        resume.set()
        thread.join(5)
        retirement.result(5)
        assert not thread.is_alive()
        assert failures and isinstance(failures[0], native.NativeSpawnError)
        assert 'cancelled' in str(failures[0])
        assert not results, 'a pending release was acknowledged as a successful native launch'
    finally:
        resume.set()
        thread.join(5)
        from hfcapture import close_native
        for child in results:
            close_native(child)


def test_owned_background_does_not_create_untracked_console_helper(radio_claim):
    from hfmodem.core import claim, winproc
    launched = claim.spawn(radio_claim, [sys.executable, '-c',
        "import time;print('ready',flush=True);time.sleep(60)"], role='supervisor',
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    owner = launched.process._hfhost_child
    try:
        assert launched.process.stdout.readline().strip() == b'ready'
        members = owner.members()
        images = []
        for pid in members:
            entry = winproc.open(pid)
            assert entry is not None
            with entry:
                images.append((pid, entry.image))
        assert members == [launched.process.pid], images
    finally:
        owner.stop(.1, 5)
        launched.process.stdout.close()
        launched.child.close()


@pytest.mark.parametrize('route', ['stop', 'worker', 'rollback'])
def test_unresolved_individual_owner_blocks_claim_launch(radio_claim, tmp_path, monkeypatch, route):
    from hfhost import _winlifecycle as win
    from hfhost.lifecycle import LaunchUnresolved
    from hfmodem.core import claim, winownership, winproc
    owners = []
    def launch():
        launched = claim.spawn(radio_claim, [sys.executable, '-c', 'import time;time.sleep(60)'],
                               role='python', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        owners.append(launched.process._hfhost_child)
        return launched
    def denied(*args):
        raise PermissionError('injected force denial')
    def fail_prepare(name):
        if name == 'launch_after_resuming':
            raise RuntimeError('injected launch failure')
    try:
        if route != 'rollback':
            owner = launch().process._hfhost_child
        with monkeypatch.context() as patch:
            patch.setattr(win.api(), 'TerminateJobObject', denied)
            if route == 'rollback':
                patch.setattr(winproc, '_inspect_checkpoint', fail_prepare)
                with pytest.raises(LaunchUnresolved) as failure:
                    launch()
                owner = failure.value.child
                owners.append(owner)
            elif route == 'worker':
                with pytest.raises(RuntimeError, match='injected force denial'):
                    owner.stop(0, 5)
            else:
                with pytest.raises(RuntimeError, match='injected force denial'):
                    winownership.stop(owner.proc, 0, force=True)
        assert not owner.retired
        assert owner.proc.poll() is None
        assert winownership._identity(radio_claim)[0] not in winownership._stopped
        with pytest.raises(claim.ClaimError, match='unresolved'):
            launch()
        winownership.stop(owner.proc, 0, force=True)
        assert owner.retired
        replacement = launch().process._hfhost_child
        assert replacement.proc.poll() is None
    finally:
        for owner in owners:
            winownership.stop(owner.proc, 0, force=True)


@pytest.mark.parametrize('fault', ['grace', 'record'])
@pytest.mark.parametrize('route', ['stop', 'interrupt', 'worker', 'release'])
def test_bad_stop_record_still_requests_cleanup_and_forces_job(radio_claim, tmp_path, monkeypatch, fault, route):
    from hfhost import _winlifecycle as win
    from hfmodem.core import claim, winownership, winproc
    marker, started = tmp_path / 'cleanup-requested', tmp_path / 'ready'
    code = ("import signal,time\nfrom hfmodem.core import winproc\n"
            "def end(*args):\n"
            f" open({str(marker)!r},'w').write('requested')\n"
            "signal.signal(signal.SIGTERM,end)\nsignal.signal(signal.SIGINT,end)\n"
            "winproc.declare_grace(45)\nwinproc.install_channels()\n"
            f"open({str(started)!r},'w').write('ready')\n"
            "while True: time.sleep(.01)\n")
    launched = claim.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    owner = launched.process._hfhost_child
    before = radio_claim.pread()
    forced = []
    terminate = win.api().TerminateJobObject
    def force(job, code):
        forced.append(job)
        return terminate(job, code)
    def damaged(*args, **kwargs):
        raise OSError('injected unreadable stop record')
    try:
        ready(started)
        with monkeypatch.context() as patch:
            patch.setattr(winproc, '_target_grace' if fault == 'grace' else 'read_launch', damaged)
            patch.setattr(win.api(), 'TerminateJobObject', force)
            with pytest.raises((RuntimeError, OSError, BaseExceptionGroup)) as failure:
                if route == 'release':
                    claim.release(radio_claim)
                elif route == 'worker':
                    owner.stop(.05, 5)
                else:
                    winownership.stop(launched.process, .05, interrupt=route == 'interrupt')
            import traceback
            assert 'injected unreadable stop record' in ''.join(traceback.format_exception(failure.value))
            assert marker.exists(), 'record failure prevented cooperative cleanup request'
            assert launched.process.poll() is not None, 'record failure prevented Job termination'
            assert forced == [owner.job], 'Job force rung was not attempted'
            assert not owner.retired, 'record error must remain an unresolved outcome'
            assert radio_claim.pread() == before
            # The record is still unreadable. Nothing is alive, so the same
            # route retries without consulting it.
            if route == 'release':
                claim.release(radio_claim)
            elif route == 'worker':
                owner.stop(.05, 5)
            else:
                winownership.stop(launched.process, .05, interrupt=route == 'interrupt')
            assert owner.retired
    finally:
        winownership.stop(launched.process, 0, force=True)
        launched.child.close()


@pytest.mark.parametrize('fault', ['publish', 'read'])
@pytest.mark.parametrize('route', ['terminate', 'kill', 'close_native', 'end_child',
                                   'liveness', 'release', 'worker'])
def test_unpublishable_exit_record_cannot_spare_descendants(radio_claim, tmp_path, monkeypatch, route, fault):
    from hfhost import _winlifecycle as win
    from hfmodem.core import claim, native, winownership, winproc
    from consolelib import claim as console
    from hfcapture import close_native
    marker = tmp_path / 'descendant'
    code = ("import subprocess,sys\n"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],"
            "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
            f"open({str(marker)!r},'w').write(str(p.pid))\n")
    child = native.spawn_native([sys.executable, '-c', code], claim_fd=radio_claim)
    owner = child._process._hfhost_child
    descendant = None
    def damaged(*args, **kwargs):
        raise OSError('injected unpublishable exit record')
    try:
        descendant = win.api().OpenProcess(0x100000, False, int(ready(marker)))
        assert descendant
        # The raw handle observes the root's exit without publishing it.
        assert win.api().WaitForSingleObject(int(child._process._handle), 5000) == 0
        assert win.api().WaitForSingleObject(descendant, 0) == 258
        with monkeypatch.context() as patch:
            patch.setattr(winproc, '_update_launch' if fault == 'publish' else 'read_launch', damaged)
            if route == 'release':
                claim.release(radio_claim)
            elif route == 'worker':
                owner.stop(.1, 5)
            else:
                if route == 'liveness':
                    assert not child.alive() and child.wait_gone(0)
                    assert win.api().WaitForSingleObject(descendant, 0) == 258
                stop = dict(terminate=child.terminate, kill=child.kill, liveness=child.kill,
                            close_native=lambda: close_native(child),
                            end_child=lambda: console.end_child(child))[route]
                with pytest.raises(OSError, match='injected unpublishable exit record'):
                    stop()
            assert win.api().WaitForSingleObject(descendant, 5000) == 0, \
                'exit record failure spared a Job descendant'
            assert owner.retired
        assert child.terminate()
    finally:
        winownership.stop(child._process, 0, force=True)
        for stream in (child.stdin, child.stdout, child.stderr):
            stream.close()
        if descendant:
            win.api().CloseHandle(descendant)


def test_unobservable_root_is_forced_and_blocks_its_claim(radio_claim, tmp_path, monkeypatch):
    from hfhost import _winlifecycle as win
    from hfmodem.core import claim
    marker = tmp_path / 'descendant'
    code = ("import subprocess,sys,time\n"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],"
            "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
            f"open({str(marker)!r},'w').write(str(p.pid))\n"
            "time.sleep(60)\n")
    launched = claim.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    owner = launched.process._hfhost_child
    descendant = None
    def unobservable():
        raise OSError('injected poll failure')
    try:
        descendant = win.api().OpenProcess(0x100000, False, int(ready(marker)))
        assert descendant
        with monkeypatch.context() as patch:
            patch.setattr(launched.process, 'poll', unobservable)
            with pytest.raises(RuntimeError, match='injected poll failure'):
                owner.stop(.1, 5)
        assert win.api().WaitForSingleObject(int(launched.process._handle), 0) == 0
        assert win.api().WaitForSingleObject(descendant, 5000) == 0
        assert not owner.retired
        with pytest.raises(claim.ClaimError, match='unresolved'):
            claim.spawn(radio_claim, [sys.executable, '-c', 'pass'], role='python')
        owner.stop(.1, 5)
        assert owner.retired
    finally:
        owner.stop(0, 5)
        launched.child.close()
        if descendant:
            win.api().CloseHandle(descendant)


def test_native_launch_is_admitted_after_subprocess_popen_is_replaced(radio_claim, monkeypatch):
    from hfmodem.core import native
    from hfcapture import close_native
    class LastPopen(subprocess.Popen):
        pass
    monkeypatch.setattr(subprocess, 'Popen', LastPopen)
    child = native.spawn_native([sys.executable, '-c', 'pass'], claim_fd=radio_claim)
    try:
        assert child._process._hfhost_child.assigned
    finally:
        close_native(child)


@pytest.mark.parametrize('check', ['unreadable', 'protected'])
def test_console_cleanup_check_cannot_spare_an_unidentified_child(radio_claim, tmp_path, monkeypatch, check):
    from consolelib import claim as console
    started = tmp_path / 'ready'
    code = ("import time\nfrom hfmodem.core import winproc\nwinproc.install_channels()\n"
            f"open({str(started)!r},'w').write('ready')\n"
            "while True: time.sleep(.01)\n")
    process = console.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    owner = process._hfhost_child
    def cleanup_tree(pid, **kwargs):
        if check == 'unreadable':
            raise OSError('injected unreadable cleanup record')
        return True
    try:
        ready(started)
        with monkeypatch.context() as patch:
            patch.setattr(console, 'cleanup_tree', cleanup_tree)
            if check == 'protected':
                # A positively identified cleanup owner is still spared.
                assert console.end_child(process) is False
                assert process.poll() is None and not owner.retirement_started
            else:
                with pytest.raises(OSError, match='injected unreadable cleanup record'):
                    console.end_child(process)
                assert owner.retired
    finally:
        owner.stop(.1, 5)


def test_unowned_native_stop_terminates_with_unreadable_declaration(tmp_path, monkeypatch):
    from hfmodem.core import native, winclaim, winproc
    started = tmp_path / 'ready'
    code = ("import signal,time\nfrom hfmodem.core import winproc\n"
            "signal.signal(signal.SIGTERM,signal.SIG_IGN)\nwinproc.declare_grace(45)\nwinproc.install_channels()\n"
            f"open({str(started)!r},'w').write('ready')\n"
            "while True: time.sleep(.01)\n")
    # The venv redirector would own the pid while its child owned the channel.
    command, environment = winproc.python_command(['-c', code])
    process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ready(started)
        identity, _ = winclaim.process_info(process.pid, handle=int(process._handle))
        child = native.NativeChild(process.pid, identity, None, None, None, process)
        def damaged(entry):
            raise OSError('injected unreadable stop declaration')
        begun = time.monotonic()
        with monkeypatch.context() as patch:
            patch.setattr(winproc, '_target_grace', damaged)
            with pytest.raises(OSError, match='injected unreadable stop declaration'):
                child._stop(1)
        assert process.poll() is not None, 'unreadable declaration spared the process'
        assert time.monotonic() - begun >= 7, 'terminated ahead of the unkey allowance'
    finally:
        process.kill()
        process.wait(5)


# Every call a Windows stop or release route can make, by route. The inventory
# test below fails when a route reaches a site this table does not list for it.
STOP_SITES = {
    'process poll': lambda m, c: (c.process, 'poll'),
    'process wait': lambda m, c: (c.process, 'wait'),
    'declared grace': lambda m, c: (m.winproc, '_target_grace'),
    'launch record read': lambda m, c: (m.winproc, 'read_launch'),
    'launch record write': lambda m, c: (m.winproc, '_update_launch'),
    'stop request': lambda m, c: (m.winproc, 'request_stop'),
    'channel notify': lambda m, c: (m.winproc, 'notify'),
    'delivered notify': lambda m, c: (m.winproc, 'notify'),
    'lifecycle request': lambda m, c: (m.win, 'request_stop'),
    'job inventory': lambda m, c: (m.win.WindowsChild, 'pin_members'),
    'job members': lambda m, c: (m.win.WindowsChild, 'members'),
    'identity observer': lambda m, c: (m.win.WindowsChild, 'finish_tracking'),
    'job accounting': lambda m, c: (m.win.WindowsChild, 'confirm_accounting'),
    'handle close': lambda m, c: (m.win.WindowsChild, 'close_retired_handles'),
    'retirement log': lambda m, c: (m.win._LOG, 'info'),
    'owner registry': lambda m, c: (m.winownership, '_forget_retired'),
    'claim identity': lambda m, c: (m.winownership, '_identity'),
    # `owned` was the lookup before stop_scopes existed; naming it lets this
    # site be replayed against the product files that had it.
    'owner contact': lambda m, c: (m.winownership, 'stop_scopes' if hasattr(m.winownership, 'stop_scopes')
                                   else 'owned'),
    'abandoned owner contact': lambda m, c: (m.winownership, 'stop_scopes'),
    'scope lookup': lambda m, c: (m.winownership, 'scope'),
    'claim file release': lambda m, c: (m.claim, '_release'),
    'cleanup record': lambda m, c: (m.console, 'cleanup_tree'),
    'pinned wait': lambda m, c: (m.winproc, '_wait'),
    'console exit record': lambda m, c: (m.console, 'record_exit'),
    'tree inventory': lambda m, c: (m.console.WindowsTree, 'targets'),
    'journal': lambda m, c: (m.coexist, 'event'),
    'checkpoint': lambda m, c: (m.winproc, '_inspect_checkpoint'),
}
_LADDER = ('handle close', 'identity observer', 'job accounting', 'job inventory', 'job members', 'process poll', 'process wait', 'retirement log')
# This site fails only after the real call has run: the event is already set.
AFTER_DELIVERY = {'delivered notify'}
# This one queues the real operation on the lifecycle worker, then fails the
# caller as an interrupted or timed-out wait would.
ABANDONED = {'abandoned owner contact'}


def _down(m, c, wait=lambda stoppers, timeout: time.sleep(min(timeout, .05))):
    """`hfmodem down`'s flow over the fixture's processes, on a backend that names no device."""
    from types import SimpleNamespace
    from hfmodem.core import down
    entries = [child._win_entry for child in c.children]
    # The inventory observes through the kernel directly, so a fault injected
    # into the stoppers' own observation cannot hide a target from it.
    running = lambda entry: m.win.api().WaitForSingleObject(entry.handle, 0) != 0
    backend = SimpleNamespace(
        issue=lambda: None, wait=wait,
        inventory=lambda deadline: down.Inventory([entry for entry in entries if running(entry)]),
        stop=lambda entry: m.winproc.Stopper(entry, reap_grace=.3))
    return down.Flow(None, backend).settle()


STOP_ROUTES = {
    'worker_stop': ('console', lambda m, c: c.owner.stop(.3, 5),
        ('declared grace', 'launch record read', 'lifecycle request', *_LADDER)),
    'claim_stop': ('console', lambda m, c: m.winownership.stop(c.process, .3),
        ('declared grace', 'launch record read', 'lifecycle request', 'owner registry', *_LADDER)),
    'claim_interrupt': ('console', lambda m, c: m.winownership.stop(c.process, .3, interrupt=True),
        ('channel notify', 'delivered notify', 'declared grace', 'launch record read', 'owner registry', *_LADDER)),
    'claim_force': ('console', lambda m, c: m.winownership.stop(c.process, 0, force=True),
        ('lifecycle request', 'owner registry', *_LADDER)),
    'claim_release': ('console', lambda m, c: m.claim.release(c.claim),
        ('claim file release', 'claim identity', 'declared grace', 'journal', 'launch record read',
         'lifecycle request', 'owner registry', *_LADDER)),
    'console_end_child': ('console', lambda m, c: m.console.end_child(c.process),
        ('cleanup record', 'console exit record', 'declared grace', 'launch record read',
         'launch record write', 'lifecycle request', 'owner registry', 'pinned wait', 'owner contact', 'abandoned owner contact', *_LADDER)),
    'console_interrupt': ('console', lambda m, c: m.console.end_child(c.process, interrupt=True),
        ('channel notify', 'delivered notify', 'cleanup record', 'console exit record', 'declared grace', 'launch record read',
         'launch record write', 'owner registry', 'pinned wait', 'owner contact', 'abandoned owner contact', *_LADDER)),
    'console_end_children': ('console', lambda m, c: m.console.end_children(),
        ('cleanup record', 'console exit record', 'declared grace', 'launch record read',
         'launch record write', 'lifecycle request', 'owner registry', 'pinned wait', 'tree inventory', 'owner contact', 'abandoned owner contact', 'scope lookup', *_LADDER)),
    'native_terminate': ('native', lambda m, c: c.child.terminate(),
        ('channel notify', 'delivered notify', 'declared grace', 'launch record read', 'launch record write', 'owner registry', *_LADDER)),
    'native_kill': ('native', lambda m, c: c.child.kill(),
        ('channel notify', 'delivered notify', 'launch record read', 'launch record write', 'owner registry', *_LADDER)),
    'native_close': ('native', lambda m, c: m.hfcapture.close_native(c.child),
        ('channel notify', 'delivered notify', 'declared grace', 'launch record read', 'launch record write', 'owner registry', *_LADDER)),
    'unowned_stop': ('unowned', lambda m, c: c.child.terminate(),
        ('channel notify', 'delivered notify', 'checkpoint', 'declared grace', 'journal', 'launch record read', 'pinned wait', 'stop request')),
    'unowned_kill': ('unowned', lambda m, c: c.child.kill(),
        ('pinned wait',)),
    'unowned_end_child': ('unowned', lambda m, c: m.console.end_child(c.child),
        ('channel notify', 'delivered notify', 'checkpoint', 'cleanup record', 'console exit record', 'declared grace', 'journal',
         'launch record read', 'pinned wait', 'process poll', 'stop request')),
    'console_child_interrupt': ('console', lambda m, c: c.child.interrupt(),
        ('channel notify', 'delivered notify')),
    'native_interrupt': ('native', lambda m, c: c.child.interrupt(),
        ('channel notify', 'delivered notify')),
    'unowned_interrupt': ('unowned', lambda m, c: c.child.interrupt(),
        ('channel notify', 'delivered notify')),
    'end_group': ('console', lambda m, c: m.console.end_group(c.process),
        ('cleanup record', 'declared grace', 'launch record read', 'lifecycle request', 'owner registry',
         'pinned wait', 'tree inventory', 'owner contact', 'abandoned owner contact', 'scope lookup', *_LADDER)),
    'registered_end_children': ('console', lambda m, c: m.console.end_children(),
        ('cleanup record', 'declared grace', 'launch record read', 'lifecycle request', 'owner registry',
         'pinned wait', 'tree inventory', 'owner contact', 'abandoned owner contact', 'scope lookup', *_LADDER)),
    'down': ('unowned', _down,
        ('channel notify', 'delivered notify', 'declared grace', 'launch record read', 'pinned wait', 'stop request')),
    'channelless_stop': ('bare', lambda m, c: c.child.terminate(),
        ('channel notify', 'delivered notify', 'journal', 'pinned wait', 'stop request')),
    'channelless_interrupt': ('bare', lambda m, c: c.child.interrupt(),
        ('channel notify', 'delivered notify', 'journal', 'pinned wait', 'stop request')),
    'stopper': ('unowned', lambda m, c: m.winproc.Stopper(c.child._win_entry, reap_grace=.3).wait(),
        ('channel notify', 'delivered notify', 'declared grace', 'launch record read', 'pinned wait', 'stop request')),
}


# An interrupt is a request: with nothing failing, the child is still running after it.
REQUEST_ONLY = {'console_child_interrupt', 'native_interrupt', 'unowned_interrupt'}
# Routes whose caller asked for termination now.
IMMEDIATE = {'claim_force', 'native_kill', 'unowned_kill'}
LISTED_BY_CONSOLE = {'console_end_children'}


@pytest.fixture
def stop_route(radio_claim, tmp_path, monkeypatch):
    """Launch children that ignore every stop request, with short graces."""
    from types import SimpleNamespace
    import hfcapture
    from hfhost import _winlifecycle as win
    from hfmodem.core import claim, coexist, native, winclaim, winownership, winproc
    from consolelib import claim as console
    m = SimpleNamespace(win=win, claim=claim, coexist=coexist, native=native, winownership=winownership,
                        winproc=winproc, console=console, hfcapture=hfcapture)
    for module, name in ((win, 'UNKEY_GRACE_S'), (winproc, 'UNREAD_GRACE_S'),
                         (native, 'REAP_GRACE_S'), (console, 'REAP_GRACE_S')):
        monkeypatch.setattr(module, name, .3)
    made = []

    def launch(route, *, grace=.2, descendant=False, listed=None):
        kind = STOP_ROUTES[route][0]
        started, offspring = tmp_path / f'ready{len(made)}', tmp_path / f'offspring{len(made)}'
        # The child also disarms its own stop deadman, which would otherwise end
        # it at its declared grace: here only the parent's force rung can.
        code = ("import signal,subprocess,sys,time\nfrom hfmodem.core import posix,winproc\n"
                "signal.signal(signal.SIGTERM,signal.SIG_IGN)\nsignal.signal(signal.SIGINT,signal.SIG_IGN)\n"
                "posix._windows_deadman.stop=lambda grace: None\n"
                + ("" if kind == 'bare' else f"winproc.declare_grace({grace})\nwinproc.install_channels()\n")
                + ("p=subprocess.Popen([sys._base_executable,'-c','import time;time.sleep(60)'],"
                   "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
                   f"open({str(offspring)!r},'w').write(str(p.pid))\n" if descendant else "") +
                f"open({str(started)!r},'w').write('ready')\n"
                "while True: time.sleep(.01)\n")
        if kind == 'console':
            process = console.spawn(radio_claim, [sys.executable, '-c', code], role='python',
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            child = process._claim_child
        elif kind == 'native':
            child = native.spawn_native([sys.executable, '-c', code], claim_fd=radio_claim)
            process = child._process
        else:
            command, environment = winproc.python_command(['-c', code])
            process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            identity, _ = winclaim.process_info(process.pid, handle=int(process._handle))
            child = native.NativeChild(process.pid, identity, None, None, None, process)
        ready(started)
        witness = win.api().OpenProcess(0x100000, False, process.pid)
        assert witness
        context = SimpleNamespace(process=process, child=child, claim=radio_claim, witness=witness,
                                  owner=getattr(process, '_hfhost_child', None),
                                  offspring=int(offspring.read_text()) if descendant else None)
        made.append(context)
        context.children = [made_.child for made_ in made]
        if route in LISTED_BY_CONSOLE if listed is None else listed:
            console._local.children = context.children
        else:
            console._local.children = []
        return m, context

    yield launch
    console._local.children = []
    console._local.cat_survivors = set()
    console._local.cat_survivors_uncertain = False
    for context in made:
        if context.owner is not None:
            winownership.stop(context.process, 0, force=True)
        else:
            context.process.kill()
            context.process.wait(5)
        for stream in (context.child.stdin, context.child.stdout, context.child.stderr):
            if stream is not None:
                stream.close()
        win.api().CloseHandle(context.witness)


@pytest.mark.parametrize('route', STOP_ROUTES)
def test_stop_route_inventory_is_current(stop_route, monkeypatch, route):
    m, context = stop_route(route)
    reached = set()
    def traced(site, call):
        def invoke(*args, **kwargs):
            reached.add(site)
            return call(*args, **kwargs)
        return invoke
    with monkeypatch.context() as patch:
        for site, locate in STOP_SITES.items():
            target, name = locate(m, context)
            patch.setattr(target, name, traced(site, getattr(target, name)))
        STOP_ROUTES[route][1](m, context)
    gone = m.win.api().WaitForSingleObject(context.witness, 300 if route in REQUEST_ONLY else 5000) == 0
    assert gone == (route not in REQUEST_ONLY)
    assert sorted(reached) == sorted(STOP_ROUTES[route][2]), f'{route} reaches {sorted(reached)}'


@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('route, site', [(route, site) for route, (_, _, sites) in STOP_ROUTES.items()
                                         for site in sites])
def test_no_fault_on_any_stop_route_spares_the_child(stop_route, monkeypatch, capsys, route, site, error):
    import logging
    import traceback
    from hfhost._lifecycle_worker import worker
    m, context = stop_route(route)
    reports = []
    class Reports(logging.Handler):
        def emit(self, record):
            reports.append(self.format(record))
    target, name = STOP_SITES[site](m, context)
    real = getattr(target, name)
    def fault(*args, **kwargs):
        if site in AFTER_DELIVERY:
            real(*args, **kwargs)
        if site in ABANDONED:
            worker.submit(real.__wrapped__, *args, **kwargs)
        raise error(f'injected {site} failure')
    handler = Reports()
    logging.getLogger().addHandler(handler)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(target, name, fault)
            begun = time.monotonic()
            try:
                # A bare stopper reports through its result.
                reports.append(repr(STOP_ROUTES[route][1](m, context)))
            except BaseException as exc:
                reports.append(''.join(traceback.format_exception(exc)))
            elapsed = time.monotonic() - begun
            # `hfmodem down` reports a failed step on its console.
            reports.append(capsys.readouterr().out)
            assert m.win.api().WaitForSingleObject(context.witness, 5000) == 0, 'the fault spared the child'
            if context.owner is not None and not context.owner.retired:
                assert context.owner in worker.children and context.owner.retirement_started
    finally:
        logging.getLogger().removeHandler(handler)
    assert any(f'injected {site} failure' in report for report in reports), 'the fault never surfaced'
    # The child declared .2 s, which every ladder rounds up by a second. An
    # unreadable declaration falls back to the (shortened) unkey allowance, and
    # a child with no channel at all keeps the caller's (shortened) budget.
    brief = site in ('declared grace', 'launch record read') or STOP_ROUTES[route][0] == 'bare'
    assert elapsed >= (0 if route in IMMEDIATE else .25 if brief else 1.15), 'the fault cut the grace short'
    if context.owner is not None:
        m.winownership.stop(context.process, 0, force=True)
        assert context.owner.retired


GUARDED_ROUTES = ('console_end_child', 'console_end_children', 'registered_end_children', 'end_group')
# Each guard names a protected process: the root itself, or a descendant in its Job.
GUARDS = {'identified': 'root', 'uncertain': None, 'survivor in the Job': 'offspring',
          'cleanup owner': 'root', 'cleanup owner in the Job': 'offspring'}
GUARD_SITES = ('tree inventory', 'pinned wait', 'cleanup record', 'job members',
               'owner contact', 'abandoned owner contact', 'scope lookup')

# Compound paths are additional inventory obligations: a successful inventory
# never reaches these contacts through the no-inventory fallback.
SWEEP_FAULT_PATHS = {
    'before enqueue': ('tree inventory', 'scope lookup before enqueue'),
    'abandoned wait': ('tree inventory', 'owner wait after enqueue'),
}
SWEEP_FAULT_ROUTES = ('end_group', 'registered_end_children')
# The listed-child continuation is an additional route through the compound
# fault: it must share the all-owner decision even when its wait is abandoned.
LISTED_SWEEP_FAULT_PATHS = {'console_end_children': SWEEP_FAULT_PATHS['abandoned wait']}


@pytest.mark.parametrize('route', SWEEP_FAULT_ROUTES)
@pytest.mark.parametrize('contact', SWEEP_FAULT_PATHS)
@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('guard', [None, *GUARDS])
def test_inventory_then_owner_contact_failure_keeps_unlisted_owners_guarded(stop_route, monkeypatch, route, contact, error, guard):
    from hfhost._lifecycle_worker import Request, worker
    m, first = stop_route(route, descendant=guard is not None and GUARDS[guard] == 'offspring')
    m, second = stop_route(route)
    protected = first.offspring if guard is not None and GUARDS[guard] == 'offspring' else first.child.pid
    if guard == 'uncertain':
        m.console._local.cat_survivors_uncertain = True
    elif guard is not None and guard.startswith('cleanup'):
        monkeypatch.setattr(m.console, 'cleanup_tree', lambda pid, **kw: pid == protected)
        monkeypatch.setattr(m.console, '_cleanup_owner', lambda pid=None: protected)
    elif guard is not None:
        m.console._local.cat_survivors = {(protected, 'win:0')}
    assert m.console._local.children == []
    call, result = worker.call, Request.result
    reached = []

    def inventory(*args, **kwargs):
        reached.append('tree inventory')
        raise error('injected inventory failure')

    def unreachable(function, *args, **kwargs):
        if function.__name__ in ('scope', 'stop_scopes'):
            reached.append('scope lookup before enqueue')
            raise error('injected owner contact failure before enqueue')
        return call(function, *args, **kwargs)

    def abandoned(request, *args, **kwargs):
        if request.function.__name__ in ('scope', 'end_owners'):
            reached.append('owner wait after enqueue')
            raise error('injected owner contact failure after enqueue')
        return result(request, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(m.console.WindowsTree, 'targets', inventory)
        if contact == 'before enqueue':
            patch.setattr(worker, 'call', unreachable)
        else:
            patch.setattr(Request, 'result', abandoned)
        begun = time.monotonic()
        with pytest.raises(error, match='injected inventory failure'):
            STOP_ROUTES[route][1](m, first)
        # Drain the queued stop even if its caller could not wait for it.
        result(worker.submit(lambda: None))
        elapsed = time.monotonic() - begun
        expected = guard is None
        assert (m.win.api().WaitForSingleObject(first.witness, 0) == 0) == expected
        # The group scope must never stop the other owner; the all-owner sweep
        # must decide protection across both Jobs before it ends either one.
        assert (m.win.api().WaitForSingleObject(second.witness, 0) == 0) == (expected and route == 'registered_end_children')
        if guard is None:
            assert elapsed >= 1.15, 'the fallback cut the declared grace short'
        else:
            assert not first.owner.retirement_started and not second.owner.retirement_started
    assert set(reached) == set(SWEEP_FAULT_PATHS[contact])


@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('guard', ['identified', 'survivor in the Job', 'cleanup owner in the Job'])
def test_abandoned_inventory_fallback_cannot_stop_a_listed_sibling_of_a_protected_job(stop_route, monkeypatch, error, guard):
    from hfhost._lifecycle_worker import Request, worker
    route = 'console_end_children'
    m, listed = stop_route(route)
    m, protected = stop_route(route, descendant=GUARDS[guard] == 'offspring')
    pid = protected.offspring if GUARDS[guard] == 'offspring' else protected.child.pid
    m.console._local.children = [listed.child]
    if guard.startswith('cleanup'):
        monkeypatch.setattr(m.console, 'cleanup_tree', lambda candidate, **kw: candidate == pid)
        monkeypatch.setattr(m.console, '_cleanup_owner', lambda candidate=None: pid)
    else:
        m.console._local.cat_survivors = {(pid, 'win:0')}
    result = Request.result
    reached = []

    def inventory(*args, **kwargs):
        reached.append('tree inventory')
        raise error('injected inventory failure')

    def abandoned(request, *args, **kwargs):
        if request.function.__name__ == 'end_owners':
            reached.append('owner wait after enqueue')
            raise error('injected abandoned sweep wait')
        return result(request, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(m.console.WindowsTree, 'targets', inventory)
        patch.setattr(Request, 'result', abandoned)
        for allow_cleanup in (False, True):
            reached.clear()
            with pytest.raises(error, match='injected inventory failure'):
                m.console.end_children(allow_cleanup=allow_cleanup)
            result(worker.submit(lambda: None))
            assert set(reached) == set(LISTED_SWEEP_FAULT_PATHS[route])
            for context in (listed, protected):
                assert m.win.api().WaitForSingleObject(context.witness, 0) != 0
                assert not context.owner.retirement_started


@pytest.mark.parametrize('guard, site, error', [
    (guard, site, error) for guard in GUARDS for site, error in [(None, OSError)] + [
        (site, error) for site in GUARD_SITES for error in (OSError, KeyboardInterrupt)]
    # A cleanup record that cannot be read shields nothing, by design.
    if not (guard.startswith('cleanup') and site == 'cleanup record')])
@pytest.mark.parametrize('route', GUARDED_ROUTES)
def test_no_fault_runs_ahead_of_the_survivor_guards(stop_route, monkeypatch, route, guard, site, error):
    from hfhost._lifecycle_worker import worker
    m, context = stop_route(route, descendant=GUARDS[guard] == 'offspring')
    protected = context.offspring if GUARDS[guard] == 'offspring' else context.child.pid
    offspring = None
    if context.offspring:
        offspring = m.win.api().OpenProcess(0x100000, False, context.offspring)
        assert offspring
    if guard == 'uncertain':
        m.console._local.cat_survivors_uncertain = True
    elif guard.startswith('cleanup'):
        # Stands in for the published cleanup mutex, which names no device.
        monkeypatch.setattr(m.console, 'cleanup_tree', lambda pid, **kw: pid == protected)
        monkeypatch.setattr(m.console, '_cleanup_owner', lambda pid=None: protected, raising=False)
    else:
        m.console._local.cat_survivors = {(protected, 'win:0')}
    real = None
    def fault(*args, **kwargs):
        if site in ABANDONED:
            worker.submit(real.__wrapped__, *args, **kwargs)
        raise error(f'injected {site} failure')
    try:
        with monkeypatch.context() as patch:
            if site is not None:
                target, name = STOP_SITES[site](m, context)
                real = getattr(target, name)
                patch.setattr(target, name, fault)
            try:
                STOP_ROUTES[route][1](m, context)
            except BaseException:
                pass
            # Long enough for an abandoned operation to have run on the worker.
            assert m.win.api().WaitForSingleObject(context.witness, 600) == 258, 'a guarded child was ended'
            assert offspring is None or m.win.api().WaitForSingleObject(offspring, 0) == 258
        assert not context.owner.retirement_started
    finally:
        if offspring:
            m.win.api().CloseHandle(offspring)


@pytest.mark.parametrize('site, error', [('backend wait', OSError), ('backend wait', KeyboardInterrupt),
                                         ('first observation', KeyboardInterrupt),
                                         ('cleanup wait', OSError), ('cleanup wait', KeyboardInterrupt)])
def test_abandoned_down_gives_each_target_its_own_grace(stop_route, monkeypatch, site, error):
    m, _ = stop_route('down', grace=.5)
    m, context = stop_route('down', grace=3)
    first, second = (child._win_entry for child in context.children)
    ended = {}
    terminate, wait = m.winproc.Pinned.terminate, m.winproc._wait
    def terminated(entry):
        ended[entry.pid] = time.monotonic()
        return terminate(entry)
    unobservable = [site == 'first observation']
    def observed(handle, timeout):
        if unobservable[0] and handle == first.handle:
            raise error(f'injected {site} failure')
        return wait(handle, timeout)
    def backend_wait(stoppers, timeout):
        if stoppers and site != 'first observation':
            # 'cleanup wait': the first target's own wait then fails while the
            # abandoned settle is finishing it.
            unobservable[0] = site == 'cleanup wait'
            raise error(f'injected {site} failure')
        time.sleep(min(timeout, .05))
    with monkeypatch.context() as patch:
        patch.setattr(m.winproc.Pinned, 'terminate', terminated)
        patch.setattr(m.winproc, '_wait', observed)
        begun = time.monotonic()
        with pytest.raises(error, match=f'injected {site} failure'):
            _down(m, context, backend_wait)
    for entry, grace in ((first, .5), (second, 3)):
        assert entry.wait(5)
        # Each deadline is the target's own declaration plus the exit second.
        assert grace + .95 <= ended[entry.pid] - begun < grace + 2.5, (entry.pid, ended[entry.pid] - begun)
