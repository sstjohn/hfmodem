# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from hfmodem.core import claim, native, posix, winclaim, winproc
from hfmodem.tests import hermetic

fcntl = posix.module("fcntl")


@pytest.fixture(autouse=True)
def namespace(tmp_path, monkeypatch, request):
    if (os.name == "nt" and request.node.originalname !=
            "test_windows_shell_and_cleanup_refuse_before_open_or_spawn"):
        pytest.skip("native launch tests require POSIX")
    monkeypatch.setenv("HFMODEM_COEXIST_HARNESS", "1")
    monkeypatch.setenv("HFMODEM_COEXIST_RUN", "native-unit")
    monkeypatch.setenv("HFMODEM_STATE_DIR", str(tmp_path / "state"))
    for key in ("HFMODEM_COEXIST_FAULT", "HFMODEM_COEXIST_LOG", "HFMODEM_COEXIST_BARRIERS"):
        monkeypatch.delenv(key, raising=False)
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    ps = fakebin / "ps"
    ps.write_text(f"#!{sys.executable}\nimport os, sys\n"
                  "pid = int(sys.argv[sys.argv.index('-p') + 1])\n"
                  "try: os.kill(pid, 0)\n"
                  "except ProcessLookupError: sys.exit(1)\n"
                  "print(('fake-' + str(pid)) if 'lstart=' in sys.argv else "
                  "'S' if 'stat=' in sys.argv else 'fake-native')\n")
    ps.chmod(0o700)
    monkeypatch.setenv("PATH", str(fakebin) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(claim, "audio_nodes", lambda *a, **k: ())
    monkeypatch.setattr(claim, "_lsof", lambda paths: "")
    monkeypatch.setenv("HFMODEM_OWNER_PID", str(os.getpid()))
    monkeypatch.setenv("HFMODEM_OWNER_STARTED", claim.process_started(os.getpid()))
    monkeypatch.setattr(native, "REAP_GRACE_S", 0.1)


@pytest.fixture
def owned():
    descriptor = claim.acquire("test", "native")
    yield descriptor
    claim.release(descriptor)


@pytest.fixture
def children():
    tracked = []
    yield tracked
    for child in tracked:
        try:
            native._end(child, grace=0.1)
        finally:
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream is not None:
                    stream.close()


def command(code):
    return [sys.executable, "-c", code]


CLOSE_FDS_CHILD = """
import os, sys
from hfmodem.core import native

def unexpected_closerange(*args):
    raise AssertionError("descriptor directory unavailable")

native.os.closerange = unexpected_closerange
kept = 10
os.dup2(int(sys.argv[1]), kept)
devnull = os.open(os.devnull, os.O_RDONLY)
for fd in (4, 11, 200):
    os.dup2(devnull, fd)
os.close(devnull)
native._close_fds_except(kept)
def is_open(fd):
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True
print(sorted(fd for fd in range(256) if is_open(fd)))
os.write(kept, b"1")
"""


def test_close_fds_except_leaves_only_stdio_and_the_kept_descriptor():
    reader, writer = os.pipe()
    try:
        result = subprocess.run([sys.executable, "-c", CLOSE_FDS_CHILD, str(writer)],
                                pass_fds=(writer,), stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=5)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[0, 1, 2, 10]"
        assert os.read(reader, 1) == b"1"
    finally:
        os.close(reader)
        os.close(writer)


@pytest.mark.parametrize("exiting", [0, 1])
def test_owner_wait_returns_when_either_process_exits(exiting):
    processes = [subprocess.Popen(command("import sys; sys.stdin.read()"),
                                 stdin=subprocess.PIPE) for _ in range(2)]
    watcher = subprocess.Popen(command(
        "from hfmodem.core import native; "
        "print('ready', flush=True); "
        f"native._wait_for_exit({processes[0].pid}, {processes[1].pid})"),
        stdout=subprocess.PIPE)
    try:
        assert watcher.stdout.readline() == b"ready\n"
        assert watcher.poll() is None
        processes[exiting].stdin.close()
        assert watcher.wait(timeout=5) == 0
        assert processes[1 - exiting].poll() is None
    finally:
        for process in [watcher, *processes]:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()


def test_a_one_shot_late_to_exec_ends_at_its_timeout(monkeypatch, owned):
    late = []

    def helper(_verb, _config, **kwargs):
        late.append(subprocess.Popen(command("import time; time.sleep(60)"), close_fds=True, **kwargs))
        return late[0]

    monkeypatch.setattr(native, "_helper", helper)
    began = time.monotonic()
    with pytest.raises((claim.ClaimError, subprocess.TimeoutExpired)):
        native.spawn_native(command("pass"), claim_fd=owned, timeout=.5)
    assert late[0].wait(timeout=5) < 0
    assert time.monotonic() - began < native.OPEN_TIMEOUT_S
    for stream in (late[0].stdin, late[0].stdout, late[0].stderr):
        stream.close()


@pytest.mark.wall_clock
def test_interrupt_delivers_sigint_on_posix(owned, children):
    child = native.spawn_native(command(
        "import signal,sys,time; "
        "signal.signal(signal.SIGINT, lambda *args: sys.exit(42)); "
        "print('ready', flush=True); time.sleep(30)"), claim_fd=owned)
    children.append(child)
    assert child.stdout.readline() == b"ready\n"
    assert child.interrupt()
    assert child.wait_gone(5)
    assert child._process.wait(timeout=5) == 42


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("condition timed out")


def mutex_available():
    fd = os.open(claim.mutex_path(), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    finally:
        os.close(fd)


def records():
    return [path for path in claim.state_dir().glob("rig.claim.native.d/*")
            if not path.name.endswith(".tmp")]


def record_child(path):
    data = json.loads(path.read_text())
    return native.NativeChild(data["child_pid"], data["child_started"], None, None, None)


def test_one_shot_inherits_claim_and_own_admission(owned, children, tmp_path):
    inherited = os.open(tmp_path / "unrelated", os.O_RDWR | os.O_CREAT, 0o600)
    os.set_inheritable(inherited, True)
    try:
        child = native.spawn_native(command(
            "import os,sys; "
            "print(os.lseek(9,0,os.SEEK_CUR),flush=True); "
            f"print(any(os.path.exists('/proc/self/fd/' + str(n)) and "
            f"os.path.realpath('/proc/self/fd/' + str(n)) == {str(tmp_path / 'unrelated')!r} "
            "for n in range(3,128)),flush=True); sys.stdin.buffer.read(1)"), claim_fd=owned)
        children.append(child)
        assert int(child.stdout.readline()) == owned.offset()
        assert child.stdout.readline() == b"False\n"
        assert child.alive()
        assert not mutex_available()
        child.stdin.write(b"x")
        child.stdin.flush()
        assert child.wait_gone(5)
        assert mutex_available()
    finally:
        os.close(inherited)


def test_refuses_before_spawn_during_cleanup(owned, monkeypatch):
    mutex = claim.mutex(timeout=0)
    monkeypatch.setattr(native, "_helper", lambda *a, **k: pytest.fail("spawned during cleanup"))
    try:
        with pytest.raises(claim.ClaimBusy, match="cleanup in progress"):
            native.spawn_native(command("pass"), claim_fd=owned)
    finally:
        claim.mutex_release(mutex)


def test_reopened_claim_never_admits(owned):
    fd = os.open(claim.claim_path(), os.O_RDWR)
    try:
        with pytest.raises(claim.ClaimError, match="nonce"):
            native.spawn_native(command("pass"), claim_fd=fd)
        assert mutex_available()
    finally:
        os.close(fd)


def test_cleanup_one_shot_inherits_exclusive_description(owned, children):
    mutex = claim.mutex(timeout=0)
    try:
        child = native.spawn_native(command(
            "import os,sys; print(os.lseek(8,0,os.SEEK_CUR),flush=True); sys.stdin.read(1)"),
            claim_fd=owned, cleanup_fd=mutex)
        children.append(child)
        assert int(child.stdout.readline()) == claim.ClaimDescriptor(mutex).offset()
        os.close(mutex)
        mutex = None
        assert not mutex_available()
        assert native._end(child, grace=0.1)
        assert mutex_available()
    finally:
        if mutex is not None:
            claim.mutex_release(mutex)


def test_exec_failure_releases_admission(owned):
    argv = ["/nonexistent-native-unit-command"]
    hermetic.guard.admit(argv, os.environ)
    with pytest.raises(native.NativeSpawnError, match="No such file") as exc:
        native.spawn_native(argv, claim_fd=owned)
    child = exc.value.child
    assert not child.alive()
    for pipe in (child.stdin, child.stdout, child.stderr):
        pipe.close()
    assert mutex_available()


def test_identity_failure_prevents_exec(owned, monkeypatch, tmp_path):
    started = claim.process_started
    monkeypatch.setattr(claim, "process_started", lambda pid: started(pid) if pid == os.getpid()
                        else (_ for _ in ()).throw(claim.ClaimError("identity unavailable")))
    output = tmp_path / "opened"
    with pytest.raises(claim.ClaimError, match="identity unavailable"):
        native.spawn_native(command(f"open({str(output)!r},'w').close()"), claim_fd=owned)
    assert not output.exists()
    assert mutex_available()


def supervise_observer(monkeypatch, *, timeout=1.0, observe=False, output_observed=None, registration_error=None, owner_gone=False, owner_started=None):
    helper = native._helper
    def launch(verb, config, **kwargs):
        if verb != "--supervise":
            return helper(verb, config, **kwargs)
        # The short bound is for observation; exec shares OPEN_TIMEOUT_S, and a
        # loaded host can take longer than that to start the child at all.
        setup = ("import json,sys; from hfmodem.core import native; "
                 f"native.OPEN_TIMEOUT_S={timeout}; native.REAP_GRACE_S=.1; "
                 "\n_start = native._start\n"
                 "def start(*a, **kw):\n"
                 "    bound, native.OPEN_TIMEOUT_S = native.OPEN_TIMEOUT_S, 60.0\n"
                 "    try:\n"
                 "        return _start(*a, **kw)\n"
                 "    finally:\n"
                 "        native.OPEN_TIMEOUT_S = bound\n"
                 "native._start = start\n")
        if owner_started is not None:
            setup += (
                "\nimport os\nfrom hfmodem.core import claim\n"
                "process_started = claim.process_started\n"
                "def started(pid, **kw):\n"
                "    if str(pid) == os.environ['HFMODEM_OWNER_PID']:\n"
                f"        return {owner_started!r}\n"
                "    return process_started(pid, **kw)\n"
                "claim.process_started = started\n")
        if owner_gone:
            setup += (
                "\nfrom hfmodem.core import claim\n"
                "process_started = claim.process_started\n"
                "def started(pid, **kw):\n"
                "    if str(pid) == native.os.environ['HFMODEM_OWNER_PID']:\n"
                "        raise claim.ClaimError('owner vanished')\n"
                "    return process_started(pid, **kw)\n"
                "claim.process_started = started\n")
        if registration_error:
            setup += (
                "\ndef fail_registration(*a, **kw):\n"
                f"    raise {registration_error}('watch registration denied')\n"
                "if hasattr(native.select, 'kqueue'):\n"
                "    class FailedQueue:\n"
                "        control = staticmethod(fail_registration)\n"
                "        def close(self): pass\n"
                "    native.select.kqueue = FailedQueue\n"
                "else: native.os.pidfd_open = fail_registration\n")
        if observe:
            setup += "native._opened=lambda pid,nodes: bool(nodes) and __import__('pathlib').Path(nodes[0]).exists(); "
        if output_observed is not None:
            setup += (
                "\noutput_ready = native._output_ready\n"
                "def output_probe(fd, output, observed):\n"
                "    ready = output_ready(fd, output, observed)\n"
                "    if observed.get('file', (0, 0, 0))[2] == 78:\n"
                f"        __import__('pathlib').Path({str(output_observed)!r}).touch()\n"
                "    return ready\n"
                "native._output_ready = output_probe\n")
        return subprocess.Popen([sys.executable, "-c", setup +
                                 "sys.exit(native._supervise(json.loads(sys.argv[1])))",
                                 json.dumps(config)], close_fds=True, **kwargs)
    monkeypatch.setattr(native, "_helper", launch)


def audio_command(tmp_path, code, output="pipe:1", backend="pulse"):
    script = tmp_path / ("capture-" + str(time.monotonic_ns()))
    script.write_text(f"#!{sys.executable}\n" + code + "\n")
    script.chmod(0o700)
    argv = [str(script), "-f", backend, "-i", "fake", str(output)]
    hermetic.guard.admit(argv, os.environ)
    return argv


@pytest.mark.parametrize("owner_tied", [False, True])
def test_owner_watchdog_releases_inherited_stdio(owned, children, tmp_path, monkeypatch, owner_tied):
    if owner_tied:
        monkeypatch.setenv("HFMODEM_OWNER_PID", str(os.getpid()))
    else:
        monkeypatch.delenv("HFMODEM_OWNER_PID", raising=False)
    child = native.spawn_native(audio_command(tmp_path,
        "import os,sys; os.write(1,b'x'); os.close(1); os.close(2); sys.stdin.read()"),
        claim_fd=owned)
    children.append(child)
    assert child.alive()
    assert child.stdout.read(1) == b"x"
    for stream in (child.stdout, child.stderr):
        assert native.select.select([stream], [], [], 5)[0]
        assert stream.read(1) == b""
    assert child.alive()


def test_owner_watchdog_ends_child_after_owner_exits(owned, children, tmp_path, monkeypatch):
    with subprocess.Popen(command("import sys; sys.stdin.read()"),
                          stdin=subprocess.PIPE) as owner:
        monkeypatch.setenv("HFMODEM_OWNER_PID", str(owner.pid))
        monkeypatch.setenv("HFMODEM_OWNER_STARTED", claim.process_started(owner.pid))
        child = native.spawn_native(audio_command(tmp_path,
            "import os,time; os.write(1,b'x'); time.sleep(20)"), claim_fd=owned)
        children.append(child)
        assert child.alive()
        owner.stdin.close()
        owner.wait(timeout=5)
        assert child.wait_gone(5)


def test_audio_first_byte_is_untouched_and_stderr_preserved(owned, children, tmp_path):
    payload = bytes(range(256)) * 512
    argv = audio_command(tmp_path,
        "import os,time; os.write(2,b'capture diagnostic\\n'); "
        "os.write(1,bytes(range(256))*512); time.sleep(20)")
    child = native.spawn_native(argv, claim_fd=owned, device="server")
    children.append(child)
    received = bytearray()
    while len(received) < len(payload):
        received.extend(child.stdout.read(len(payload) - len(received)))
    assert received == payload
    assert child.stderr.readline() == b"capture diagnostic\n"
    assert child.alive()
    assert mutex_available()
    assert records() == []


def test_file_audio_waits_beyond_header(owned, children, tmp_path, monkeypatch):
    observed = tmp_path / "observed"
    supervise_observer(monkeypatch, timeout=5, output_observed=observed)
    output = tmp_path / "capture.wav"
    release = tmp_path / "release"
    argv = audio_command(tmp_path,
        f"import os,time; f=open({str(output)!r},'wb',buffering=0); f.write(b'W'*78)\n"
        f"while not os.path.exists({str(release)!r}): time.sleep(.01)\n"
        "f.write(b'frames'); time.sleep(20)", output)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(native.spawn_native, argv, claim_fd=owned)
        wait_for(observed.exists)
        assert not future.done()
        assert not mutex_available()
        release.touch()
        child = future.result(timeout=8)
        children.append(child)
    assert mutex_available()
    assert output.read_bytes() == b"W" * 78 + b"frames"


def test_file_output_requires_growth_after_first_observation(tmp_path):
    output = tmp_path / "capture.wav"
    observed = {}
    assert not native._output_ready(None, output, observed)
    output.write_bytes(b"W" * 78)
    assert not native._output_ready(None, output, observed)
    # Neither an unchanged header nor metadata changes prove captured frames.
    assert not native._output_ready(None, output, observed)
    os.utime(output, ns=(1, 1))
    assert not native._output_ready(None, output, observed)
    with output.open("ab") as stream:
        stream.write(b"frames")
    assert native._output_ready(None, output, observed)


def test_a_header_written_after_an_empty_first_look_is_not_audio(tmp_path):
    # The order the 10-27 Linux qualification traced: created, seen empty, header written.
    output = tmp_path / "silent.wav"
    output.touch()
    observed = {}
    assert not native._output_ready(None, output, observed)
    output.write_bytes(b"W" * 78)
    assert not native._output_ready(None, output, observed)
    assert not native._output_ready(None, output, observed)
    with output.open("ab") as stream:
        stream.write(b"frames")
    assert native._output_ready(None, output, observed)


@pytest.mark.parametrize("change", ["truncate", "replace", "remove"])
def test_file_output_restarts_baseline_on_new_capture(tmp_path, change):
    output = tmp_path / "capture.wav"
    output.write_bytes(b"stale" * 100)
    observed = {}
    assert not native._output_ready(None, output, observed)
    if change == "replace":
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"W" * 78)
        replacement.replace(output)
    else:
        if change == "remove":
            output.unlink()
            assert not native._output_ready(None, output, observed)
        output.write_bytes(b"W" * 78)
    assert not native._output_ready(None, output, observed)
    assert not native._output_ready(None, output, observed)
    with output.open("ab") as stream:
        stream.write(b"frames")
    assert native._output_ready(None, output, observed)


@pytest.mark.parametrize("mode", ["silent", "header", "stale", "exited"])
def test_unacknowledged_audio_is_ended(owned, tmp_path, monkeypatch, mode):
    supervise_observer(monkeypatch, timeout=0.35)
    output = tmp_path / "capture.wav"
    if mode == "stale":
        output.write_bytes(b"stale" * 100)
    code = "import time,sys; sys.stderr.write('no frames\\n'); sys.stderr.flush(); "
    if mode == "header":
        code += f"open({str(output)!r},'wb').write(b'W'*78); "
    code += "time.sleep(20)" if mode != "exited" else "sys.exit(3)"
    argv = audio_command(tmp_path, code, output if mode in ("header", "stale") else "pipe:1")
    with pytest.raises(native.NativeSpawnError) as exc:
        native.spawn_native(argv, claim_fd=owned)
    child = exc.value.child
    try:
        assert not child.alive()
        assert child.stderr.read() == b"no frames\n"
        assert mutex_available()
        assert records() == []
    finally:
        for pipe in (child.stdin, child.stdout, child.stderr):
            pipe.close()


def test_node_acknowledgement_needs_no_output(owned, children, tmp_path, monkeypatch):
    supervise_observer(monkeypatch, observe=True)
    node = tmp_path / "opened-node"
    monkeypatch.setattr(native, "_observation", lambda *a: ((str(node),), None, True))
    child = native.spawn_native(audio_command(tmp_path,
        f"import time; f=open({str(node)!r},'w'); time.sleep(20)", backend="alsa"), claim_fd=owned)
    children.append(child)
    assert child.alive()
    assert mutex_available()
    assert not __import__('select').select([child.stdout], [], [], 0)[0]


def test_cat_node_acknowledgement_and_interactive_pipe(owned, children, tmp_path, monkeypatch):
    supervise_observer(monkeypatch, observe=True)
    node = tmp_path / "fake-cat"
    child = native.spawn_native(command(
        f"import sys; f=open({str(node)!r},'w'); "
        "print(sys.stdin.readline().strip(),flush=True)"), claim_fd=owned,
        long_lived=True, device=str(node))
    children.append(child)
    assert child.alive()
    assert mutex_available()
    child.stdin.write(b"hello\n")
    assert child.stdout.readline() == b"hello\n"
    assert child.wait_gone(5)
    with pytest.raises(BrokenPipeError):
        child.stdin.write(b"again\n")


def test_supervisor_killed_before_ack_retains_child_admission(owned, children, tmp_path, monkeypatch):
    supervise_observer(monkeypatch, timeout=5)
    argv = audio_command(tmp_path, "import time; time.sleep(20)")
    with ThreadPoolExecutor() as pool:
        future = pool.submit(native.spawn_native, argv, claim_fd=owned)
        path = wait_for(lambda: next((p for p in records() if 'child_pid' in p.read_text()), None))
        child = record_child(path)
        children.append(child)
        os.kill(json.loads(path.read_text())["pid"], signal.SIGKILL)
        with pytest.raises(native.NativeSpawnError, match="without acknowledgement"):
            future.result(timeout=8)
    assert child.alive()
    assert not mutex_available()
    assert path.exists()
    assert native._end(child, grace=0.1)
    assert mutex_available()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, posix.SIGHUP])
def test_supervisor_traps_and_verifies_child_termination(owned, tmp_path, monkeypatch, sig):
    supervise_observer(monkeypatch, timeout=5)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(native.spawn_native,
            audio_command(tmp_path, "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(20)"),
            claim_fd=owned)
        path = wait_for(lambda: next((p for p in records() if 'child_pid' in p.read_text()), None))
        child = record_child(path)
        os.kill(json.loads(path.read_text())["pid"], sig)
        with pytest.raises(native.NativeSpawnError, match="interrupted") as exc:
            future.result(timeout=8)
    try:
        assert not child.alive()
        assert mutex_available()
        assert records() == []
    finally:
        for pipe in (exc.value.child.stdin, exc.value.child.stdout, exc.value.child.stderr):
            pipe.close()


def test_two_stage_records_and_concurrent_supervisors(owned, children, tmp_path, monkeypatch):
    supervise_observer(monkeypatch, timeout=5)
    barriers = tmp_path / "barriers"
    barriers.mkdir()
    (barriers / "native_before_spawn").touch()
    monkeypatch.setenv("HFMODEM_COEXIST_BARRIERS", str(barriers))
    with ThreadPoolExecutor() as pool:
        first = pool.submit(native.spawn_native,
                           audio_command(tmp_path, "import time; time.sleep(20)"), claim_fd=owned)
        second = pool.submit(native.spawn_native,
                            audio_command(tmp_path, "import os,time; os.write(1,b'x'); time.sleep(20)"), claim_fd=owned)
        wait_for(lambda: len(records()) == 2)
        for path in records():
            data = json.loads(path.read_text())
            assert data["run"] == "native-unit"
            assert data["argv"]
            assert "child_pid" not in data
        (barriers / "native_before_spawn.release").touch()
        children.append(second.result(timeout=8))
        path = wait_for(lambda: records()[0] if len(records()) == 1 else None)
        wait_for(lambda: 'child_pid' in path.read_text())
        stranded = record_child(path)
        children.append(stranded)
        os.kill(json.loads(path.read_text())["pid"], signal.SIGKILL)
        with pytest.raises(native.NativeSpawnError):
            first.result(timeout=8)
    assert not mutex_available()
    assert path.exists()


def test_partial_and_stale_records_cannot_authorize(owned):
    directory = claim.state_dir() / "rig.claim.native.d"
    directory.mkdir()
    (directory / "partial").write_text('{"pid":')
    (directory / "stale").write_text('{"pid":99999999,"started":"stale"}')
    mutex = claim.mutex(timeout=0)
    try:
        with pytest.raises(claim.ClaimBusy):
            native.spawn_native(command("pass"), claim_fd=owned)
    finally:
        claim.mutex_release(mutex)


def test_pid_reuse_and_unresolved_identity_never_signal(monkeypatch):
    child = native.NativeChild(123, "old", None, None, None)
    sent = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append(sig))
    monkeypatch.setattr(claim, "process_started", lambda pid: "new")
    assert not child.alive()
    assert not child.terminate()
    assert not child.kill()
    assert set(sent) == {0}
    monkeypatch.setattr(claim, "process_started", lambda pid: (_ for _ in ()).throw(claim.ClaimError("no identity")))
    with pytest.raises(claim.ClaimError, match="unresolved"):
        child.terminate()
    assert set(sent) == {0}


def test_alive_caches_identity_but_keeps_checking_state(monkeypatch):
    child = native.NativeChild(123, "old", None, None, None)
    inspected = []
    now = [0.0]
    state = ["S"]
    monkeypatch.setattr(os, "kill", lambda *args: None)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(claim, "process_started", lambda pid: inspected.append(pid) or "old")
    monkeypatch.setattr(native, "_process_state", lambda pid: state[0])
    assert child.alive()
    now[0] += native.POLL_S
    assert child.alive()
    assert inspected == [123]
    state[0] = "Z"
    assert not child.alive()
    state[0] = "S"
    now[0] = native.IDENTITY_CACHE_S
    assert child.alive()
    assert inspected == [123, 123]
    another = native.NativeChild(123, "old", None, None, None)
    assert another.alive()
    assert inspected == [123, 123, 123]


@pytest.mark.parametrize("method", ["terminate", "kill"])
@pytest.mark.parametrize("identity", ["new", None])
def test_signals_refresh_cached_identity(monkeypatch, method, identity):
    child = native.NativeChild(123, "old", None, None, None)
    sent = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append(sig))
    monkeypatch.setattr(claim, "process_started", lambda pid: "old")
    monkeypatch.setattr(native, "_process_state", lambda pid: "S")
    assert child.alive()

    def changed(pid):
        if identity is None:
            raise claim.ClaimError("no identity")
        return identity

    monkeypatch.setattr(claim, "process_started", changed)
    if identity is None:
        with pytest.raises(claim.ClaimError, match="unresolved"):
            getattr(child, method)()
        with pytest.raises(claim.ClaimError, match="unresolved"):
            child.alive()
    else:
        assert not getattr(child, method)()
        assert not child.alive()
    assert set(sent) == {0}


def test_termination_is_outcome_judged(monkeypatch):
    attempts = []
    child = SimpleNamespace(terminate=lambda: attempts.append("TERM"),
                            kill=lambda: attempts.append("KILL"), wait_gone=lambda timeout: False)
    assert not native._end(child, grace=0)
    assert attempts == ["TERM", "KILL"]


def test_darwin_descriptor_observation_abi():
    assert ctypes.sizeof(native._ProcFD) == 8
    assert ctypes.sizeof(native._VnodePath) == 1200
    assert native._VnodePath.path.offset == 176
    class Lib:
        def proc_pidinfo(self, pid, flavor, arg, entries, size):
            assert (pid, flavor, arg) == (12, 1, 0)
            if entries is None:
                return 24
            for entry, fd, kind in zip(entries, (3, 4, 5), (1, 2, 1)):
                entry.fd, entry.kind = fd, kind
            return 24

        def proc_pidfdinfo(self, pid, fd, flavor, info, size):
            assert flavor == 2 and fd != 4
            if fd == 5:
                return 0
            info._obj.path = b"/dev/tty.fake"
            return size
    assert native._darwin_paths(12, Lib()) == ("/dev/tty.fake",)


def test_both_macos_nodes_and_linux_audio_resolution(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    nodes, output, audio, listener = native._observation(["native", "-r", "/dev/cu.fake"], None)
    assert nodes == ("/dev/cu.fake", "/dev/tty.fake")
    monkeypatch.setattr(native, "_darwin_paths", lambda pid: ("/dev/tty.fake",))
    assert native._opened(12, nodes)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(claim, "audio_nodes", lambda endpoint, direction: ("/dev/snd/pcmC2D0c",))
    assert native._observation(["ffmpeg", "-i", "hw:2", "pipe:1"], "hw:2") == (
        ("/dev/snd/pcmC2D0c",), None, True, None)


@pytest.mark.parametrize("blank", ["", " "])
def test_blank_long_lived_device_is_no_device(monkeypatch, blank):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert native._observation(["rigctld", "-r", "/dev/cu.fake"], blank)[0] == (
        "/dev/cu.fake", "/dev/tty.fake")
    for argv in (["rigctld", "-r", blank, "-s", "38400"], ["rigctld", f"--rig-file={blank}"]):
        with pytest.raises(claim.ClaimError, match="requires a device"):
            native._observation(argv, blank)


@pytest.mark.parametrize("program", ["rigctld", "rigctld.exe"])
@pytest.mark.parametrize("host,port", [("127.0.0.1", 4532), ("127.0.0.1", 14532)])
def test_portless_observation_is_explicit_in_argv(monkeypatch, program, host, port):
    monkeypatch.setattr(claim, "serial_nodes", lambda *a: pytest.fail("portless device walk"))
    argv = [program, "-P", "NONE", "-m", "1", "--set-conf=ptt_type=None", "-T", host, "-t", str(port)]
    assert native._long_lived(argv)
    assert native._observation(argv, None) == ((), None, False, (host, port))


@pytest.mark.parametrize("options,device,port", [
    (["-r", "/dev/real"], None, "/dev/real"),
    (["-r/dev/real"], None, "/dev/real"),
    (["--rig-file=/dev/real"], None, "/dev/real"),
    (["--rig-file", "/dev/real"], None, "/dev/real"),
    ([], "/dev/real", "/dev/real"),
    (["-r", "/dev/real"], "/dev/other", "/dev/real"),
])
def test_real_port_observation_cannot_select_listener(monkeypatch, options, device, port):
    monkeypatch.setattr(claim, "serial_nodes", lambda value: (value,))
    observation = native._observation(["rigctld", "-m1", *options], device)
    assert observation.nodes == (port,)
    assert observation.listener is None


@pytest.mark.parametrize("argv", [
    ["rigctld"], ["rigctld", "-m1036"], ["rigctl", "-m1"],
    ["rigctld", "-m1", "-r", ""], ["rigctld", "-m1", "--rig-file="],
    ["rigctld", "-m1", "-pCOM41"], ["rigctld", "-m1", "--ptt-file=COM41"],
])
def test_missing_device_is_not_guessed_to_be_portless(argv):
    with pytest.raises(claim.ClaimError, match="requires a device"):
        native._observation(argv, None)


@pytest.mark.parametrize("platform", ["posix", "windows"])
def test_portless_daemon_routes_to_owned_observer(monkeypatch, platform):
    released, stopped = [], []
    admission = SimpleNamespace(fd=0, claim=object(), failed=lambda: released.append(True))
    monkeypatch.setattr(claim, "inherited", lambda *a, **kw: admission)
    monkeypatch.setattr(claim, "_fd", lambda fd: 0)
    monkeypatch.setattr(native, "_start", lambda *a, **kw: pytest.fail("one-shot path"))
    class ObserverReached(Exception):
        pass
    def observe(config):
        assert config["listener"] == ("127.0.0.1", 14532)
        assert config["nodes"] == () and not config["audio"]
        assert config.get("port") is None
        raise ObserverReached
    if platform == "posix":
        def helper(verb, config, **kwargs):
            assert verb == "--supervise"
            observe(config)
        monkeypatch.setattr(native, "_helper", helper)
    else:
        # Windows now observes the child in the launcher's owned Job; there is
        # no separate supervisor process or status-pipe handshake.
        monkeypatch.setattr(native, "os", SimpleNamespace(**(vars(os) | {"name": "nt"})))
        child = SimpleNamespace(stdout=None)
        def start(argv, descriptor, streams, **options):
            assert descriptor is admission.claim
            assert options == dict(role="native", device=None, own_session=True)
            assert argv[0] == "rigctld"
            return child
        def observing(actual, config, cancelled):
            assert actual is child
            observe(config)
        monkeypatch.setattr(native, "_start_windows", start)
        monkeypatch.setattr(native, "_observe_windows", observing)
        monkeypatch.setattr(native, "_end", lambda actual: stopped.append(actual) or True)
        monkeypatch.setattr(claim, "spawn", lambda *a, **kw: pytest.fail("obsolete supervisor spawn"))
    with pytest.raises(ObserverReached):
        native.spawn_native(["rigctld", "-P", "NONE", "-m", "1", "--set-conf=ptt_type=None", "-T", "127.0.0.1", "-t", "14532"],
                            claim_fd=admission.claim, long_lived=False)
    assert released == ([True] if platform == "posix" else [])
    assert stopped == ([] if platform == "posix" else [child])


@pytest.mark.parametrize("reply,expected", [
    ([b"No", b"ne\n"], True), ([b"ptt_type=None\n"], True),
    ([b"RIG\n"], True), ([b"ptt_type=RTS\n"], True),
    ([b"ready\n"], False), ([b"RPRT\n"], False),
    ([b"RPRT -1\n"], False), ([b""], False), ([b"None", b""], False),
    ([b"x" * 1024], False),
])
def test_listener_requires_configuration_reply(monkeypatch, reply, expected):
    calls, pending = [], list(reply)
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            calls.append("closed")
        def settimeout(self, timeout):
            assert 0 < timeout <= native.POLL_S
        def connect(self, endpoint):
            calls.append(endpoint)
        def send(self, data):
            calls.append(data[:3])
            return min(3, len(data))
        def recv(self, size):
            return pending.pop(0)
    monkeypatch.setattr(socket, "socket", lambda *a: Connection())
    assert native._listener_ready(("127.0.0.2", 14532),
        deadline=time.monotonic() + 1, cancelled=lambda: False) is expected
    assert calls[0] == ("127.0.0.2", 14532)
    assert b"".join(calls[1:-1]) == b"\\get_conf ptt_type\n"
    assert calls[-1] == "closed"


@pytest.mark.parametrize("ending", ["deadline", "interrupt", "late-reply"])
def test_listener_deadline_and_interrupt_bound_receive(monkeypatch, ending):
    now, interrupted, closed = [100.0], [False], []
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: now[0]))
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            closed.append(True)
        def settimeout(self, timeout):
            assert 0 < timeout <= native.POLL_S
        def connect(self, endpoint):
            pass
        def send(self, data):
            return len(data)
        def recv(self, size):
            if ending == "interrupt":
                interrupted[0] = True
            else:
                now[0] = 112.0
            if ending == "late-reply":
                return b"None\n"
            raise socket.timeout()
    monkeypatch.setattr(socket, "socket", lambda *a: Connection())
    if ending == "interrupt":
        with pytest.raises(native.NativeSpawnError, match="interrupted"):
            native._listener_ready(("127.0.0.1", 4532), deadline=112,
                                   cancelled=lambda: interrupted[0])
    else:
        assert not native._listener_ready(("127.0.0.1", 4532), deadline=112,
                                         cancelled=lambda: interrupted[0])
    assert closed == [True]


@pytest.mark.parametrize("platform", ["posix", "windows"])
@pytest.mark.parametrize("ending", ["ready", "deadline", "interrupt", "exit"])
def test_portless_observers_share_deadline_and_interrupt(monkeypatch, platform, ending):
    now, running, interrupted = [100.0], [True], [False]
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda t: None))
    cancelled = lambda: interrupted[0]
    child = SimpleNamespace(pid=1234, alive=lambda: running[0], _process=None)
    config = dict(argv=["rigctld", "-m1"], nodes=(), audio=False,
                  listener=("127.0.0.2", 14532))
    def probe(endpoint, *, deadline, cancelled):
        assert endpoint == config["listener"] and deadline == 112
        assert not cancelled()
        if ending == "deadline":
            now[0] = deadline
        elif ending == "interrupt":
            interrupted[0] = True
        elif ending == "exit":
            running[0] = False
        return True
    monkeypatch.setattr(native, "_listener_ready", probe)
    monkeypatch.setattr(native, "_listener_owned", lambda *a, **kw: True)
    monkeypatch.setattr(native, "_opened", lambda *a: pytest.fail("portless handle walk"))
    monkeypatch.setattr(winproc, "device_holders", lambda *a, **kw: pytest.fail("portless handle walk"))
    observe = native._observe_windows if platform == "windows" else native._observe_posix
    if ending == "ready":
        observe(child, config, cancelled)
    else:
        reason = {"deadline": "timed out|never answered", "interrupt": "interrupted",
                  "exit": "exited before acknowledgement"}[ending]
        with pytest.raises(native.NativeSpawnError, match=reason):
            observe(child, config, cancelled)


@pytest.mark.parametrize("platform", ["posix", "windows"])
def test_real_port_observers_refuse_listener_fallback(monkeypatch, platform):
    now = [100.0]
    monkeypatch.setattr(native, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda t: now.__setitem__(0, now[0] + t)))
    monkeypatch.setattr(native, "_listener_ready", lambda *a, **kw: pytest.fail("listener fallback"))
    monkeypatch.setattr(native, "_opened", lambda *a: False)
    child = SimpleNamespace(pid=1234, alive=lambda: True, _process=None, _win_entry=object())
    def walk(entries, devices, *, deadline, cancelled):
        assert deadline == 112 and not cancelled()
        return winproc.DeviceHolders({child.pid: winproc.DeviceWalk()}, "complete")
    monkeypatch.setattr(winproc, "device_holders", walk)
    config = dict(argv=["rigctld", "-m1", "-rCOM41"], nodes=("device",),
                  port="COM41", audio=False, listener=None)
    observe = native._observe_windows if platform == "windows" else native._observe_posix
    with pytest.raises(native.NativeSpawnError, match="timed out|never opened COM41"):
        observe(child, config, lambda: False)


@pytest.fixture
def dummy_rigctld_argv():
    executable = shutil.which("rigctld")
    if executable is None:
        pytest.skip("portless native regression requires rigctld")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    hermetic.guard.own_port(port)
    return [executable, "-P", "NONE", "-m", "1", "--set-conf=ptt_type=None",
            "-T", "127.0.0.1", "-t", str(port)]


@pytest.mark.wall_clock
def test_portless_dummy_rigctld_acknowledged_by_listener(owned, children, dummy_rigctld_argv):
    # No long_lived flag: the native layer must recognize this daemon itself.
    child = native.spawn_native(dummy_rigctld_argv, claim_fd=owned)
    children.append(child)
    assert child.alive()
    assert native._listener_ready(("127.0.0.1", int(dummy_rigctld_argv[9])),
        deadline=time.monotonic() + 1, cancelled=lambda: False)
    assert records() == []
    assert mutex_available()


@pytest.mark.wall_clock
def test_listening_rigctld_without_configured_device_is_refused(
        owned, children, dummy_rigctld_argv, tmp_path):
    port = tmp_path / "unopened-port"
    port.touch()
    # Dummy Hamlib listens but ignores -r; configuring a port still requires its open.
    argv = [*dummy_rigctld_argv, "-r", str(port)]
    endpoint = ("127.0.0.1", int(argv[9]))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(native.spawn_native, argv, claim_fd=owned)
        try:
            wait_for(lambda: native._listener_ready(endpoint,
                deadline=time.monotonic() + .2, cancelled=lambda: False))
        finally:
            with pytest.raises(native.NativeSpawnError, match="timed out after 12 s") as failure:
                future.result(timeout=20)
            children.append(failure.value.child)
    assert not failure.value.child.alive()
    assert mutex_available()


def test_linux_descriptor_observation(tmp_path, monkeypatch):
    (tmp_path / "3").symlink_to(tmp_path / "node")
    (tmp_path / "4").symlink_to(tmp_path / "other")
    original = Path.iterdir
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "iterdir", lambda path: original(tmp_path))
    assert native._opened(12, [str(tmp_path / "node")])
    assert not native._opened(12, [str(tmp_path / "absent")])


def real_descriptor_observation(tmp_path):
    path = (tmp_path / "node").resolve()
    path.touch()
    # The child acknowledges each stage over stdout and holds the file open
    # until stdin closes. No observer, /proc, or libproc calls are mocked.
    with subprocess.Popen(command(
        "import sys; print('ready',flush=True); sys.stdin.buffer.read(1); "
        f"f=open({str(path)!r},'rb'); print('opened',flush=True); "
        "sys.stdin.buffer.read()"), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            assert __import__('select').select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline() == b"ready\n"
            assert not native._opened(child.pid, [str(path)])
            child.stdin.write(b"x")
            child.stdin.flush()
            assert __import__('select').select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline() == b"opened\n"
            assert native._opened(child.pid, [str(path)])
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc descriptor observation requires Linux")
def test_linux_real_descriptor_observation(tmp_path):
    real_descriptor_observation(tmp_path)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc descriptor observation requires macOS")
def test_darwin_real_descriptor_observation(tmp_path):
    real_descriptor_observation(tmp_path)


@pytest.mark.parametrize("timeout", [None, 0, -1, 31, float("inf"), float("nan")])
def test_shell_requires_bounded_one_shot_timeout(owned, timeout):
    args = SimpleNamespace(timeout=timeout, argv=command("pass"), fd=owned.fd,
                           cleanup=None, long_lived=False, device=None)
    with pytest.raises(claim.ClaimError, match="timeout"):
        native.shell_spawn(args)


@pytest.mark.parametrize("verb", ["spawn", "claim_spawn"])
def test_shell_one_shot_exit_and_output(owned, verb, capfd):
    result = claim.main([verb, "--fd", str(owned.fd), "--timeout", "3", "--",
                         *command("import sys; print('native output'); sys.exit(3)")])
    assert result == 3
    assert "native output" in capfd.readouterr().out
    assert mutex_available()


def test_shell_timeout_escalates_and_verifies(owned):
    result = claim.main(["spawn", "--fd", str(owned.fd), "--timeout", ".3", "--",
                         *command("import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(20)")])
    assert result == 124
    assert mutex_available()


def test_one_shot_caller_death_before_open(owned, children, tmp_path):
    pidfile = tmp_path / "child-pid"
    release = tmp_path / "release"
    opened = tmp_path / "opened"
    argv = command(
        f"import os,time; open({str(pidfile)!r},'w').write(str(os.getpid()))\n"
        f"while not os.path.exists({str(release)!r}): time.sleep(.01)\n"
        f"f=open({str(opened)!r},'w'); time.sleep(20)")
    launcher = subprocess.Popen(command(
        "import os,time; from hfmodem.core.native import spawn_native; "
        f"spawn_native({argv!r},claim_fd={owned.fd}); time.sleep(20)"),
        pass_fds=(owned.fd,))
    try:
        wait_for(lambda: pidfile.exists() and pidfile.read_text())
        pid = int(pidfile.read_text())
        child = native.NativeChild(pid, claim.process_started(pid), None, None, None)
        children.append(child)
        launcher.kill()
        launcher.wait(timeout=5)
        assert not mutex_available()
        assert not opened.exists()
        release.touch()
        wait_for(opened.exists)
        assert child.alive()
        assert not mutex_available()
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait(timeout=5)


@pytest.mark.parametrize("point, locked", [
    ("native_before_child_publication", True),
    ("native_after_acknowledgement", False),
])
def test_supervisor_killed_at_publication_and_after_ack(owned, children, tmp_path, monkeypatch, point, locked):
    supervise_observer(monkeypatch, timeout=5)
    barriers = tmp_path / "barriers"
    barriers.mkdir()
    (barriers / point).touch()
    log = tmp_path / "events"
    monkeypatch.setenv("HFMODEM_COEXIST_BARRIERS", str(barriers))
    monkeypatch.setenv("HFMODEM_COEXIST_LOG", str(log))
    code = "import time; time.sleep(20)" if locked else (
        "import os,time; os.write(1,b'audio'); time.sleep(20)")
    with ThreadPoolExecutor() as pool:
        future = pool.submit(native.spawn_native,
            audio_command(tmp_path, code), claim_fd=owned)
        wait_for((barriers / (point + ".reached")).exists)
        events = [json.loads(line) for line in log.read_text().splitlines()]
        spawned = next(event for event in events if event["event"] == "native_spawn")
        child = native.NativeChild(spawned["child_pid"], spawned["child_started"], None, None, None)
        children.append(child)
        if locked:
            assert "child_pid" not in json.loads(records()[0].read_text())
        else:
            assert records() == []
        os.kill(spawned["pid"], signal.SIGKILL)
        with pytest.raises(native.NativeSpawnError, match="without acknowledgement"):
            future.result(timeout=8)
    assert child.alive()
    assert mutex_available() is not locked


def test_failed_termination_never_unlocks_or_removes_diagnostics(owned, monkeypatch):
    retained = []
    child = SimpleNamespace(pid=12345, started="fake-12345", alive=lambda: True)
    def start(argv, claim_fd, hold_fd, cleanup, streams):
        retained.append(os.dup(hold_fd))
        return child
    monkeypatch.setattr(native, "_start", start)
    monkeypatch.setattr(native, "_opened", lambda *a: False)
    monkeypatch.setattr(native, "_end", lambda child: False)
    monkeypatch.setattr(native, "OPEN_TIMEOUT_S", 0)
    monkeypatch.setattr(signal, "signal", lambda *a: None)
    read, write = os.pipe()
    try:
        config = dict(claim=owned.fd, argv=["fake-native"], streams=(None,) * 3,
                      status=write, nodes=["/fake"], audio=False)
        assert native._supervise(config) == 1
        assert not mutex_available()
        assert len(records()) == 1
        result = json.loads(os.read(read, 16384))
        assert "termination unresolved" in result["error"]
        assert result["pid"] == child.pid
    finally:
        os.close(read)
        os.close(write)
        for fd in retained:
            os.close(fd)
    assert mutex_available()


def test_shell_long_lived_stdio_and_bookkeeping(owned, children, tmp_path, monkeypatch, capfd):
    supervise_observer(monkeypatch, observe=True)
    node = tmp_path / "fake-cat"
    result = claim.main(["spawn", "--fd", str(owned.fd), "--long-lived", "--device", str(node), "--",
                        *command(f"import os,time; f=open({str(node)!r},'w'); "
                                 "os.write(2,b'native stderr\\n'); time.sleep(20)")])
    captured = capfd.readouterr()
    line = next(line for line in captured.out.splitlines() if line.startswith("CLAIM NATIVE "))
    _, _, pid, started = line.split()
    child = native.NativeChild(int(pid), started, None, None, None)
    children.append(child)
    assert result == 0
    assert "native stderr" in captured.err
    assert child.alive()
    assert mutex_available()


def test_native_fd_inventory_excludes_launchers_mutex(owned, children, tmp_path):
    launch = claim.inherited(owned, launch=True)
    os.set_inheritable(launch.fd, True)
    sentinel = tmp_path / "sentinel"
    fd = os.open(sentinel, os.O_RDWR | os.O_CREAT, 0o600)
    os.set_inheritable(fd, True)
    probe = (
        "import os,json,fcntl,sys; rows=[]\n"
        "for fd in range(3,256):\n"
        " try:\n"
        "  st=os.fstat(fd); rows.append([fd,st.st_dev,st.st_ino,os.lseek(fd,0,os.SEEK_CUR)])\n"
        " except OSError: pass\n"
        "print(json.dumps(rows),flush=True); sys.stdin.read(1)"
    )
    try:
        child = native.spawn_native(command(probe), claim_fd=owned)
        children.append(child)
        rows = json.loads(child.stdout.readline())
        inode = claim.mutex_path().stat()
        mutex_rows = [r for r in rows if r[1:3] == [inode.st_dev, inode.st_ino]]
        assert len(mutex_rows) == 1
        assert mutex_rows[0][3] == 0
        assert not any(r[2] == sentinel.stat().st_ino and r[1] == sentinel.stat().st_dev for r in rows)
        launch.failed()
        assert not mutex_available()
    finally:
        launch.failed()
        os.close(fd)


def test_supervisor_killed_during_failed_termination(owned, children, tmp_path, monkeypatch):
    supervise_observer(monkeypatch, timeout=.3)
    barriers = tmp_path / "barriers"
    barriers.mkdir()
    (barriers / "native_after_term").touch()
    monkeypatch.setenv("HFMODEM_COEXIST_BARRIERS", str(barriers))
    with ThreadPoolExecutor() as pool:
        future = pool.submit(native.spawn_native,
            audio_command(tmp_path, "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(20)"),
            claim_fd=owned)
        wait_for((barriers / "native_after_term.reached").exists)
        path = records()[0]
        child = record_child(path)
        children.append(child)
        os.kill(json.loads(path.read_text())["pid"], signal.SIGKILL)
        with pytest.raises(native.NativeSpawnError, match="without acknowledgement"):
            future.result(timeout=8)
    (barriers / "native_after_term.release").touch()
    assert child.alive()
    assert not mutex_available()
    assert path.exists()


def test_silent_capture_hits_twelve_second_open_bound(owned, tmp_path):
    before = time.monotonic()
    with pytest.raises(native.NativeSpawnError, match="timed out after 12 s") as exc:
        native.spawn_native(audio_command(tmp_path, "import time; time.sleep(25)"), claim_fd=owned)
    try:
        assert 12 <= time.monotonic() - before < 22
        assert not exc.value.child.alive()
        assert mutex_available()
        assert records() == []
    finally:
        for pipe in (exc.value.child.stdin, exc.value.child.stdout, exc.value.child.stderr):
            pipe.close()


@pytest.mark.parametrize("entry", ["spawn_native", "_spawn_native", "shell_spawn"])
def test_windows_shell_and_cleanup_refuse_before_open_or_spawn(monkeypatch, entry):
    monkeypatch.setattr(native, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(native, "_start", lambda *a, **k: pytest.fail("native spawn"))
    monkeypatch.setattr(claim, "inherited", lambda *a, **k: pytest.fail("claim admission"))
    monkeypatch.setattr(claim, "verify_cleanup", lambda *a, **k: pytest.fail("cleanup admission"))
    with pytest.raises(claim.ClaimError, match="native launch from the shell is not supported on Windows"):
        if entry == "shell_spawn":
            native.shell_spawn(None)
        else:
            getattr(native, entry)([], claim_fd=-1, cleanup_fd=8)


@pytest.mark.parametrize("failure", ["exited", "inspection", "original launch failure"])
def test_windows_observation_failure_uses_pinned_owned_child(monkeypatch, failure):
    from hfmodem.core import winownership
    monkeypatch.setattr(native, "os", SimpleNamespace(**(vars(os) | {"name": "nt"})))
    monkeypatch.setattr(native, "_observation", lambda *args: native._Observation((), None, True))
    stopped, closed, published = [], [], []
    entry = winproc.Pinned(101, 1234, "win:1", "capture.exe")
    owner = SimpleNamespace(retired=False)
    process = SimpleNamespace(_hfhost_child=owner, poll=lambda: None)
    monkeypatch.setattr(winclaim, "duplicate", lambda handle: handle + 100)
    monkeypatch.setattr(winclaim, "close_handle", closed.append)
    monkeypatch.setattr(winproc, "_pin", lambda *a: pytest.fail("re-pinned owned child"))
    monkeypatch.setattr(winproc, "open", lambda *a, **kw: pytest.fail("looked up child by PID"))
    monkeypatch.setattr(claim, "spawn", lambda *a, **kw: pytest.fail("obsolete supervisor spawn"))
    child = native.NativeChild(entry.pid, entry.started, None, None, None, process,
                               _win_entry=entry)
    monkeypatch.setattr(native, "_start_windows", lambda *a, **kw: child)
    def observe(actual, config, cancelled):
        assert actual is child and actual._win_entry.handle == 201
        raise native.NativeSpawnError(failure, actual)
    monkeypatch.setattr(native, "_observe_windows", observe)
    def stop(actual, grace):
        assert actual is process and grace == native.REAP_GRACE_S
        assert child._win_entry.identity == (1234, "win:1")
        stopped.append(actual)
        owner.retired = True
        return SimpleNamespace(forced=False)
    monkeypatch.setattr(winownership, "stop", stop)
    def publish(actual):
        assert owner.retired and actual is child._win_entry
        published.append(actual.identity)
    monkeypatch.setattr(winownership, "record_exit", publish)
    try:
        with pytest.raises(native.NativeSpawnError, match=failure) as raised:
            native._spawn_windows(["capture"], claim_fd=object(), cleanup_fd=None,
                                  long_lived=True, device=None, streams=None, own_session=False)
        assert raised.value.child is child
        assert stopped == [process] and published == [(1234, "win:1")]
        # NativeChild owns its duplicate; it must not close the lender's pin.
        assert entry.handle == 101 and closed == []
    finally:
        child._win_entry.close()
        entry.close()
    assert closed == [201, 101]


@pytest.mark.parametrize('alive,cancelled', [(True, False), (False, False), (True, True)])
def test_windows_acknowledgement_requires_live_uncancelled_owner(monkeypatch, alive, cancelled):
    from hfmodem.core import winownership
    events = []
    descriptor, entry = object(), object()
    child = SimpleNamespace(pid=1234, started='win:1', stdout=None, _win_entry=entry,
                            alive=lambda: alive, _process=SimpleNamespace(poll=lambda: 23))
    monkeypatch.setattr(native, '_start_windows', lambda *a, **kw: child)
    monkeypatch.setattr(native, '_observation', lambda *a: native._Observation((), None, True))
    def observe(actual, config, interrupted):
        assert actual is child and config['output_fd'] is None
        events.append('observed')
    monkeypatch.setattr(native, '_observe_windows', observe)
    def cancellation(actual):
        assert actual is descriptor
        return cancelled
    monkeypatch.setattr(winownership, 'cancelled', cancellation)
    monkeypatch.setattr(winproc, 'advance_launch',
                        lambda actual, phase: events.append((actual, phase)))
    monkeypatch.setattr(native, '_end', lambda actual: events.append(('stop', actual)) or True)
    def launch():
        return native._spawn_windows(['capture'], claim_fd=descriptor, cleanup_fd=None,
                                     long_lived=True, device=None, streams=None, own_session=False)
    if alive and not cancelled:
        assert launch() is child
        assert events == ['observed', (entry, 'acknowledged')]
    else:
        with pytest.raises(native.NativeSpawnError, match='cancelled' if cancelled else 'exit code 23') as raised:
            launch()
        assert raised.value.child is child
        assert events == ['observed', ('stop', child)]


@pytest.mark.parametrize("gone", [False, True])
@pytest.mark.parametrize("observation_error", [False, True])
@pytest.mark.parametrize("stop_error", [False, True])
def test_windows_observation_retains_claim_until_owned_retirement(monkeypatch, gone,
                                                                 observation_error, stop_error):
    from hfmodem.core import winownership
    monkeypatch.setattr(native, "_observation", lambda *args: native._Observation((), None, True))
    events = []
    entry = SimpleNamespace(close=lambda: events.append("closed"))
    owner = SimpleNamespace(retired=False, retirement_started=False)
    process = SimpleNamespace(_hfhost_child=owner, _hfmodem_launch_entry=entry)
    # Build a synthetic already-pinned owner without calling the Win32 API.
    child = native.NativeChild(1234, "win:1", None, None, None)
    monkeypatch.setattr(native, "os", SimpleNamespace(**(vars(os) | {"name": "nt"})))
    child._process, child._win_entry = process, entry
    retained = os.open(os.devnull, os.O_RDONLY)
    owners = {1: ((1, 2, 3), retained, SimpleNamespace(child=owner))}
    owner.proc = process
    monkeypatch.setattr(winownership, "_owners", owners)
    monkeypatch.setattr(native, "_start_windows", lambda *a, **kw: child)
    def observe(actual, config, cancelled):
        assert actual is child and owners
        raise native.NativeSpawnError("original observation failure" if observation_error
                                      else "child exited before acknowledgement", child)
    monkeypatch.setattr(native, "_observe_windows", observe)
    def stop(grace, reap_timeout, **options):
        assert grace == native.REAP_GRACE_S and reap_timeout == native.KILL_WAIT_S
        assert options == dict(request=None, declared=True)
        assert owners and os.fstat(retained)
        owner.retirement_started = True
        events.append("stop")
        if stop_error or not gone:
            raise RuntimeError("termination unresolved; PTT unconfirmed")
        owner.retired = True
        return SimpleNamespace(forced=True)
    owner.stop = stop
    monkeypatch.setattr(winownership, "record_exit", lambda actual: events.append("exited"))
    try:
        with pytest.raises(native.NativeSpawnError) as raised:
            native._spawn_windows(["capture"], claim_fd=object(), cleanup_fd=None,
                                  long_lived=True, device=None, streams=None, own_session=False)
        assert raised.value.child is child
        assert str(raised.value).startswith("original observation failure" if observation_error
                                            else "child exited before acknowledgement")
        assert owner.retirement_started
        if stop_error or not gone:
            assert "retirement unresolved" in str(raised.value)
            assert owners and not owner.retired and os.fstat(retained)
            assert events == ["stop"]
        else:
            assert not owners and owner.retired
            with pytest.raises(OSError):
                os.fstat(retained)
            assert events == ["stop", "closed", "exited"]
    finally:
        if owners:
            os.close(retained)


def test_windows_pinned_child_duplicate_failure_keeps_borrowed_entry(monkeypatch):
    monkeypatch.setattr(native, "os", SimpleNamespace(name="nt"))
    entry = winproc.Pinned(101, 1234, "win:1", "python.exe")
    def fail(handle):
        raise claim.ClaimError("duplicate failed")
    monkeypatch.setattr(winclaim, "duplicate", fail)
    monkeypatch.setattr(winclaim, "close_handle", lambda *a: pytest.fail("closed borrowed entry"))
    with pytest.raises(claim.ClaimError, match="duplicate failed"):
        native.NativeChild(entry.pid, entry.started, None, None, None, _win_entry=entry)
    assert entry.handle == 101


@pytest.mark.parametrize("outcome", ["unavailable", "message", "walk", "found", "raised", "audio"])
def test_windows_observation_exit_during_inspection_precedes_walk_result(monkeypatch, outcome):
    running = [True]
    child = SimpleNamespace(pid=1234, _win_entry=object(), alive=lambda: running[0],
                            _process=SimpleNamespace(poll=lambda: 23))
    def inspect(*args, **kwargs):
        running[0] = False
        if outcome in ("raised", "audio"):
            raise claim.ClaimError("inspection failed")
        if outcome == "unavailable":
            return winproc.DeviceHolders({}, "unavailable", "inspection unavailable")
        if outcome == "message":
            return winproc.DeviceHolders({}, "incomplete", "inspection failed")
        walk = (winproc.DeviceWalk(message="cannot inspect pid 1234 (rigctl.exe)")
                if outcome == "walk" else winproc.DeviceWalk(frozenset({"COM41"})))
        return winproc.DeviceHolders({child.pid: walk}, "incomplete")
    monkeypatch.setattr(winproc, "device_holders", inspect)
    monkeypatch.setattr(native, "_output_ready", inspect)
    config = dict(argv=["rigctl.exe"], audio=outcome == "audio", port="COM41",
                  nodes=[r"\Device\test"], output_fd=None, output=None)
    with pytest.raises(native.NativeSpawnError,
                       match=r"exited before acknowledgement \(exit code 23\)") as failure:
        native._observe_windows(child, config, lambda: False)
    assert failure.value.child is child


@pytest.mark.parametrize("error", ["OSError", "PermissionError"])
def test_owner_registration_failure_reports_spawn_failure(owned, children, tmp_path, monkeypatch, error):
    supervise_observer(monkeypatch, registration_error=error)
    with pytest.raises(native.NativeSpawnError, match="owner watchdog") as failure:
        child = native.spawn_native(audio_command(tmp_path,
            "import os,time; os.write(1,b'x'); time.sleep(20)"), claim_fd=owned)
        children.append(child)
    assert failure.value.child is not None
    assert failure.value.child.wait_gone(5)


@pytest.mark.parametrize("gone", [False, True])
def test_owner_birth_identity_mismatch_ends_child(owned, children, tmp_path, monkeypatch, gone):
    if gone:
        supervise_observer(monkeypatch, owner_gone=True)
    else:
        monkeypatch.setenv("HFMODEM_OWNER_STARTED", "a previous incarnation")
    with pytest.raises(native.NativeSpawnError, match="owner watchdog") as failure:
        child = native.spawn_native(audio_command(tmp_path,
            "import os,time; os.write(1,b'x'); time.sleep(20)"), claim_fd=owned)
        children.append(child)
    assert failure.value.child is not None
    assert failure.value.child.wait_gone(5)


def test_owner_without_birth_identity_refuses_before_spawn(owned, tmp_path, monkeypatch):
    monkeypatch.delenv("HFMODEM_OWNER_STARTED")
    monkeypatch.setattr(native, "_helper", lambda *a, **kw: pytest.fail("spawned without owner identity"))
    with pytest.raises(native.NativeSpawnError, match="HFMODEM_OWNER_STARTED"):
        native.spawn_native(audio_command(tmp_path, "raise RuntimeError('must not run')"), claim_fd=owned)


@pytest.mark.parametrize("backend", ["kqueue", "pidfd"])
@pytest.mark.parametrize("identity_error", [False, True])
def test_owner_watch_registration_precedes_identity_check_and_closes_handles(monkeypatch, backend, identity_error):
    events = []
    with monkeypatch.context() as patch:
        if backend == "kqueue":
            class Queue:
                def control(self, changes, *args):
                    events.append("register" if changes else "wait")
                def close(self):
                    events.append("close")
            patch.setattr(native.select, "kqueue", Queue, raising=False)
            patch.setattr(native.select, "kevent", lambda pid, **kw: pid, raising=False)
            for name in ("KQ_FILTER_PROC", "KQ_EV_ADD", "KQ_EV_ONESHOT", "KQ_NOTE_EXIT"):
                patch.setattr(native.select, name, 1, raising=False)
        else:
            patch.delattr(native.select, "kqueue", raising=False)
            patch.setattr(native.os, "pidfd_open", lambda pid: events.append("register") or pid, raising=False)
            patch.setattr(native.os, "close", lambda fd: events.append("close"))
            patch.setattr(native.select, "select", lambda *a: events.append("wait"))
        def identity():
            assert events == ["register"] * 2
            events.append("identity")
            if identity_error:
                raise OSError("owner gone")
        if identity_error:
            with pytest.raises(OSError, match="owner gone"):
                native._wait_for_exit(123, 456, ready=identity)
        else:
            native._wait_for_exit(123, 456, ready=identity)
    assert ("wait" in events) is not identity_error
    assert events.count("close") == (1 if backend == "kqueue" else 2)


def zombie(pid):
    if sys.platform == "linux":
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    return subprocess.run(["/bin/ps", "-p", str(pid), "-o", "stat="],
                          capture_output=True, text=True).stdout.startswith("Z")


@pytest.mark.parametrize("gone", ["child", "child-identity", "owner"])
def test_owner_wait_on_an_exited_unreaped_process(gone):
    with subprocess.Popen([sys.executable, "-c", ""]) as process:
        wait_for(lambda: zombie(process.pid))
        calls = []
        def ready():
            calls.append("ready")
            if gone == "child-identity":
                raise native.NativeSpawnError("owner identity changed")
        pids = (process.pid, os.getpid()) if gone == "owner" else (os.getpid(), process.pid)
        if gone == "child-identity":
            with pytest.raises(native.NativeSpawnError, match="owner identity"):
                native._wait_for_exit(*pids, ready=ready)
        else:
            native._wait_for_exit(*pids, ready=ready)
        # pidfd_open accepts a zombie owner; the identity check in ready() refuses it.
        kqueue_owner = gone == "owner" and hasattr(native.select, "kqueue")
        assert calls == ([] if kqueue_owner else ["ready"])


def exit_before_acknowledgement(tmp_path, monkeypatch, owned, code, held=None):
    """Spawn an audio child that writes, then exits with `code` while its supervisor waits
    to acknowledge. A `held` node is opened just after the write and before observation."""
    points = ["native_before_acknowledgement"] + (["native_after_child_publication"] if held else [])
    barriers, log, go, emit = (tmp_path / name for name in ("barriers", "events", "go", "emit"))
    barriers.mkdir()
    for point in points:
        (barriers / point).touch()
    monkeypatch.setenv("HFMODEM_COEXIST_BARRIERS", str(barriers))
    monkeypatch.setenv("HFMODEM_COEXIST_LOG", str(log))
    if held:
        supervise_observer(monkeypatch, observe=True, timeout=5)
        observation = native._observation
        monkeypatch.setattr(native, "_observation", lambda argv, device: observation(
            argv, device)._replace(nodes=(str(held),)))
    wait = "while not os.path.exists({!r}): time.sleep(.01)\n"
    ending = f"os.kill(os.getpid(), {-code})" if code < 0 else f"os._exit({code})"
    body = ("import os, time\n" + (wait.format(str(emit)) if held else "")
            + "os.write(1, b'audio')\n" + (f"node = open({str(held)!r}, 'w')\n" if held else "")
            + wait.format(str(go)) + ending)
    reached = lambda point: wait_for((barriers / (point + ".reached")).exists, timeout=20)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(native.spawn_native, audio_command(tmp_path, body), claim_fd=owned)
        if held:
            # Output and the held node are both in place before the first observation.
            reached(points[1])
            emit.touch()
            wait_for(held.exists)
            (barriers / (points[1] + ".release")).touch()
        reached(points[0])
        spawned = next(json.loads(line) for line in log.read_text().splitlines()
                       if json.loads(line)["event"] == "native_spawn")
        go.touch()
        wait_for(lambda: zombie(spawned["child_pid"]))
        (barriers / (points[0] + ".release")).touch()
        return future.result(timeout=20)


@pytest.mark.parametrize("held", [False, True], ids=["pipe", "held-node"])
@pytest.mark.parametrize("code", [0, 3, -signal.SIGTERM])
def test_child_exit_between_output_and_acknowledgement(owned, children, tmp_path, monkeypatch, code, held):
    child = exit_before_acknowledgement(tmp_path, monkeypatch, owned, code,
                                        held=tmp_path / "pcm" if held else None)
    children.append(child)
    assert child.returncode == code
    assert not child.alive()
    assert child.stdout.read() == b"audio"


def test_child_exit_before_output_is_not_acknowledged(owned, tmp_path):
    with pytest.raises(native.NativeSpawnError, match="exited before acknowledgement"):
        native.spawn_native(audio_command(tmp_path, "import os; os._exit(0)"), claim_fd=owned)


def test_exited_child_still_needs_its_owner(owned, tmp_path, monkeypatch):
    monkeypatch.setenv("HFMODEM_OWNER_STARTED", "a previous incarnation")
    with pytest.raises(native.NativeSpawnError, match="owner identity changed") as failure:
        exit_before_acknowledgement(tmp_path, monkeypatch, owned, 0)
    assert failure.value.child is not None
    assert not failure.value.child.alive()


def test_lost_supervisor_during_owner_readiness_ends_child(tmp_path):
    marker, release = tmp_path / 'watching', tmp_path / 'release'
    child = subprocess.Popen(command('import sys; sys.stdin.read()'), stdin=subprocess.PIPE)
    setup = f'''
import os, time
from pathlib import Path
from hfmodem.core import native

def wait(*pids, ready):
    Path({str(marker)!r}).touch()
    while not Path({str(release)!r}).exists():
        time.sleep(.01)
    ready()

native._wait_for_exit = wait
native._owner_watchdog(native.NativeChild({child.pid}, {claim.process_started(child.pid)!r}, None, None, None),
                       {os.getpid()}, {claim.process_started(os.getpid())!r})
'''
    supervisor = subprocess.Popen(command(setup), stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 50
        while not marker.exists():
            assert supervisor.poll() is None
            assert time.monotonic() < deadline
            time.sleep(.01)
        supervisor.kill()
        supervisor.wait(timeout=5)
        release.touch()
        assert child.wait(timeout=5) is not None
    finally:
        release.touch()
        for process in (supervisor, child):
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        child.stdin.close()


def test_namespace_linux_owner_token_allows_supervised_launch(tmp_path, monkeypatch, request, children):
    token = 'linux:00000000-0000-0000-0000-000000000000:12345'
    started = claim.process_started
    monkeypatch.setattr(claim, 'process_started', lambda pid:
                        token if pid == os.getpid() else started(pid))
    inner = tmp_path / 'linux-namespace'
    inner.mkdir()
    namespace.__wrapped__(inner, monkeypatch, request)
    supervise_observer(monkeypatch, owner_started=token)
    held = claim.acquire('test', 'linux-owner')
    try:
        child = native.spawn_native(audio_command(inner,
            "import os,time; os.write(1,b'x'); time.sleep(20)"), claim_fd=held)
        children.append(child)
        assert child.alive()
    finally:
        claim.release(held)
