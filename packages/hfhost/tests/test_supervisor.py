# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""ModemProcess and Supervisor: spawn, restart policy, circuit breaker,
spawn_group refcounting, kill_and_respawn, probes, idle recycle."""

import contextlib
import functools
import inspect
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

import pytest


if os.name == "nt":
    import _winapi

from hfhost.config import ModemConfig, Quirks, SpawnGroupConfig
from hfhost._lifecycle_worker import worker as lifecycle_worker
from hfhost.supervisor import (
    _MODEM_UNKEY_BUDGET_S,
    _UNKEY_GRACE_S,
    ModemProcess,
    SpawnError,
    Supervisor,
    probe,
)

SLEEPER = (sys.executable, "-c", "import time; time.sleep(60)")
FAST_EXIT = (sys.executable, "-c", "import sys; sys.exit(1)")

FAST = dict(fast_fail_s=5.0, breaker_threshold=3, down_retry_s=0.3,
            backoff_initial_s=0.01, backoff_max_s=0.03)


def wait_for(pred, timeout=3.0, step=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


# -- ModemProcess ------------------------------------------------------------

def test_spawn_alive_stop(tmp_path):
    p = ModemProcess("s", SLEEPER, log_path=str(tmp_path / "s.log"))
    p.start()
    try:
        assert p.alive
        assert p.state == "running"
        assert os.path.exists(tmp_path / "s.log")
    finally:
        p.stop()
    assert not p.alive
    assert p.state == "stopped"


def test_spawn_failure_raises(tmp_path):
    from hfmodem.tests import hermetic
    hermetic.guard.admit(["/nonexistent/definitely-not-a-binary"], os.environ)
    p = ModemProcess("bad", ("/nonexistent/definitely-not-a-binary",),
                     log_path=str(tmp_path / "bad.log"))
    with pytest.raises(SpawnError):
        p.start()


def test_log_output_and_rotation(tmp_path):
    log = tmp_path / "echo.log"
    with open(log, "wb") as fh:                  # oversized pre-existing log
        fh.seek(6 * 1024 * 1024 - 1)
        fh.write(b"\0")
    p = ModemProcess("e", (sys.executable, "-c", "print('hello-from-modem')"),
                     log_path=str(log))
    p.start()
    assert wait_for(lambda: not p.alive)
    p.stop()
    assert os.path.exists(str(log) + ".1")       # rotated
    assert wait_for(lambda: b"hello-from-modem" in open(log, "rb").read())


def test_restart_backoff_and_circuit_breaker(tmp_path):
    p = ModemProcess("f", FAST_EXIT, log_path=str(tmp_path / "f.log"), **FAST)
    assert wait_for(lambda: (p.ensure_running(), p.state == "down")[1])
    assert not p.ensure_running()                # down: slow-retry gate holds
    assert p.state == "down"
    time.sleep(0.35)                             # past down_retry_s: half-open
    p.ensure_running()
    assert wait_for(lambda: (p.ensure_running(), p.state == "down")[1], 2.0)
    p.stop()


def test_breaker_resets_on_healthy_uptime(tmp_path):
    p = ModemProcess("h", SLEEPER, log_path=str(tmp_path / "h.log"),
                     fast_fail_s=0.05, breaker_threshold=3,
                     down_retry_s=60.0, backoff_initial_s=0.01,
                     backoff_max_s=0.03)
    p._fast_fails = 2                            # one fast failure from DOWN
    p.start()
    try:
        time.sleep(0.1)                          # uptime beyond fast_fail_s
        assert p.ensure_running()
        assert p._fast_fails == 0                # healthy uptime resets breaker
    finally:
        p.stop()


def test_kill_and_respawn(tmp_path):
    p = ModemProcess("k", SLEEPER, log_path=str(tmp_path / "k.log"), **FAST)
    p.start()
    try:
        pid1 = p.pid
        p.kill_and_respawn()
        assert p.alive
        assert p.pid != pid1
        assert p.state == "running"
    finally:
        p.stop()


_KEYED_MODEM_SRC = (
    "import os, signal, sys, time\n"
    "def unkey(*_):\n"
    "    time.sleep(float(sys.argv[3]))\n"           # the ladder, against a mute rig
    "    open(sys.argv[1], 'w').write('down')\n"     # stands in for the ioctl
    "    raise SystemExit(0)\n"
    "signal.signal(signal.SIGTERM,\n"
    "              signal.SIG_IGN if sys.argv[2] == 'deaf' else unkey)\n"
    "if os.name == 'nt':\n"
    "    from hfmodem.core import winproc\n"
    "    winproc.declare_grace(7.0)\n"
    "    winproc.install_channels()\n"
    "open(sys.argv[1] + '.up', 'w').write(str(os.getpid()))\n"
    "while True: time.sleep(0.02)\n"
)


def keyed_modem(marker, *, deaf: bool = False, unkey_s: float = 0.0):
    """A modem that drops its key on SIGTERM, leaving `marker` behind — or one
    that has stopped listening for signals at all. Signalled before its handler
    is installed, either one dies on the default disposition and proves nothing,
    so it writes `<marker>.up` once it is listening. `unkey_s` is how long it
    spends with the key still down before the marker appears."""
    return (sys.executable, "-c", _KEYED_MODEM_SRC, str(marker),
            "deaf" if deaf else "unkeys", str(unkey_s))


@pytest.mark.realtime
def test_kill_and_respawn_lets_a_keyed_modem_unkey_first(tmp_path):
    """A recycle fires when the modem is presumed unresponsive, which is when
    it is likeliest to be stuck mid-transmit rather than idle — and SIGKILL is
    the one signal it cannot unkey through. So the recycle signals first, and
    a modem that answers is not made to wait out the grace to prove it."""
    marker, up = tmp_path / "unkeyed", tmp_path / "unkeyed.up"
    p = ModemProcess("k", keyed_modem(marker), log_path=str(tmp_path / "k.log"),
                     **FAST)
    p.start()
    try:
        assert wait_for(up.exists)
        pid = p.pid
        started = time.monotonic()
        p.kill_and_respawn()
        assert marker.exists(), "recycled the modem without letting it unkey"
        assert time.monotonic() - started < 1.0
        assert p.alive and p.pid != pid
    finally:
        p.stop()


@pytest.mark.realtime
def test_kill_and_respawn_insists_when_the_modem_ignores_sigterm(tmp_path):
    """The grace is an opportunity, not a promise to wait: a modem that will
    not take the signal is killed and replaced anyway, and does not survive the
    recycle that was meant to end it."""
    marker, up = tmp_path / "unkeyed", tmp_path / "unkeyed.up"
    p = ModemProcess("d", keyed_modem(marker, deaf=True),
                     log_path=str(tmp_path / "d.log"), **FAST)
    p.start()
    try:
        assert wait_for(up.exists)
        old = p._proc
        started = time.monotonic()
        p.kill_and_respawn(grace=0.3)
        assert time.monotonic() - started >= 0.3
        assert not marker.exists()
        assert wait_for(lambda: old.poll() is not None)
        assert p.alive and p.pid != old.pid
    finally:
        p.stop(term_timeout_s=0.3)


@pytest.mark.realtime
def test_the_grace_covers_a_modem_spending_its_unkey_budget(tmp_path):
    """A modem asking a slow or silent rigctld spends seconds with the key still
    down; SIGKILL landing inside that window leaves the carrier up with nothing
    running to drop it. How fast a healthy child exits is a different quantity
    and cannot size this."""
    marker, up = tmp_path / "unkeyed", tmp_path / "unkeyed.up"
    p = ModemProcess("slow", keyed_modem(marker, unkey_s=3.0),
                     log_path=str(tmp_path / "slow.log"), **FAST)
    p.start()
    try:
        assert wait_for(up.exists)
        pid = p.pid
        p.kill_and_respawn()
        assert marker.exists(), "SIGKILLed mid-unkey"
        assert p.alive and p.pid != pid
    finally:
        p.stop()


def test_neither_stop_nor_recycle_undercuts_the_unkey_budget():
    """The two waits are the modem's unkey ladder plus room to exit, not two
    numbers that happen to be ordered."""
    assert _UNKEY_GRACE_S > _MODEM_UNKEY_BUDGET_S
    for fn, arg in ((ModemProcess.stop, "term_timeout_s"),
                    (ModemProcess.kill_and_respawn, "grace")):
        assert inspect.signature(fn).parameters[arg].default >= _UNKEY_GRACE_S, fn


_GRANDCHILD_SRC = (
    "import subprocess, sys, time\n"
    "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
    "open(sys.argv[1], 'w').write(str(gc.pid))\n"
    "time.sleep(30)\n"
)
_GRANDCHILD_SRC_IGNORE_TERM = "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + _GRANDCHILD_SRC


def _leader_with_pipe_holding_grandchild(tmp_path, name, ignore_term=False):
    """A process whose stdout is a pipe, that forks a grandchild inheriting
    that same fd and outlives it. Killing the leader alone never makes the
    pipe's read end see EOF. Returns the leader and what ends the grandchild."""
    pidfile = tmp_path / f"{name}.pid"
    src = _GRANDCHILD_SRC_IGNORE_TERM if ignore_term else _GRANDCHILD_SRC
    proc = subprocess.Popen([sys.executable, "-c", src, str(pidfile)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)
    assert wait_for(pidfile.exists, timeout=5.0)
    return proc, _ender(int(pidfile.read_text()))


#: OpenProcess access: TerminateProcess, then wait on the handle.
_PROCESS_TERMINATE, _SYNCHRONIZE = 0x0001, 0x00100000


def _ender(pid: int):
    """Teardown for a grandchild nothing holds a Popen for. On Windows the
    handle is taken now, while the pid is certainly that process, so ending it
    later cannot reach whatever has reused the number."""
    if os.name != "nt":
        def end():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        return end
    handle = _winapi.OpenProcess(_PROCESS_TERMINATE | _SYNCHRONIZE, False, pid)
    def end():
        try:
            with contextlib.suppress(PermissionError):   # it has already exited
                _winapi.TerminateProcess(handle, 1)
            _winapi.WaitForSingleObject(handle, 5000)
        finally:
            _winapi.CloseHandle(handle)
    return end


def _reap_leader(proc: subprocess.Popen) -> None:
    """Collect the leader these two tests deliberately wedge.

    `_reap` gives up on the held-open pipe and raises, which is what they are
    proving -- and leaves the leader killed but never waited on. Both then left a
    defunct child of the run behind them, which is the exact shape of the leak
    these tests are about, one level up.
    """
    with contextlib.suppress(OSError):
        proc.stdout.close()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=_REAP_WAIT_S)


#: What the killed leader gets to be collected in, once the grandchild holding its
#: pipe is gone. It is already SIGKILLed by the time this is reached.
_REAP_WAIT_S = 5.0


def _run_bounded(fn, timeout=15.0):
    """Run fn() on a thread and report whether it returned within timeout,
    and any exception it raised. A thread, not the call itself, is what keeps
    a genuine wedge from hanging the suite."""
    result = {}
    def target():
        try:
            fn()
        except BaseException as exc:                # noqa: BLE001
            result["error"] = exc
    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    return not t.is_alive(), result.get("error")


def test_kill_and_respawn_reports_a_grandchild_still_holding_stdout(tmp_path):
    """`_reap` on the recycle's SIGKILL branch, reached by a leader that ignores
    SIGTERM: communicate(timeout=...) bounds a genuinely held-open pipe and
    reports it, which is what stands between today's accidental safety
    (log-file stdout) and a real wedge the day someone switches that redirect
    to PIPE."""
    proc, end_grandchild = _leader_with_pipe_holding_grandchild(tmp_path, "kr",
                                                               ignore_term=True)
    p = ModemProcess("kr", SLEEPER, log_path=str(tmp_path / "kr.log"))
    p._proc = proc
    assert proc.poll() is None, "leader exited before kill_and_respawn ran"
    try:
        returned, error = _run_bounded(lambda: p.kill_and_respawn(grace=0.3))
        assert returned, "kill_and_respawn wedged past its own bound"
        assert isinstance(error, RuntimeError) and "held open" in str(error)
    finally:
        end_grandchild()
        _reap_leader(proc)
        p.stop()


def test_kill_and_respawn_retains_owner_when_the_stop_reports(tmp_path):
    """A held output means retirement is unresolved; retain ownership so a
    replacement cannot race the old tree."""
    proc, end_grandchild = _leader_with_pipe_holding_grandchild(tmp_path, "kb",
                                                               ignore_term=True)
    p = ModemProcess("kb", SLEEPER, log_path=str(tmp_path / "kb.log"))
    p._proc = proc
    try:
        returned, error = _run_bounded(lambda: p.kill_and_respawn(grace=0.3))
        assert returned and isinstance(error, RuntimeError)
        assert p.pid == proc.pid
        assert p.state == "unresolved"
        assert not p.ensure_running()
        with pytest.raises(SpawnError, match="unresolved"):
            p.start()
    finally:
        end_grandchild()
        _reap_leader(proc)
        p.stop()


def test_stop_reports_a_grandchild_still_holding_stdout_after_kill(tmp_path):
    """Same proof against stop()'s SIGKILL fallback: SIGTERM is ignored so the
    grace expires and the kill()/_reap() branch runs."""
    proc, end_grandchild = _leader_with_pipe_holding_grandchild(tmp_path, "st",
                                                               ignore_term=True)
    p = ModemProcess("st", SLEEPER, log_path=str(tmp_path / "st.log"))
    p._proc = proc
    assert proc.poll() is None, "leader exited before stop() ran"
    try:
        returned, error = _run_bounded(lambda: p.stop(term_timeout_s=0.3))
        assert returned, "stop() wedged past its own bound"
        assert isinstance(error, RuntimeError) and "held open" in str(error)
    finally:
        end_grandchild()
        _reap_leader(proc)


def test_idle_recycle_due(tmp_path):
    p = ModemProcess("i", SLEEPER, log_path=str(tmp_path / "i.log"),
                     max_idle_recycle_s=0.1)
    p.start()
    try:
        now = time.monotonic()
        p.note_activity(now)
        assert not p.idle_recycle_due(now + 0.05)
        assert p.idle_recycle_due(now + 0.15)
        p.note_activity(now + 0.2)
        assert not p.idle_recycle_due(now + 0.25)
    finally:
        p.stop()
    assert not p.idle_recycle_due()              # dead process: never due


# -- probe -------------------------------------------------------------------

def _listener():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    s.listen(4)
    return s


def test_probe_paired():
    cmd_srv, data_srv = _listener(), _listener()
    cmd_port = cmd_srv.getsockname()[1]
    data_port = data_srv.getsockname()[1]
    assert probe("127.0.0.1", cmd_port, data_port, timeout=0.5)
    data_srv.close()
    assert not probe("127.0.0.1", cmd_port, data_port, timeout=0.5)
    cmd_srv.close()
    assert not probe("127.0.0.1", cmd_port, data_port, timeout=0.5)


# -- Supervisor --------------------------------------------------------------

@dataclass
class Inventory:
    """The whole of ModemSource — Supervisor is given no more than this."""
    modems: tuple[ModemConfig, ...]
    spawn_groups: tuple[SpawnGroupConfig, ...] = field(default_factory=tuple)

    def modem(self, name: str) -> ModemConfig:
        for m in self.modems:
            if m.name == name:
                return m
        raise KeyError(name)


def make_config(modems, groups=()):
    return Inventory(tuple(modems), tuple(groups))


def test_spawn_group_refcounting(tmp_path):
    group = SpawnGroupConfig(name="pair", spawn=SLEEPER)
    cfg = make_config(
        [ModemConfig(name="A", cmd_port=1, data_port=2, spawn_group="pair"),
         ModemConfig(name="B", cmd_port=3, data_port=4, spawn_group="pair")],
        [group])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    try:
        pa = sup.acquire("A")
        pb = sup.acquire("B")
        assert pa is pb                          # one process fronts both
        assert pa.alive
        pid = pa.pid
        sup.release("A")
        assert pa.alive                          # B still holds it
        assert pa.pid == pid
        sup.release("B")
        assert not pa.alive                      # last holder released
    finally:
        sup.stop_all()


def test_nested_acquire_release_of_one_modem(tmp_path):
    cfg = make_config(
        [ModemConfig(name="m", cmd_port=1, data_port=2, spawn=SLEEPER)])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    try:
        proc = sup.acquire("m")
        assert sup.acquire("m") is proc
        pid = proc.pid
        sup.release("m")
        assert proc.alive                        # the second holder still wants it
        assert proc.pid == pid
        sup.release("m")
        assert not proc.alive
    finally:
        sup.stop_all()


def test_nested_acquire_within_a_spawn_group(tmp_path):
    group = SpawnGroupConfig(name="pair", spawn=SLEEPER)
    cfg = make_config(
        [ModemConfig(name="A", cmd_port=1, data_port=2, spawn_group="pair"),
         ModemConfig(name="B", cmd_port=3, data_port=4, spawn_group="pair")],
        [group])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    try:
        proc = sup.acquire("A")
        sup.acquire("A")
        sup.acquire("B")
        pid = proc.pid
        sup.release("A")
        sup.release("B")
        assert proc.alive                        # A's second acquire outlives B
        assert proc.pid == pid
        sup.release("A")
        assert not proc.alive
    finally:
        sup.stop_all()


def test_unbalanced_release_does_not_underflow(tmp_path):
    cfg = make_config(
        [ModemConfig(name="m", cmd_port=1, data_port=2, spawn=SLEEPER)])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    try:
        proc = sup.acquire("m")
        sup.release("m")
        sup.release("m")                         # stray release: no credit banked
        proc = sup.acquire("m")
        assert proc.alive
        sup.release("m")
        assert not proc.alive
    finally:
        sup.stop_all()


def test_supervisor_start_on_demand_and_respawn(tmp_path):
    cfg = make_config(
        [ModemConfig(name="m", cmd_port=1, data_port=2, spawn=SLEEPER)])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    try:
        assert sup.ensure("m")
        proc = sup.process_for("m")
        assert proc.alive
        pid = proc.pid
        sup.kill_and_respawn("m")
        assert proc.alive
        assert proc.pid != pid
        sup.note_activity("m")
        assert not sup.idle_recycle_due("m")
    finally:
        sup.stop_all()


def test_supervisor_external_modem_uses_probe(tmp_path):
    cmd_srv, data_srv = _listener(), _listener()
    cfg = make_config(
        [ModemConfig(name="ext", cmd_port=cmd_srv.getsockname()[1],
                     data_port=data_srv.getsockname()[1])])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2)
    assert sup.process_for("ext") is None
    assert sup.acquire("ext") is None
    assert sup.ensure("ext")                     # ports open: attachable
    cmd_srv.close()
    data_srv.close()
    assert not sup.ensure("ext")


def test_supervisor_never_double_spawns_over_external(tmp_path):
    cmd_srv, data_srv = _listener(), _listener()
    cfg = make_config(
        [ModemConfig(name="m", cmd_port=cmd_srv.getsockname()[1],
                     data_port=data_srv.getsockname()[1], spawn=SLEEPER)])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    try:
        assert sup.ensure("m")                   # external instance owns ports
        assert not sup.process_for("m").alive    # so nothing was spawned
    finally:
        sup.stop_all()
        cmd_srv.close()
        data_srv.close()


def test_a_failed_acquire_leaves_no_holder_behind(tmp_path, monkeypatch):
    """A SpawnError out of `ensure()` must not bank a holder nobody will
    release: the refcount would never reach zero again and the process would
    never be stopped by a release."""
    popen = subprocess.Popen.__init__
    def not_installed(self, args, *_, **__):
        monkeypatch.setattr(subprocess.Popen, "__init__", popen)    # the operator fixes it
        raise FileNotFoundError(2, "No such file or directory", args[0])
    monkeypatch.setattr(subprocess.Popen, "__init__", not_installed)
    cfg = make_config(
        [ModemConfig(name="m", cmd_port=1, data_port=2, spawn=SLEEPER)])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    try:
        with pytest.raises(SpawnError):
            sup.acquire("m")
        proc = sup.acquire("m")
        assert proc.alive
        sup.release("m")
        assert not proc.alive
    finally:
        sup.stop_all()


@pytest.mark.realtime
def test_stop_all_stops_every_modem_and_reports_the_ones_it_could_not(tmp_path):
    """A station stop that gives up on the first raise strands every modem after
    it — including one with the transmitter up — running and un-SIGTERMed. And
    with two wedged, a report naming only the first hides the other."""
    leaders = [_leader_with_pipe_holding_grandchild(tmp_path, name, ignore_term=True)
               for name in ("w1", "w2")]
    cleanup = tmp_path / 'healthy-cleanup'
    cfg = make_config(
        [ModemConfig(name="w1", cmd_port=1, data_port=2, spawn=SLEEPER),
         ModemConfig(name="w2", cmd_port=3, data_port=4, spawn=SLEEPER),
         ModemConfig(name="keyed", cmd_port=5, data_port=6, spawn=keyed_modem(cleanup))])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    for name, (leader, _) in zip(("w1", "w2"), leaders):
        stuck = sup.process_for(name)
        stuck._proc = leader
        # the wedge is the grandchild, not the grace: don't wait the whole one out
        stuck.stop = functools.partial(stuck.stop, term_timeout_s=0.3)
    keyed = sup.acquire("keyed")
    assert keyed.alive
    assert wait_for(lambda: os.path.exists(str(cleanup) + ".up"))
    try:
        returned, error = _run_bounded(sup.stop_all)
        assert returned, "stop_all wedged past its own bound"
        assert not keyed.alive, "a leaked grandchild stranded a running modem"
        assert cleanup.read_text() == "down", "healthy modem cleanup was bypassed"
        assert isinstance(error, ExceptionGroup)
        assert len(error.exceptions) == 2, "a second failure was lost"
        assert all("held open" in str(e) for e in error.exceptions)
        assert {"stopping w1", "stopping w2"} == {
            note for e in error.exceptions for note in e.__notes__}
    finally:
        for leader, end_grandchild in leaders:
            end_grandchild()
            _reap_leader(leader)
        keyed.stop()


def test_stop_all_stops_past_modems_whose_stop_raises(tmp_path):
    """The bookkeeping half of the station stop, with the wedge stood in for:
    every modem is stopped and every failure is reported, whatever the
    platform's stop ladder."""
    cfg = make_config(
        [ModemConfig(name="w1", cmd_port=1, data_port=2, spawn=SLEEPER),
         ModemConfig(name="w2", cmd_port=3, data_port=4, spawn=SLEEPER),
         ModemConfig(name="keyed", cmd_port=5, data_port=6, spawn=SLEEPER)])
    sup = Supervisor(cfg, str(tmp_path), probe_timeout_s=0.2, **FAST)
    for name in ("w1", "w2"):
        def wedged(name=name):
            raise RuntimeError(f"{name}: output is still held open")
        sup.process_for(name).stop = wedged
    keyed = sup.acquire("keyed")
    assert keyed.alive
    try:
        returned, error = _run_bounded(sup.stop_all)
        assert returned, "stop_all wedged past its own bound"
        assert not keyed.alive, "a failed stop stranded a running modem"
        assert isinstance(error, ExceptionGroup)
        assert len(error.exceptions) == 2, "a second failure was lost"
        assert {"stopping w1", "stopping w2"} == {
            note for e in error.exceptions for note in e.__notes__}
    finally:
        keyed.stop()


@pytest.mark.parametrize('failure', ['construction', 'parse', 'stop', 'interrupt'])
def test_stop_all_never_builds_unused_owners_and_isolates_failures(tmp_path, monkeypatch, failure):
    cfg = make_config([
        ModemConfig(name=name, cmd_port=i + 1, data_port=0, spawn=SLEEPER)
        for i, name in enumerate(('first', 'second', 'live', 'unused'))])
    sup = Supervisor(cfg, str(tmp_path), **FAST)
    first, second = sup.process_for('first'), sup.process_for('second')
    live = sup.acquire('live')
    child = live._proc
    called = []
    errors = [RuntimeError('first stop failed'), KeyboardInterrupt('second stop interrupted')
              if failure == 'interrupt' else RuntimeError('second stop failed')]
    def broken_stop(index):
        called.append(index)
        raise errors[index]
    monkeypatch.setattr(first, 'stop', lambda: broken_stop(0))
    monkeypatch.setattr(second, 'stop', lambda: broken_stop(1))
    def unused_build(modem):
        called.append('build')
        if failure == 'parse':
            return ModemProcess(modem.name, ('unused "',))
        raise RuntimeError('unused owner construction must not run')
    monkeypatch.setattr(sup, '_build', unused_build)
    try:
        with pytest.raises(BaseExceptionGroup) as caught:
            sup.stop_all()
        assert caught.value.exceptions == tuple(errors)
        assert called == [0, 1]
        assert not live.alive and child.poll() is not None
        assert not sup._holders
        assert set(sup._procs) == {'modem:first', 'modem:second', 'modem:live'}
    finally:
        live.stop()


@pytest.mark.parametrize('grouped', [False, True])
def test_stop_all_latches_lazy_owners_without_constructing_them(tmp_path, monkeypatch, grouped):
    group = [SpawnGroupConfig(name='g', spawn=SLEEPER)] if grouped else []
    cfg = make_config([ModemConfig(name='unused', cmd_port=1, data_port=0,
                                   spawn=None if grouped else SLEEPER,
                                   spawn_group='g' if grouped else None)], group)
    sup = Supervisor(cfg, str(tmp_path), **FAST)
    sup.stop_all()
    assert sup._procs == {}
    proc = sup.process_for('unused')
    assert proc.start_blocked
    assert not sup.ensure('unused')
    with pytest.raises(SpawnError):
        sup.acquire('unused')
    try:
        sup.start('unused')
        assert proc.alive
        sup.stop_all()
        assert not proc.alive and proc.start_blocked
    finally:
        proc.stop()


def test_supervisor_group_idle_recycle_from_quirks(tmp_path):
    group = SpawnGroupConfig(name="g", spawn=SLEEPER)
    cfg = make_config(
        [ModemConfig(name="A", cmd_port=1, data_port=2, spawn_group="g",
                     quirks=Quirks(max_idle_recycle_s=100.0)),
         ModemConfig(name="B", cmd_port=3, data_port=4, spawn_group="g",
                     quirks=Quirks(max_idle_recycle_s=50.0))],
        [group])
    sup = Supervisor(cfg, str(tmp_path), **FAST)
    proc = sup.process_for("A")
    assert proc.max_idle_recycle_s == 50.0       # strictest member wins
    sup.stop_all()


@pytest.mark.parametrize('action', ['stop', 'recycle'])
def test_stopping_owner_is_not_attachable_or_replaceable(tmp_path, monkeypatch, action):
    import hfhost.supervisor as module
    cfg = make_config([ModemConfig(name='m', cmd_port=1, data_port=2, spawn=SLEEPER)])
    sup = Supervisor(cfg, str(tmp_path))
    p = sup.acquire('m')
    old = p.pid
    entered, release = threading.Event(), threading.Event()
    terminate = module._terminate
    def delayed(proc, grace):
        entered.set()
        assert release.wait(5)
        inspect_owner()
        return terminate(proc, .1)
    monkeypatch.setattr(module, '_terminate', delayed)
    errors = []
    def stop():
        try:
            p.stop() if action == 'stop' else p.kill_and_respawn()
        except BaseException as exc:
            errors.append(exc)
    worker = threading.Thread(target=stop)
    worker.start()
    try:
        assert entered.wait(5)
        def inspect_owner():
            assert p.state == 'stopping'
            assert p.pid == old
            assert not sup.ensure('m')
            with pytest.raises(SpawnError, match='stopping'):
                p.start()
            with pytest.raises(SpawnError, match='stopping'):
                sup.acquire('m')
            assert sup._holders['modem:m']['m'] == 1
        # The current retirement hook checks admission; queued work cannot run
        # until this transition has completed.
        observation = lifecycle_worker.submit(lambda: p._transition_owner)
        assert p.state == 'stopping' and p.pid == old
        release.set()
        assert observation.result(5) is None
        monkeypatch.setattr(module, '_terminate', terminate)
    finally:
        release.set()
        worker.join(5)
        p.stop(term_timeout_s=.1)
    assert not errors


def test_external_protocol_stop_adapter_runs_before_wait(tmp_path):
    marker = tmp_path / 'stop-request'
    ready = tmp_path / 'ready'
    retired = tmp_path / 'retired'
    code = ("import os,time\n"
            f"open({str(ready)!r},'w').write('ready')\n"
            f"while not os.path.exists({str(marker)!r}): time.sleep(.01)\n"
            f"open({str(retired)!r},'w').write('retired')\n")
    calls = []
    def request(proc):
        calls.append(proc.pid)
        marker.touch()
        return True
    p = ModemProcess('protocol', (sys.executable, '-c', code), request_stop=request)
    p.start()
    try:
        assert wait_for(ready.exists)
        old = p.pid
        p.stop()
        assert calls == [old]
        assert retired.exists()
        assert p.last_stop.cooperative and not p.last_stop.ptt_confirmed
    finally:
        p.stop(term_timeout_s=.1)


def test_stop_cancels_a_recycle_already_retiring_its_owner(tmp_path, monkeypatch):
    import hfhost.supervisor as module
    p = ModemProcess('cancel', SLEEPER)
    p.start()
    entered, release = threading.Event(), threading.Event()
    terminate = module._terminate
    def delayed(proc, grace):
        entered.set()
        assert release.wait(5)
        return terminate(proc, .1)
    monkeypatch.setattr(module, '_terminate', delayed)
    worker = threading.Thread(target=p.kill_and_respawn)
    worker.start()
    try:
        assert entered.wait(5)
        lifecycle_worker.submit(p.stop)
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        assert p.pid is None and p.state == 'stopped'
    finally:
        release.set()
        worker.join(5)
        p.stop(term_timeout_s=.1)


def test_completed_stop_cancels_recycle_before_retirement_entry(monkeypatch):
    import hfhost.supervisor as module
    p = ModemProcess('handoff', SLEEPER)
    p.start()
    entered, release = threading.Event(), threading.Event()
    retire = p._retire
    errors = []
    budgets = []
    terminate = module._terminate

    def retirement(proc, grace):
        budgets.append(grace)
        return terminate(proc, grace)

    monkeypatch.setattr(module, '_terminate', retirement)

    def delayed(grace, **kwargs):
        if kwargs.get('restart'):
            entered.set()
            assert release.wait(5)
        return retire(grace, **kwargs)

    def recycle():
        try:
            p.kill_and_respawn(grace=.1)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(p, '_retire', delayed)
    worker = threading.Thread(target=recycle)
    worker.start()
    try:
        assert entered.wait(5)
        cancellation = lifecycle_worker.submit(p.stop, term_timeout_s=.1)
        release.set()
        cancellation.result(5)
        worker.join(5)
        assert not worker.is_alive() and not errors
        assert budgets == [.1], 'the queued stop owns retirement and its grace'
        assert p.state == 'stopped' and p.pid is None
    finally:
        release.set()
        worker.join(5)
        p.stop(term_timeout_s=.1)


def test_exited_owned_root_is_retired_before_external_port_probe(tmp_path, monkeypatch):
    import hfhost.supervisor as module
    cfg = make_config([ModemConfig(name='m', cmd_port=1, data_port=2, spawn=FAST_EXIT)])
    sup = Supervisor(cfg, str(tmp_path))
    p = sup.process_for('m')
    p.start()
    assert wait_for(lambda: not p.alive)
    probes = []
    monkeypatch.setattr(module, 'probe', lambda *args: probes.append(args) or True)
    try:
        assert not sup.ensure('m')
        assert p.pid is None
        assert probes == [], 'an owned descendant must not masquerade as an external modem'
    finally:
        p.stop()
