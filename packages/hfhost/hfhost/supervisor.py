# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Process supervision for spawned modems: start-on-demand, restart with
backoff, circuit breaker, spawn groups (one process fronting several modem
entries), deaf-modem idle recycle.

Health signals, in order of trust:
  1. poll() on a spawned process — primary, side-effect-free.
  2. probe() — a paired TCP connect+close on BOTH ports, used only when there
     is no process handle. Never probe the cmd port alone: both servers accept
     the cmd socket then block accepting the data socket, so a lone cmd
     connection (even closed immediately — it waits in the listen backlog)
     eventually wedges their accept loop. A paired probe costs at worst one
     zero-length app session.

Callers drive policy through ensure_running()/kill_and_respawn(); a dedicated
lifecycle worker executes every transition, outside Python signal delivery.
"""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from collections import Counter
from contextlib import contextmanager

from .config import ModemConfig, ModemSource, spawn_argv
from ._lifecycle_worker import on_worker, worker
from .lifecycle import UNKEY_GRACE_S, LaunchOwnership, LaunchUnresolved, child_for, spawn_child, reap

_LOG_CAP = 5 * 1024 * 1024


class SpawnError(RuntimeError):
    pass


@contextmanager
def cleanup_errors(message):
    """Attempt independent cleanup steps, then report every failure together.

    Each call receives a label, a callable and its arguments. Interrupts are
    retained too: unwinding one owner must not strand the remaining owners.
    """
    failures = []

    def attempt(label, action, *args, **kwargs):
        try:
            action(*args, **kwargs)
        except BaseException as exc:
            exc.add_note(label)
            failures.append(exc)

    yield attempt
    if failures:
        raise BaseExceptionGroup(message, failures)


class _TransitionBusy(SpawnError):
    pass


def _close(sock: socket.socket) -> None:
    try:
        sock.close()
    except OSError:
        pass


_REAP_S = 5.0

#: `hfmodem.core.ptt.UNKEY_BUDGET_S`, mirrored rather than imported — hfhost
#: imports no modem. A modem asking a slow or silent rigctld spends the whole
#: budget before the line is down.
_MODEM_UNKEY_BUDGET_S = 6.0

#: What a modem gets to put its transmitter down in before SIGKILL, which is the
#: budget plus room to exit after it. Measured SIGTERM-to-exit here is 1.3 ms
#: with no handler and 3.8 ms with one, rising to 75 ms worst case when the GIL
#: is held by a numpy FFT — how fast a healthy child exits, not how long a child
#: legitimately needs to put the key down, and it is the second quantity this
#: has to clear. A ceiling rather than a cost: spent only by a process that
#: ignores SIGTERM or is still working through its ladder, against a stop or a
#: recycle that follows hours of silence or a run of multi-second attach
#: failures.
_UNKEY_GRACE_S = UNKEY_GRACE_S


def _reap(proc: subprocess.Popen, timeout: float = _REAP_S) -> None:
    reap(proc, timeout)


def _terminate(proc: subprocess.Popen, grace: float):
    return child_for(proc).stop(grace, _REAP_S)


def probe(host: str, cmd_port: int, data_port: int = 0,
          timeout: float = 1.0) -> bool:
    """Liveness probe.

    For the two-socket dialect this is deliberately *paired*: connect cmd then
    data and close both. See the module docstring for why — a half-attach wedges
    those servers, so a cmd-only probe is unsafe. If the cmd connect succeeds
    and data fails, the server is already broken and the stale cmd backlog entry
    may wedge it later; unavoidable, and moot for spawned processes where poll()
    is the health signal.

    A ``data_port`` of 0 means a single-socket modem, where there is no pair to
    keep and one connect is the whole probe."""
    try:
        cmd = socket.create_connection((host, cmd_port), timeout=timeout)
    except OSError:
        return False
    if not data_port:
        _close(cmd)
        return True
    try:
        data = socket.create_connection((host, data_port), timeout=timeout)
    except OSError:
        _close(cmd)
        return False
    _close(data)
    _close(cmd)
    return True


class ModemProcess:
    """One spawned modem process and its restart policy.

    States: running | backoff (exited, restart pending) | down (circuit
    breaker tripped: breaker_threshold consecutive exits with uptime under
    fast_fail_s; retried every down_retry_s) | stopped (deliberate)."""

    def __init__(self, name: str, spawn: tuple[str, ...], *,
                 cwd: str | None = None, log_path: str | None = None,
                 env: dict | None = None, request_stop=None,
                 fast_fail_s: float = 10.0, breaker_threshold: int = 3,
                 down_retry_s: float = 300.0,
                 backoff_initial_s: float = 1.0, backoff_max_s: float = 30.0,
                 max_idle_recycle_s: float | None = None) -> None:
        self.name = name
        # spawn is argv from config; a lone string still gets shlex treatment
        self.argv = spawn_argv(spawn, f'modem {name}')
        self.cwd = os.path.expanduser(cwd) if cwd else None
        self.log_path = log_path
        self.env = env
        self.request_stop = request_stop
        self.fast_fail_s = fast_fail_s
        self.breaker_threshold = breaker_threshold
        self.down_retry_s = down_retry_s
        self.backoff_initial_s = backoff_initial_s
        self.backoff_max_s = backoff_max_s
        self.max_idle_recycle_s = max_idle_recycle_s

        self._lock = threading.RLock()
        # Only the lifecycle worker writes ownership. The lock protects readers;
        # the generation also rejects stale operations within a request.
        self._generation = 0
        self._transition_owner: int | None = None
        self._owner_generation: int | None = None
        self._proc: subprocess.Popen | None = None
        self._launch_ownership = LaunchOwnership()
        self._stopping: int | None = None
        self._unresolved = False
        # Initial start-on-demand is authorized. A deliberate stop revokes it
        # for ALL entry paths, until an explicit operator start under this lock.
        self._stop_requests = 0
        self._start_acknowledged = 0
        self._release_requests = 0
        self._release_acknowledged = 0
        self._retirement_requests = None
        self.last_stop = None
        self._started_at = 0.0
        self._fast_fails = 0
        self._backoff = backoff_initial_s
        self._next_start_at = 0.0
        self._down = False
        self._stopped = True
        self._last_activity = time.monotonic()

    # -- introspection -----------------------------------------------------

    @property
    def pid(self) -> int | None:
        with self._lock:
            proc = self._proc
            return proc.pid if proc is not None else None

    @property
    def alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def state(self) -> str:
        with self._lock:
            if self._stopping:
                return "stopping"
            if self._unresolved:
                return "unresolved"
            if self._proc is not None and self._proc.poll() is None:
                return "running"
            if self._down:
                return "down"
            if self._stopped:
                return "stopped"
            return "backoff"

    # -- lifecycle ---------------------------------------------------------

    @contextmanager
    def _transition(self, *, deliberate=False, releasing=False, operator=False,
                    expected_generation=None):
        """Admit exactly one lifecycle operation, including all its cleanup.

        Stop/release publish cancellation and return if an owner is busy. That
        owner must retire its child before dropping the lifecycle guard, even
        on an exceptional exit. A release cancels only pending work; a stop
        additionally revokes future automatic starts.
        """
        assert threading.current_thread() is worker.thread
        generation = None
        try:
            with self._lock:
                if deliberate or releasing:
                    if deliberate:
                        self._stop_requests += 1
                    else:
                        self._release_requests += 1
                    self._stopped = True
                    self._generation += 1
                stale = (expected_generation is not None
                         and expected_generation != self._generation)
                if not stale and self._transition_owner is not None:
                    if not (deliberate or releasing):
                        raise _TransitionBusy(f"{self.name}: modem stopping or unresolved")
                elif not stale:
                    generation = self._generation + 1
                    self._transition_owner = generation
                    self._generation = generation
                    if operator and not self._unresolved:
                        self._start_acknowledged = self._stop_requests
            if generation is None:
                yield None
                return
            yield generation
        finally:
            if generation is not None:
                self._finish_transition(generation)

    def _finish_transition(self, generation):
        worker.checkpoint()
        with self._lock:
            if self._transition_owner != generation:
                return
            try:
                if self._cancel_requested:
                    try:
                        # New intent during failed retirement gets an attempt.
                        # The same failed request stays unresolved until an
                        # explicit retry; health checks cannot certify it.
                        requests = self._cancellation_requests()
                        if not self._unresolved or self._retirement_requests != requests:
                            self._retire_owned(generation, _UNKEY_GRACE_S)
                            self._release_acknowledged = self._release_requests
                    finally:
                        self._stopped = True
                        self._reset_restart_policy()
            finally:
                if self._stopping == generation:
                    self._stopping = None
                self._transition_owner = None

    def _reset_restart_policy(self):
        self._fast_fails = 0
        self._backoff = self.backoff_initial_s
        self._down = False
        self._next_start_at = 0.0

    def _check_owner(self, generation, proc, owner_generation):
        if (self._transition_owner != generation or self._proc is not proc
                or self._owner_generation != owner_generation):
            raise SpawnError(f"{self.name}: stale lifecycle owner")

    def _start_refusal(self, generation=None) -> str | None:
        """Single admission guard; callers hold _lock."""
        if generation is not None:
            worker.checkpoint()
        if (self._stopping or self._unresolved
                or self._transition_owner not in (None, generation)):
            return "modem stopping or unresolved"
        if self._cancel_requested:
            return "modem deliberately stopped; explicit operator start required"
        return None

    @property
    def _stop_requested(self):
        return self._stop_requests > self._start_acknowledged

    @property
    def _cancel_requested(self):
        return (self._stop_requested
                or self._release_requests > self._release_acknowledged
                or bool(self._pending_cancellations()))

    def _pending_cancellations(self):
        """Read stop intent without executing or completing a queued request.

        A later stop/release supersedes earlier launches, including operator
        starts. Counters and holder bookkeeping change only when that request
        reaches the head of the FIFO. A start after the stop remains distinct.
        """
        if threading.current_thread() is not worker.thread:
            return ()
        worker.checkpoint()
        cancellations, holders = [], {}
        for request in worker.pending:
            if request is None:
                break
            if (request.is_call(ModemProcess.stop, self)
                    or request.is_call(ModemProcess.release, self)):
                cancellations.append(request)
                continue
            sup = request.receiver
            if not isinstance(sup, Supervisor):
                continue
            key = next((key for key, proc in sup._procs.items() if proc is self), None)
            if key is None:
                continue
            if request.is_call(Supervisor.stop_all, sup):
                cancellations.append(request)
            elif (request.is_call(Supervisor.acquire, sup)
                  or request.is_call(Supervisor.release, sup)):
                name = request.argument('modem_name', 0)
                # Inspect configuration data only. Invalid calls fail when
                # executed, never inside an earlier request's checkpoint.
                config = next((m for m in sup.config.modems if m.name == name), None)
                if config is None or sup._key(config) != key:
                    continue
                projected = holders.setdefault(sup, sup._holders.get(key, Counter()).copy())
                if request.is_call(Supervisor.acquire, sup):
                    projected[name] += 1
                else:
                    if projected[name] > 0:
                        projected[name] -= 1
                        if not projected[name]:
                            del projected[name]
                    if not projected:
                        cancellations.append(request)
        return tuple(cancellations)

    def _cancellation_requests(self):
        # Do not retain completed Requests (and their bound owners/events).
        return (self._stop_requests, self._release_requests,
                tuple(id(request) for request in self._pending_cancellations()))

    @property
    def start_blocked(self) -> bool:
        with self._lock:
            return self._start_refusal() is not None

    @on_worker
    def start(self, now: float | None = None, *, operator: bool = False) -> None:
        """Spawn if admitted. Only operator=True revokes a deliberate stop."""
        with self._transition(operator=operator) as generation:
            self._start_owned(generation, now)

    def _start_owned(self, generation, now=None):
        with self._lock:
            refusal = self._start_refusal(generation)
            if refusal:
                raise SpawnError(f"{self.name}: {refusal}")
            self._check_owner(generation, self._proc, self._owner_generation)
            if self.alive:
                return
        self._retire_owned(generation, _UNKEY_GRACE_S)
        try:
            # Filesystem work can block. Keep lifecycle ownership, but allow
            # stop to publish cancellation before the final launch check.
            log = self._open_log()
            try:
                with self._lock:
                    # Stop may have revoked authorization during retirement or
                    # log opening. Check, launch and publication are atomic.
                    refusal = self._start_refusal(generation)
                    if refusal:
                        raise SpawnError(f"{self.name}: {refusal}")
                    self._check_owner(generation, None, None)
                    self._launch_ownership = LaunchOwnership()
                    try:
                        child = spawn_child(
                            self.argv, cwd=self.cwd, env=self.env, request_stop=self.request_stop,
                            ownership=self._launch_ownership,
                            stdin=subprocess.DEVNULL,
                            stdout=log if log is not None else subprocess.DEVNULL,
                            stderr=subprocess.STDOUT)
                        self._proc = child.proc
                        self._owner_generation = generation
                    except LaunchUnresolved as exc:
                        self._proc = exc.child.proc
                        self._owner_generation = generation
                        self._unresolved = True
                        raise
                    self._started_at = time.monotonic() if now is None else now
                    self._last_activity = self._started_at
                    self._stopped = False
            finally:
                if log is not None:
                    log.close()
        except BaseException as exc:
            # Includes failure after spawn has returned (e.g. log close).
            # Retain this transition while retiring every failed launch owner.
            child = self._launch_ownership.child
            if child is not None and not child.retired:
                self._proc = child.proc
                self._owner_generation = generation
            if self._proc is not None and not self._unresolved:
                try:
                    self._retire_owned(generation, _UNKEY_GRACE_S)
                except BaseException as cleanup_error:
                    exc.add_note(f'launch retirement unresolved: {cleanup_error}')
            if isinstance(exc, Exception):
                raise SpawnError(f"{self.name}: {exc}") from exc
            raise

    def _open_log(self):
        if not self.log_path:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        try:
            if os.path.getsize(self.log_path) > _LOG_CAP:
                os.replace(self.log_path, self.log_path + ".1")
        except OSError:
            pass
        return open(self.log_path, "ab")

    @on_worker
    def ensure_running(self, now: float | None = None) -> bool:
        """Apply restart policy; True when the process is (now) running."""
        now = time.monotonic() if now is None else now
        try:
            with self._transition() as generation:
                with self._lock:
                    if self._start_refusal(generation):
                        return False
                    proc = self._proc
                    running = proc is not None and proc.poll() is None
                    if running:
                        if self._fast_fails and now - self._started_at >= self.fast_fail_s:
                            self._fast_fails = 0
                            self._backoff = self.backoff_initial_s
                if not running:
                    if proc is not None:
                        self._note_exit(now, generation)
                    with self._lock:
                        if self._start_refusal(generation) or now < self._next_start_at:
                            return False
                        if self._down:
                            # half-open retry: one more fast failure re-trips immediately
                            self._fast_fails = self.breaker_threshold - 1
                            self._down = False
                    self._start_owned(generation, now)
            # Completion may have retired a child after a concurrent request.
            return self.alive
        except _TransitionBusy:
            return False

    def _note_exit(self, now: float, generation) -> None:
        uptime = now - self._started_at
        self._retire_owned(generation, _UNKEY_GRACE_S)
        with self._lock:
            if uptime < self.fast_fail_s:
                self._fast_fails += 1
                self._next_start_at = now + self._backoff
                self._backoff = min(self._backoff * 2, self.backoff_max_s)
                if self._fast_fails >= self.breaker_threshold:
                    self._down = True
                    self._next_start_at = now + self.down_retry_s
            else:
                self._fast_fails = 0
                self._backoff = self.backoff_initial_s
                self._next_start_at = now + self._backoff

    def _retire_owned(self, generation, grace):
        """Retire one captured owner without releasing the lifecycle lock."""
        with self._lock:
            proc, owner_generation = self._proc, self._owner_generation
            self._check_owner(generation, proc, owner_generation)
            if proc is None:
                return
            self._stopping = generation
            self._retirement_requests = self._cancellation_requests()
        try:
            result = _terminate(proc, grace)
        except BaseException:
            with self._lock:
                self._check_owner(generation, proc, owner_generation)
                self._unresolved = True
            raise
        else:
            worker.checkpoint()
            with self._lock:
                self._check_owner(generation, proc, owner_generation)
                self.last_stop = result
                self._proc = None
                self._owner_generation = None
                self._unresolved = False
        finally:
            with self._lock:
                if self._transition_owner == generation and self._stopping == generation:
                    self._stopping = None

    @on_worker
    def _retire(self, grace: float, *, restart=False, now=None,
                deliberate=False, releasing=False, expected_generation=None) -> None:
        if expected_generation is not None:
            worker.checkpoint()
        # A superseded recycle has not acquired a transition yet. Leave its
        # owner for the queued stop/release, including that request's grace.
        if restart and self._pending_cancellations():
            return
        with self._transition(deliberate=deliberate, releasing=releasing,
                              expected_generation=expected_generation) as generation:
            if generation is None:
                return
            with self._lock:
                if restart:
                    if self._cancel_requested:
                        return
                    refusal = self._start_refusal(generation)
                    if refusal:
                        raise SpawnError(f"{self.name}: {refusal}")
                self._reset_restart_policy()
            self._retire_owned(generation, grace)
            if not restart:
                with self._lock:
                    self._stopped = True
            if restart:
                with self._lock:
                    if self._start_refusal(generation):
                        return
                self._start_owned(generation, now)

    @on_worker
    def kill_and_respawn(self, now: float | None = None, *,
                         grace: float = _UNKEY_GRACE_S) -> None:
        """Recycle only after the previous owner's retirement is confirmed."""
        with self._lock:
            refusal = self._start_refusal()
            if refusal:
                raise SpawnError(f"{self.name}: {refusal}")
            generation = self._generation
        self._retire(grace, restart=True, now=now, expected_generation=generation)

    @on_worker
    def stop(self, term_timeout_s: float = _UNKEY_GRACE_S) -> None:
        """Revoke restart; retire now or delegate cleanup to the active owner."""
        self._retire(term_timeout_s, deliberate=True)

    @on_worker
    def release(self, term_timeout_s: float = _UNKEY_GRACE_S) -> None:
        """Retire a session's owner without revoking future start-on-demand."""
        self._retire(term_timeout_s, releasing=True)

    # -- deaf-modem recycle ------------------------------------------------

    @on_worker
    def note_activity(self, now: float | None = None) -> None:
        self._last_activity = time.monotonic() if now is None else now

    def idle_recycle_due(self, now: float | None = None) -> bool:
        if self.max_idle_recycle_s is None or not self.alive:
            return False
        now = time.monotonic() if now is None else now
        return now - self._last_activity >= self.max_idle_recycle_s


class Supervisor:
    """Owns every spawned process for a site config. Modems sharing a
    spawn_group share one refcounted ModemProcess."""

    def __init__(self, config: ModemSource, log_dir: str, *,
                 host: str = "127.0.0.1", probe_timeout_s: float = 0.5,
                 fast_fail_s: float = 10.0, breaker_threshold: int = 3,
                 down_retry_s: float = 300.0,
                 backoff_initial_s: float = 1.0,
                 backoff_max_s: float = 30.0) -> None:
        self.config = config
        self.log_dir = log_dir
        self.host = host
        self.probe_timeout_s = probe_timeout_s
        self._tuning = dict(fast_fail_s=fast_fail_s,
                            breaker_threshold=breaker_threshold,
                            down_retry_s=down_retry_s,
                            backoff_initial_s=backoff_initial_s,
                            backoff_max_s=backoff_max_s)
        self._lock = threading.Lock()
        self._procs: dict[str, ModemProcess] = {}
        self._holders: dict[str, Counter] = {}
        self._stop_all_requested = False

    def _key(self, m: ModemConfig) -> str | None:
        if m.spawn_group is not None:
            return f"group:{m.spawn_group}"
        if m.spawn is not None:
            return f"modem:{m.name}"
        return None

    @on_worker
    def process_for(self, modem_name: str) -> ModemProcess | None:
        """The (shared) ModemProcess behind a modem, or None if the modem is
        externally launched. Creates the handle lazily; does not start it."""
        m = self.config.modem(modem_name)
        key = self._key(m)
        if key is None:
            return None
        with self._lock:
            proc = self._procs.get(key)
            if proc is None:
                proc = self._build(m)
                self._procs[key] = proc
                if self._stop_all_requested:
                    proc.stop()
            return proc

    def _build(self, m: ModemConfig) -> ModemProcess:
        if m.spawn_group is not None:
            group = next(g for g in self.config.spawn_groups
                         if g.name == m.spawn_group)
            members = [mm for mm in self.config.modems
                       if mm.spawn_group == group.name]
            idle = [mm.quirks.max_idle_recycle_s for mm in members
                    if mm.quirks.max_idle_recycle_s is not None]
            return ModemProcess(
                group.name, group.spawn, cwd=group.cwd,
                log_path=os.path.join(self.log_dir, f"modem-{group.name}.log"),
                max_idle_recycle_s=min(idle) if idle else None, **self._tuning)
        return ModemProcess(
            m.name, m.spawn, cwd=m.cwd,
            log_path=os.path.join(self.log_dir, f"modem-{m.name}.log"),
            max_idle_recycle_s=m.quirks.max_idle_recycle_s, **self._tuning)

    # -- refcounted acquire/release ----------------------------------------

    @on_worker
    def acquire(self, modem_name: str) -> ModemProcess | None:
        """Register interest in a modem's process and ensure it is up.
        Nests: one release() per acquire(). Returns None for
        externally-launched modems."""
        proc = self.process_for(modem_name)
        if proc is None:
            return None
        key = self._key(self.config.modem(modem_name))
        with self._lock:
            self._holders.setdefault(key, Counter())[modem_name] += 1
        try:
            if proc.start_blocked:
                raise SpawnError("modem stopping, unresolved or deliberately stopped")
            self.ensure(modem_name)
            if proc.start_blocked:
                raise SpawnError("modem stopping, unresolved or deliberately stopped")
        except BaseException:
            with self._lock:
                holders = self._holders[key]
                holders[modem_name] -= 1
                if not holders[modem_name]:
                    del holders[modem_name]
            raise
        return proc

    @on_worker
    def release(self, modem_name: str) -> None:
        """Drop one acquire()'s worth of interest; the process stops when the
        last one is released."""
        m = self.config.modem(modem_name)
        key = self._key(m)
        if key is None:
            return
        with self._lock:
            holders = self._holders.get(key)
            if holders is not None and holders[modem_name] > 0:
                holders[modem_name] -= 1
                if not holders[modem_name]:
                    del holders[modem_name]
            still_held = bool(holders)
            proc = self._procs.get(key)
        if proc is not None and not still_held:
            proc.release()

    # -- health ------------------------------------------------------------

    @on_worker
    def start(self, modem_name: str) -> None:
        """Explicit operator authorization after a deliberate stop."""
        proc = self.process_for(modem_name)
        if proc is not None:
            proc.start(operator=True)

    @on_worker
    def ensure(self, modem_name: str, now: float | None = None) -> bool:
        """True when the modem's ports should be attachable: process alive,
        an external instance already owns the ports (never double-spawn), or
        a fresh start-on-demand succeeded per the restart policy."""
        m = self.config.modem(modem_name)
        proc = self.process_for(modem_name)
        if proc is None:
            return probe(self.host, m.cmd_port, m.data_port, self.probe_timeout_s)
        if proc.start_blocked:
            return False
        if proc.alive:
            return True
        if proc.pid is not None:
            return proc.ensure_running(now)
        external = probe(self.host, m.cmd_port, m.data_port, self.probe_timeout_s)
        worker.checkpoint()
        if external:
            return not proc.start_blocked
        return proc.ensure_running(now)

    @on_worker
    def kill_and_respawn(self, modem_name: str) -> None:
        proc = self.process_for(modem_name)
        if proc is not None:
            proc.kill_and_respawn()

    @on_worker
    def note_activity(self, modem_name: str) -> None:
        proc = self.process_for(modem_name)
        if proc is not None:
            proc.note_activity()

    def idle_recycle_due(self, modem_name: str, now: float | None = None) -> bool:
        proc = self.process_for(modem_name)
        return proc.idle_recycle_due(now) if proc is not None else False

    @on_worker
    def stop_all(self) -> None:
        """Stop every process, then report the ones that could not be stopped.

        One modem with a leaked grandchild must not strand the rest — including
        one holding the key — running and un-SIGTERMed, and a second failure
        must not be lost behind the first."""
        with self._lock:
            # Latch future lazy owners without parsing or constructing any.
            # Only an explicit operator start can authorize them afterward.
            self._stop_all_requested = True
            procs = list(self._procs.values())
            self._holders.clear()
        with cleanup_errors("some modems could not be stopped") as cleanup:
            for proc in procs:
                cleanup(f"stopping {proc.name}", proc.stop)
