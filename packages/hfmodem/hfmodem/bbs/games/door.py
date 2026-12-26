# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded pipe process adapter. No shell, guessed prompts, or runtime fetches."""
from __future__ import annotations

import codecs
import os
from pathlib import Path
import queue
import selectors
import signal
import subprocess
import threading
import time
from dataclasses import dataclass

from .base import GameEvent


@dataclass(frozen=True)
class InputProfile:
    mode: str = "line"
    input_encoding: str = "utf-8"
    output_encoding: str = "utf-8"
    terminator: bytes = b"\n"
    max_input_bytes: int = 256
    max_output_bytes: int = 32768
    write_timeout: float = 5.0
    cleanup_seconds: float = 1.0
    structured: bool = False

    def __post_init__(self):
        if self.mode not in {"line", "key", "pause", "unknown"}:
            raise ValueError("invalid input profile")
        if not (1 <= self.max_input_bytes <= 4096 and 256 <= self.max_output_bytes <= 1048576):
            raise ValueError("invalid process bounds")
        if self.write_timeout <= 0 or self.cleanup_seconds <= 0:
            raise ValueError("invalid lifecycle bounds")
        codecs.lookup(self.input_encoding)
        codecs.lookup(self.output_encoding)


class ProcessAdapter:
    """All spawn/filesystem/I/O/reaping work runs in one worker thread.

    World lock inheritance protects against a surviving direct backend after
    owner death. A profile spawning children must preserve that descriptor;
    profiles that close it in descendants are not validated shared writers.
    """
    capabilities = frozenset()

    def __init__(self, argv: tuple[str, ...] | list[str], *, profile: InputProfile | None = None,
                 env: dict[str, str] | None = None, world: Path | None = None,
                 deadline: float | None = None):
        if not argv or not Path(argv[0]).is_absolute():
            raise ValueError("runtime executable must be an absolute installed path")
        self.argv = tuple(argv)
        self.profile = profile or InputProfile()
        self.env = dict(env or {})
        self.world = Path(world) if world is not None else None
        self.deadline = deadline
        self._retire_lock = threading.Lock()
        self._retired = threading.Event()
        self._watcher = None
        self._cleanup_failed = False
        self.pid = None
        self._mutex = threading.Lock()
        self._events: list[GameEvent] = []
        self._event_bytes = 0
        self._commands: queue.Queue[bytes] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._overflow = False
        self._thread: threading.Thread | None = None
        self._ready = False
        self._mode = self.profile.mode
        self._turn = 0
        self.directory: Path | None = None

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, player: str, directory: Path) -> None:
        if self._thread is not None:
            raise RuntimeError("adapter instances cannot be restarted")
        self.player = player
        self.directory = Path(directory)
        self._thread = threading.Thread(target=self._run, name="bbs-game", daemon=True)
        self._thread.start()

    def _emit(self, event: GameEvent) -> None:
        with self._mutex:
            size = len(event.text.encode("utf-8")) + 64
            if self._event_bytes + size > self.profile.max_output_bytes:
                self._overflow = True
                self._stop.set()
                return
            self._events.append(event)
            self._event_bytes += size

    def poll(self) -> list[GameEvent]:
        with self._mutex:
            result, self._events = self._events, []
            self._event_bytes = 0
            return result

    def submit(self, text: str, mode: str = "default") -> bool:
        if not isinstance(text, str) or "\n" in text or "\r" in text or "\x00" in text:
            return False
        if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in text):
            return False
        actual = self._mode if mode == "default" else mode
        if actual == "unknown":
            actual = self.profile.mode
        if actual not in {"line", "key", "pause"}:
            return False
        try:
            data = text.encode(self.profile.input_encoding, "strict")
        except UnicodeError:
            return False
        if len(data) > self.profile.max_input_bytes or (actual == "key" and len(text) != 1):
            return False
        if actual == "pause" and text:
            return False
        if actual in {"line", "pause"}:
            data += self.profile.terminator
        with self._mutex:
            if not self._ready or self._stop.is_set():
                return False
            self._ready = False
            self._commands.put_nowait(data)
        return True

    def close(self, reason: str) -> None:
        self._stop.set()
        with self._mutex:
            self._ready = False

    def _prompt(self, mode: str) -> None:
        with self._mutex:
            self._ready = True
            self._mode = mode
            self._turn += 1
        self._emit(GameEvent("prompt", mode=mode, turn_id=str(self._turn)))

    def _prepare(self) -> None:
        pass

    def _control(self, line: str) -> None:
        # Opaque stderr is diagnostics, never caller-facing text or readiness.
        pass

    def _input_sent(self, data: bytes) -> None:
        pass

    def _output(self, text: str, *, final: bool = False) -> None:
        if text:
            self._emit(GameEvent("text", text=text))

    def _idle(self) -> None:
        """Called on every pass of the worker with nothing left to write."""

    def _capture_output(self, stream: str, data: bytes) -> None:
        pass

    def _retire(self, process) -> None:
        with self._retire_lock:
            if self._retired.is_set():
                return
            c = self.profile.cleanup_seconds
            reap_by = None
            def phase_deadline():
                until = time.monotonic() + c
                return min(until, self.deadline) if self.deadline is not None else until
            def signal_group(sig, until):
                while True:
                    try:
                        os.killpg(process.pid, sig)
                        return True
                    except ProcessLookupError:
                        return False
                    except PermissionError:
                        # Darwin can return EPERM during the leader's exit,
                        # even just before waitpid reports it as waitable.
                        # Reap and retry within this phase's existing budget.
                        # Persistent permission failures still fail cleanup.
                        process.poll()
                        if time.monotonic() >= until:
                            raise
                        time.sleep(min(.005, max(0, until-time.monotonic())))
            def wait_group(until):
                while True:
                    process.poll()
                    if not signal_group(0, until):
                        return
                    if time.monotonic() >= until:
                        return
                    time.sleep(min(.005, max(0, until-time.monotonic())))
            try:
                if process.stdin and not process.stdin.closed:
                    process.stdin.close()
                wait_group(phase_deadline())
                term_by = phase_deadline()
                if signal_group(signal.SIGTERM, term_by):
                    wait_group(term_by)
                reap_by = phase_deadline()
                signal_group(signal.SIGKILL, reap_by)
            except OSError:
                self._cleanup_failed = True
            finally:
                try:
                    process.wait(timeout=max(.001, (reap_by or phase_deadline())-time.monotonic()))
                except (OSError, subprocess.TimeoutExpired):
                    self._cleanup_failed = True
                self._retired.set()

    def _watch(self, process) -> None:
        cutoff = None if self.deadline is None else self.deadline - (2*self.profile.cleanup_seconds+1)
        delay = None if cutoff is None else max(0, cutoff-time.monotonic())
        self._stop.wait(delay)
        self._stop.set()
        self._retire(process)

    def _run(self) -> None:
        from ..store import OwnershipError, WorldLock
        process = world_lock = selector = None
        outcome = "closed"
        try:
            assert self.directory is not None
            self.directory.mkdir(parents=True, exist_ok=True)
            self.directory = self.directory.resolve()
            world = self.world if self.world is not None else self.directory
            world_lock = WorldLock(world / ".world.lock")
            self._prepare()
            environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(self.directory),
                "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                "VECLIB_MAXIMUM_THREADS":"1", "NUMEXPR_NUM_THREADS":"1", "BLIS_NUM_THREADS":"1",
                           **self.env}
            if self._stop.is_set():
                return
            if self.deadline is not None and time.monotonic() >= self.deadline-(2*self.profile.cleanup_seconds+1):
                raise TimeoutError("backend admission expired")
            process = subprocess.Popen(self.argv, cwd=self.directory, env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                start_new_session=True, pass_fds=(world_lock.fileno(),), bufsize=0)
            self.pid = process.pid
            self._watcher = threading.Thread(target=self._watch, args=(process,), name="bbs-door-watchdog", daemon=True)
            self._watcher.start()
            assert process.stdin and process.stdout and process.stderr
            for stream in (process.stdin, process.stdout, process.stderr):
                os.set_blocking(stream.fileno(), False)
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ, "out")
            selector.register(process.stderr, selectors.EVENT_READ, "err")
            decoder = codecs.getincrementaldecoder(self.profile.output_encoding)(errors="strict")
            errors = bytearray()
            pending = b""
            write_started = 0.0
            if not self.profile.structured:
                self._prompt("unknown")
            while not self._stop.is_set():
                if not pending:
                    try:
                        pending = self._commands.get_nowait()
                        self._input_sent(pending)
                        write_started = time.monotonic()
                    except queue.Empty:
                        pass
                if pending:
                    if time.monotonic() - write_started > self.profile.write_timeout:
                        raise TimeoutError("backend write timeout")
                    try:
                        count = os.write(process.stdin.fileno(), pending)
                        pending = pending[count:]
                        if not pending and not self.profile.structured:
                            self._prompt("unknown")
                    except BlockingIOError:
                        pass
                if not pending:
                    self._idle()
                for key, _ in selector.select(.02):
                    if self._stop.is_set():
                        break
                    try:
                        data = os.read(key.fileobj.fileno(), 4096)
                    except BlockingIOError:
                        continue
                    if not data:
                        selector.unregister(key.fileobj)
                        continue
                    self._capture_output(key.data, data)
                    if key.data == "out":
                        self._output(decoder.decode(data))
                    else:
                        errors.extend(data)
                        if len(errors) > 8192:
                            raise RuntimeError("backend diagnostic flood")
                        while b"\n" in errors and not self._stop.is_set():
                            line, _, rest = errors.partition(b"\n")
                            errors[:] = rest
                            while not self._stop.is_set():
                                try:
                                    preceding = os.read(process.stdout.fileno(), 4096)
                                except BlockingIOError:
                                    break
                                if not preceding:
                                    break
                                self._capture_output("out", preceding)
                                self._output(decoder.decode(preceding))
                            if not self._stop.is_set():
                                self._control(line.decode("ascii", "replace"))
                if process.poll() is not None and not selector.get_map():
                    self._output(decoder.decode(b"", final=True), final=True)
                    outcome = "eof" if process.returncode == 0 else "crash"
                    break
            if self._overflow:
                outcome = "output_limit"
        except Exception:
            if not self._stop.is_set():
                outcome = "error"
        finally:
            self._stop.set()
            if selector:
                selector.close()
            if process is not None:
                self._retire(process)
                if self._watcher:
                    self._watcher.join()
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream:
                        stream.close()
            if world_lock:
                world_lock.close()
                if process is not None:
                    cutoff = time.monotonic() + self.profile.cleanup_seconds
                    if self.deadline is not None:
                        cutoff = min(cutoff, self.deadline)
                    while True:
                        try:
                            probe = WorldLock(world / ".world.lock")
                            probe.close()
                            break
                        except OwnershipError:
                            if time.monotonic() >= cutoff:
                                self._cleanup_failed = True
                                break
                            time.sleep(.005)
            if self._cleanup_failed:
                outcome = "cleanup_uncertain"
            with self._mutex:
                self._ready = False
                self._events.append(GameEvent("exited", outcome=outcome))


DoorAdapter = ProcessAdapter
