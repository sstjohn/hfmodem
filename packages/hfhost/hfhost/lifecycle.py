# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Owned child lifecycle, independent of modem, audio and radio packages.

A stop result certifies process retirement only. Protocol-specific adapters can
request cleanup through ``request_stop``; neither exit nor force confirms PTT.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import os
import subprocess
from typing import Callable, Protocol

from ._lifecycle_worker import on_worker, worker


# Six seconds for modem unkey, plus one for exit; shared by launch rollback
# and normal supervision without importing a modem or the supervisor.
UNKEY_GRACE_S = 7.0


def on_windows_worker(function):
    @wraps(function)
    def invoke(*args, **kwargs):
        if os.name == 'nt':
            return worker.call(function, *args, **kwargs)
        return function(*args, **kwargs)
    return invoke


@dataclass(frozen=True)
class StopResult:
    cooperative: bool
    forced: bool
    returncode: int
    ptt_confirmed: bool = False


class Child(Protocol):
    proc: subprocess.Popen
    retired: bool

    def stop(self, grace: float, reap_timeout: float) -> StopResult: ...


class LaunchUnresolved(OSError):
    """A failed launch whose owner must survive the exception and be retried."""

    def __init__(self, child: Child, launch_error, cleanup_error):
        super().__init__(f'launch failed: {launch_error}; retirement unresolved: {cleanup_error}')
        self.child = child


@dataclass
class LaunchOwnership:
    """Shared before launch; return-value delivery never transfers ownership."""

    child: Child | None = None


@on_worker
def create_process(child, argv, *, process_type=None, **options):
    """Retain the initializer's object for ordinary launch-error rollback.

    The entire initializer executes on the lifecycle worker, including the
    native creation/handle-publication interval; Python signals cannot enter it.
    """
    launcher = subprocess.Popen if process_type is None else process_type
    if isinstance(launcher, type):
        proc = child.proc = launcher.__new__(launcher)
        proc._hfhost_child = child
        launcher.__init__(proc, argv, **options)
    else:
        # A substituted launch function has no object to publish before it runs.
        proc = child.proc = launcher(argv, **options)
        proc._hfhost_child = child
    return proc


def reap(proc: subprocess.Popen, timeout: float) -> None:
    try:
        proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'pid {proc.pid} killed but its output is still held open') from exc


class PosixChild:
    def __init__(self, proc, request_stop=None):
        self.proc = proc
        self.request_stop = request_stop
        self.retired = False
        self.result = None

    @on_worker
    def stop(self, grace, reap_timeout):
        if self.retired:
            return self.result
        forced = False
        if self.proc.poll() is None:
            if self.request_stop is None:
                self.proc.terminate()
            else:
                self.request_stop(self.proc)
            try:
                self.proc.wait(grace)
            except subprocess.TimeoutExpired:
                forced = True
                self.proc.kill()
        reap(self.proc, reap_timeout)
        self.result = StopResult(not forced, forced, self.proc.returncode)
        self.retired = True
        worker.children.discard(self)
        return self.result


@on_worker
def child_for(proc) -> Child:
    """Adapt an existing handle without claiming it was contained at launch."""
    child = getattr(proc, '_hfhost_child', None)
    if child is None:
        if os.name == 'nt':
            from ._winlifecycle import WindowsChild
            child = WindowsChild(proc)
        else:
            child = PosixChild(proc)
        proc._hfhost_child = child
        worker.children.add(child)
    return child


@on_worker
def spawn_child(argv, *, request_stop: Callable | None = None,
                ownership: LaunchOwnership | None = None, **options) -> Child:
    ownership = ownership if ownership is not None else LaunchOwnership()
    if os.name == 'nt':
        from ._winlifecycle import spawn
        return spawn(argv, request_stop=request_stop, ownership=ownership, **options)
    else:
        child = PosixChild(None, request_stop)
        ownership.child = child
        worker.children.add(child)
        try:
            create_process(child, argv, start_new_session=True, **options)
            return child
        except BaseException as launch_error:
            if child.proc is not None and child.proc._child_created:
                try:
                    child.stop(UNKEY_GRACE_S, 5)
                except BaseException as cleanup_error:
                    raise LaunchUnresolved(child, launch_error, cleanup_error) from launch_error
            else:
                child.retired = True
                worker.children.discard(child)
            raise
