# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Windows owned jobs and the creation-identity directed-stop wire contract."""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
import logging
import math
import ntpath
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace

from ._lifecycle_worker import on_worker, worker
from .lifecycle import (UNKEY_GRACE_S, LaunchOwnership, LaunchUnresolved,
                        StopResult, create_process, reap)

_LOG = logging.getLogger(__name__)
_cache = None


class _Limits(C.Structure):
    _fields_ = [('process_time', C.c_int64), ('job_time', C.c_int64),
                ('flags', W.DWORD), ('minimum', C.c_size_t), ('maximum', C.c_size_t),
                ('active', W.DWORD), ('affinity', C.c_size_t),
                ('priority', W.DWORD), ('scheduling', W.DWORD)]


class _Extended(C.Structure):
    _fields_ = [('basic', _Limits), ('io', C.c_uint64 * 6),
                ('process_memory', C.c_size_t), ('job_memory', C.c_size_t),
                ('peak_process', C.c_size_t), ('peak_job', C.c_size_t)]


class _Thread(C.Structure):
    _fields_ = [('size', W.DWORD), ('usage', W.DWORD), ('tid', W.DWORD),
                ('pid', W.DWORD), ('base', W.LONG), ('delta', W.LONG), ('flags', W.DWORD)]


class _Accounting(C.Structure):
    # Fixed-width DWORDs also allow the retirement proof to be tested off-host.
    _fields_ = [('user_time', C.c_int64), ('kernel_time', C.c_int64),
                ('period_user_time', C.c_int64), ('period_kernel_time', C.c_int64),
                ('page_faults', C.c_uint32), ('total', C.c_uint32),
                ('active', C.c_uint32), ('terminated', C.c_uint32)]


class _CompletionPort(C.Structure):
    _fields_ = [('key', C.c_void_p), ('port', W.HANDLE)]


def api():
    global _cache
    if _cache is None:
        dll = C.WinDLL('kernel32', use_last_error=True)
        result = SimpleNamespace()
        H, D, P = W.HANDLE, W.DWORD, C.c_void_p
        for name, returns, args in (
            ('CreateJobObjectW', H, [P, W.LPCWSTR]),
            ('SetInformationJobObject', W.BOOL, [H, C.c_int, P, D]),
            ('QueryInformationJobObject', W.BOOL, [H, C.c_int, P, D, P]),
            ('AssignProcessToJobObject', W.BOOL, [H, H]),
            ('IsProcessInJob', W.BOOL, [H, H, C.POINTER(W.BOOL)]),
            ('TerminateJobObject', W.BOOL, [H, W.UINT]),
            ('CloseHandle', W.BOOL, [H]),
            ('GetProcessTimes', W.BOOL, [H, P, P, P, P]),
            ('GetProcessId', D, [H]),
            ('OpenProcess', H, [D, W.BOOL, D]),
            ('WaitForSingleObject', D, [H, D]),
            ('OpenEventW', H, [D, W.BOOL, W.LPCWSTR]),
            ('SetEvent', W.BOOL, [H]),
            ('CreateToolhelp32Snapshot', H, [D, D]),
            ('Thread32First', W.BOOL, [H, C.POINTER(_Thread)]),
            ('Thread32Next', W.BOOL, [H, C.POINTER(_Thread)]),
            ('OpenThread', H, [D, W.BOOL, D]),
            ('GetProcessIdOfThread', D, [H]),
            ('ResumeThread', D, [H]),
            ('CreateIoCompletionPort', H, [H, H, C.c_size_t, D]),
            ('GetQueuedCompletionStatus', W.BOOL,
             [H, C.POINTER(D), C.POINTER(C.c_size_t), C.POINTER(P), D]),
        ):
            fn = getattr(dll, name)
            fn.restype, fn.argtypes = returns, args
            setattr(result, name, fn)
        _cache = result
    return _cache


def checked(value, operation):
    if not value:
        code = C.get_last_error()
        raise OSError(code, f'{operation}: {C.FormatError(code)}')
    return value


def _close(handle):
    checked(api().CloseHandle(handle), 'CloseHandle')


def event_name(handle):
    times = [C.c_uint64() for _ in range(4)]
    checked(api().GetProcessTimes(handle, *(C.byref(t) for t in times)), 'GetProcessTimes')
    pid = checked(api().GetProcessId(handle), 'GetProcessId')
    return f'Local\\hfmodem.stop.{pid}.{times[0].value}'


def request_stop(proc):
    # The retained process handle, never a reopened PID, supplies both name fields.
    event = api().OpenEventW(2, False, event_name(int(proc._handle)))
    if not event:
        if C.get_last_error() == 2:
            return False
        checked(event, 'OpenEventW')
    try:
        checked(api().SetEvent(event), 'SetEvent')
    finally:
        _close(event)
    return True


def python_command(argv, environment):
    # Do not let CreateProcess search PATH, infer another executable, or run a
    # launcher whose child owns the stop event. Unknown spellings fail closed.
    if isinstance(argv, (str, bytes)) or not argv:
        raise OSError('an explicit interpreter argv is required')
    argv = list(argv)
    command = os.fspath(argv[0])
    drive, tail = ntpath.splitdrive(command)
    name = ntpath.basename(command)
    if (not os.path.dirname(command) or name.lower() not in
            ('python', 'pythonw', 'python.exe', 'pythonw.exe')
            or (drive and not tail.startswith(('\\', '/')))
            or command.startswith(('\\\\', '//'))):
        raise OSError('unsupported launcher: use a path-qualified python.exe or pythonw.exe interpreter')
    if not name.lower().endswith('.exe'):
        command += '.exe'
    # Windows resolves relative executable paths against the parent, not cwd=.
    executable = Path(os.path.abspath(command))
    if not executable.is_file() or executable.resolve() != executable:
        raise OSError(f'{executable}: interpreter must be a regular, non-aliased executable')
    launcher = executable
    seen = set()
    while True:
        if executable in seen:
            raise OSError('cyclic venv interpreter launcher')
        seen.add(executable)
        configs = [executable.parent / 'pyvenv.cfg', executable.parent.parent / 'pyvenv.cfg']
        config = next((path for path in configs if path.is_file()), None)
        if config is None:
            break
        fields = dict(line.split('=', 1) for line in config.read_text(encoding='utf-8').splitlines() if '=' in line)
        fields = {key.strip().lower(): value.strip() for key, value in fields.items()}
        home = Path(fields.get('home', ''))
        base = home / executable.name
        if not home.is_absolute() or not base.is_file() or base.resolve() != base:
            raise OSError(f'{config}: no usable absolute home interpreter')
        executable = base
    # A caller-supplied launcher identity must not override the normalization.
    for key in list(environment):
        if key.upper() == '__PYVENV_LAUNCHER__':
            del environment[key]
    if executable != launcher:
        environment['__PYVENV_LAUNCHER__'] = str(launcher)
    argv[0] = str(executable)
    return argv, environment


def resume(proc):
    owner = proc._hfhost_child
    snapshot = checked(api().CreateToolhelp32Snapshot(4, 0), 'CreateToolhelp32Snapshot')
    if snapshot == C.c_void_p(-1).value:
        raise OSError('CreateToolhelp32Snapshot failed')
    owner.launch_handles.append(snapshot)
    try:
        row, tids = _Thread(size=C.sizeof(_Thread)), []
        ok = api().Thread32First(snapshot, C.byref(row))
        while ok:
            if row.pid == proc.pid:
                tids.append(row.tid)
            row.size = C.sizeof(row)
            ok = api().Thread32Next(snapshot, C.byref(row))
        if C.get_last_error() != 18 or len(tids) != 1:
            raise OSError('cannot identify suspended child primary thread')
        thread = checked(api().OpenThread(0x0002 | 0x0800, False, tids[0]), 'OpenThread')
        owner.launch_handles.append(thread)
        if api().GetProcessIdOfThread(thread) != proc.pid:
            raise OSError('suspended thread owner changed')
        # Even an unexpected API return may follow execution. Mark
        # before calling the API so every subsequent rollback offers grace.
        owner.resumed = True
        if api().ResumeThread(thread) != 1:
            raise OSError('ResumeThread: expected one suspension')
    finally:
        owner.close_launch_handles()


class _Faults(dict):
    """The first failure of each stop step, in the order they occurred."""

    def run(self, step, function, *args, otherwise=None):
        try:
            return function(*args)
        except BaseException as exc:
            self.setdefault(step, exc)
            return otherwise


class WindowsChild:
    def __init__(self, proc, job=None, request=None, *, assigned=True, resumed=True):
        self.proc, self.job = proc, job
        self.assigned = assigned
        self.resumed = resumed
        self.request = request
        self.retired = False
        self.retirement_started = False
        self.result = None
        self.pins = {}
        self.launch_handles = []
        self.exit_proven = False
        self.drain_output = True
        self.minimum_grace = None
        self.pin_lock = threading.Lock()
        self.completion_port = None
        self.tracker = None
        self.tracker_done = threading.Event()
        self.tracker_errors = []

    def start_tracking(self):
        # Associate while the root is still suspended. This observer only
        # retains identities; lifecycle decisions remain on the single worker.
        self.completion_port = checked(api().CreateIoCompletionPort(
            C.c_void_p(-1), None, 0, 1), 'CreateIoCompletionPort')
        association = _CompletionPort(1, self.completion_port)
        checked(api().SetInformationJobObject(self.job, 7, C.byref(association),
                                             C.sizeof(association)),
                'SetInformationJobObject completion port')
        tracker = threading.Thread(target=self._track_members,
                                   name='hfhost-job-identities', daemon=True)
        self.tracker = tracker
        try:
            tracker.start()
        except BaseException:
            if not tracker.is_alive():
                self.tracker = None
            raise

    def _track_members(self):
        try:
            while True:
                message, key, pid = W.DWORD(), C.c_size_t(), C.c_void_p()
                ok = api().GetQueuedCompletionStatus(
                    self.completion_port, C.byref(message), C.byref(key), C.byref(pid),
                    0 if self.tracker_done.is_set() else 10)
                if not ok:
                    if C.get_last_error() != 258:
                        checked(ok, 'GetQueuedCompletionStatus')
                    if self.tracker_done.is_set():
                        return
                    continue
                if message.value == 6:  # JOB_OBJECT_MSG_NEW_PROCESS
                    self.pin_process(pid.value)
        except BaseException as exc:
            self.tracker_errors.append(exc)

    def finish_tracking(self, deadline):
        # Call only after the active list is empty. Drain queued discoveries
        # before waiting/counting pins; no producer can add another descendant.
        self.tracker_done.set()
        if self.tracker is not None:
            self.tracker.join(max(0, deadline - time.monotonic()))
            if self.tracker.is_alive():
                raise RuntimeError('owned job identity observer did not retire')
            self.tracker = None
        errors, self.tracker_errors = self.tracker_errors, []
        if errors:
            raise BaseExceptionGroup('owned job identity observation failed', errors)

    def close_launch_handles(self):
        errors = []
        for handle in list(reversed(self.launch_handles)):
            try:
                _close(handle)
            except BaseException as exc:
                errors.append(exc)
            else:
                self.launch_handles.remove(handle)
        if errors:
            raise BaseExceptionGroup('launch handle cleanup failed', errors)

    def close_retired_handles(self):
        # Retirement proof is durable across partial handle-close failures.
        # Do not re-run lifetime accounting after deleting already-closed pins.
        self.close_launch_handles()
        if self.completion_port is not None:
            _close(self.completion_port)
            self.completion_port = None
        for pid, handle in list(self.pins.items()):
            _close(handle)
            del self.pins[pid]
        if self.job is not None:
            _close(self.job)
            self.job = None
        try:
            self.proc._handle.Close()
        except BaseException:
            # subprocess.Handle.Close marks closed BEFORE calling CloseHandle.
            # A failed API call must not turn the next retry into a no-op.
            self.proc._handle.closed = False
            raise
        self.retired = True
        worker.children.discard(self)
        return self.result

    def members(self):
        size = 256
        while size <= 1024 * 1024:
            data = C.create_string_buffer(size)
            if api().QueryInformationJobObject(self.job, 3, data, size, None):
                count = W.DWORD.from_buffer(data, 4).value
                return list((C.c_size_t * count).from_buffer(data, 8))
            if C.get_last_error() != 234:
                checked(0, 'QueryInformationJobObject')
            size *= 2
        raise RuntimeError('owned job inventory exceeded bound')

    def pin_members(self, deadline):
        members = self.members()
        for pid in members:
            if time.monotonic() >= deadline:
                raise RuntimeError('owned job pinning exceeded reap bound')
            self.pin_process(pid)
        return members

    def pin_process(self, pid):
        # Notifications are discovery hints, not proof of process exit. Missing
        # notices or identities still fail confirm_accounting; never count an
        # exit message or reopen an unverified PID as a retirement witness.
        with self.pin_lock:
            if pid == self.proc.pid or pid in self.pins:
                return
            handle = api().OpenProcess(0x100000 | 0x1000, False, pid)
            if not handle:
                if C.get_last_error() == 87:
                    return
                checked(handle, 'OpenProcess owned descendant')
            try:
                owned = W.BOOL()
                checked(api().IsProcessInJob(handle, self.job, C.byref(owned)), 'IsProcessInJob')
                if owned.value:
                    self.pins[pid] = handle
                    handle = None
                elif pid in self.members():
                    raise RuntimeError('owned descendant identity changed while pinning')
            finally:
                if handle is not None:
                    _close(handle)

    def confirm_accounting(self):
        accounting = _Accounting()
        checked(api().QueryInformationJobObject(self.job, 1, C.byref(accounting),
                                               C.sizeof(accounting), None),
                'QueryInformationJobObject lifetime accounting')
        # TotalProcesses includes departed processes. Unlike an active snapshot,
        # it cannot lose a child created between pinning and job termination.
        # The root and every pinned descendant have already signalled exit, and
        # the active list is empty: no accounted process can create another.
        # Missing identities cannot be reconstructed safely from PIDs on retry.
        waited = int(self.assigned) + len(self.pins)
        if accounting.active or accounting.total != waited:
            raise RuntimeError('owned job has unaccounted process exits '
                               f'(total={accounting.total}, '
                               f'waited={waited}, active={accounting.active})')

    def _running(self, faults):
        # An unobservable root is presumed alive: it keeps its grace and
        # is then forced, never skipped.
        return faults.run('poll', self.proc.poll) is None

    def _waited(self, timeout):
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            # The monotonic deadline, not a timeout report alone, authorizes
            # force (including a premature OS/wrapper return).
            return False
        return True

    def _cooperate(self, grace, request, declared, faults):
        """Deliver the stop request and wait out its grace; True once delivered."""
        declaration = self.minimum_grace if declared else None

        def allowance():
            nonlocal grace
            if declaration is not None:
                # An unreadable declaration cannot shorten the ordinary unkey
                # allowance, and a late one is honored when it arrives.
                grace = max(grace, faults.run('declared grace', declaration,
                                              otherwise=UNKEY_GRACE_S))
            return max(0, grace)

        requested = False
        anchor = time.monotonic()
        deadline = anchor + max(0, grace)
        while self._running(faults):
            try:
                deadline = max(deadline, anchor + allowance())
                if not requested:
                    requested = faults.run('stop request', lambda: request(self.proc) is not False,
                                           otherwise=False)
                    if requested:
                        # Discovery may consume a separate grace interval. Once
                        # delivered, cleanup gets its full budget from a fixed
                        # anchor: repeated declaration reads never slide it.
                        anchor = time.monotonic()
                        deadline = anchor + allowance()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if requested and 'grace wait' not in faults:
                    step = min(remaining, .05) if declaration is not None else remaining
                    if faults.run('grace wait', self._waited, step, otherwise=False):
                        break
                # Missing/late channels and request/wait failures cannot move the
                # force deadline earlier; keep discovering and polling until then.
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(.01, remaining))
            except BaseException as exc:
                # Anything landing between the guarded steps is recorded too:
                # the deadline only ever moves later, never to now.
                faults.setdefault('grace', exc)
                if time.monotonic() >= deadline:
                    break
                time.sleep(.01)
        return requested

    def _terminate(self, deadline, faults):
        """The force rung; True when anything was left to force."""
        forced = self._running(faults)
        if self.job is not None:
            members = faults.run('job inventory', self.pin_members, deadline)
            # Failed observation must not prevent the owned job's force rung.
            if members is None or members:
                # The root's retained handle can signal before the Job stops
                # listing it. Terminate regardless; only another member, or a
                # root still running, makes the outcome forced.
                forced = forced or members is None or members != [self.proc.pid]
                faults.run('job termination', lambda: checked(
                    api().TerminateJobObject(self.job, 1), 'TerminateJobObject'))
        if (self.job is None or not self.assigned) and self._running(faults):
            faults.run('kill', self.proc.kill)
        return forced

    def _prove(self, deadline):
        self.proc.wait(max(0, deadline - time.monotonic()))
        if self.job is not None:
            while self.members():
                if time.monotonic() >= deadline:
                    raise RuntimeError('owned descendants did not retire')
                time.sleep(.01)
            self.finish_tracking(deadline)
            # An empty active list can precede a signalled process object.
            # Retained handles keep that final wait tied to the same child.
            for handle in self.pins.values():
                milliseconds = min(0xfffffffe, max(0, math.ceil((deadline - time.monotonic()) * 1000)))
                result = api().WaitForSingleObject(handle, milliseconds)
                if result == 258:
                    raise RuntimeError('owned descendant exit was not signalled')
                if result != 0:
                    checked(0, 'WaitForSingleObject owned descendant')
            self.confirm_accounting()
        if self.drain_output:
            reap(self.proc, max(0, deadline - time.monotonic()))

    @on_worker
    def stop(self, grace, reap_timeout, *, request=None, declared=True):
        """Request cleanup, wait its grace, terminate the Job, prove retirement.

        The rungs run in that order on every attempt. Each observation and
        callback is a guarded step: its failure gets the conservative answer
        and is reported after the force rung, so no record, callback or
        process wrapper can skip or reorder a rung. A faulted attempt is never
        accepted as proof; the owner stays retained for a retry, which finds
        nothing alive and so consults only the kernel.

        ``request`` replaces the stop channel for this attempt and
        ``declared=False`` ignores the child's declared grace.
        """
        # A failed attempt remains visible to claim admission until retirement,
        # including rollback and shutdown calls that bypass launcher adapters.
        self.retirement_started = True
        if self.retired:
            return self.result
        if self.exit_proven:
            return self.close_retired_handles()
        faults = _Faults()
        requested = False
        try:
            requested = self.resumed and self._cooperate(
                grace, request or self.request or request_stop, declared, faults)
        finally:
            # Whatever leaves the grace, guarded or not, leaves through the force rung.
            deadline = time.monotonic() + reap_timeout
            forced = self._terminate(deadline, faults)
        faults.run('retirement proof', self._prove, deadline)
        if faults:
            for fault in faults.values():
                if not isinstance(fault, Exception):
                    raise fault
            raise RuntimeError('termination unresolved; PTT unconfirmed: '
                               + '; '.join(map(str, faults.values())))
        self.result = StopResult(requested and not forced, forced, self.proc.returncode)
        self.exit_proven = True
        self.close_retired_handles()
        _LOG.info('pid %s retired (cooperative=%s, forced=%s); PTT unconfirmed by hfhost',
                  self.proc.pid, self.result.cooperative, forced)
        return self.result


@on_worker
def spawn(argv, *, request_stop=None, env=None, ownership=None, prepare=None,
          native=False, drain_output=True, creationflags=0, close_fds=True,
          resume_process=None, create_suspended=None, **options):
    if options.get('shell') or options.get('executable') is not None:
        raise OSError('shell/executable overrides bypass interpreter normalization')
    if not close_fds or creationflags & 0x01000000:
        raise OSError('owned children cannot inherit arbitrary handles or break away')
    env = dict(os.environ if env is None else env)
    if native:
        if isinstance(argv, (str, bytes)) or not argv:
            raise OSError('an explicit native executable argv is required')
        executable = Path(argv[0])
        if (not executable.is_absolute() or executable.suffix.lower() != '.exe'
                or not executable.is_file() or executable.resolve() != executable):
            raise OSError('native executable must be an absolute, non-aliased .exe')
    else:
        argv, env = python_command(argv, env)
    job = checked(api().CreateJobObjectW(None, None), 'CreateJobObjectW')
    ownership = ownership if ownership is not None else LaunchOwnership()
    child = WindowsChild(None, job, request_stop, assigned=False, resumed=False)
    # Launcher Readers own their pipes. Job retirement still proves every
    # writer exited; a second communicate() would race those readers for bytes.
    child.drain_output = drain_output
    try:
        ownership.child = child
        worker.children.add(child)
        limits = _Extended()
        # KILL_ON_JOB_CLOSE, and BREAKAWAY_OK for the one child that must outlive
        # its launcher: the helper that unkeys a CAT-keyed radio.
        limits.basic.flags = 0x2000 | 0x0800
        checked(api().SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)),
                'SetInformationJobObject')
        # CREATE_SUSPENDED: no user code or descendant can run before Job
        # assignment. Creation, assignment and resume share this signal-free worker.
        create = create_process if create_suspended is None else create_suspended
        proc = create(child, argv, env=env, close_fds=True,
                      creationflags=4 | creationflags, **options)
        if proc is not child.proc:
            raise OSError('suspended creation lost its published owner')
        child.start_tracking()
        checked(api().AssignProcessToJobObject(job, int(proc._handle)), 'AssignProcessToJobObject')
        child.assigned = True
        if prepare is not None:
            prepare(proc)
        (resume if resume_process is None else resume_process)(proc)
        return child
    except BaseException as launch_error:
        if child.proc is None or not child.proc._child_created:
            _close(job)
            child.job = None
            child.retired = True
            worker.children.discard(child)
        else:
            # Rollback has the same tree proof and retained owner as stop().
            # Never close a kill-on-close job as a substitute for waiting.
            try:
                child.stop(UNKEY_GRACE_S, 5)
            except BaseException as cleanup_error:
                raise LaunchUnresolved(child, launch_error, cleanup_error) from launch_error
        raise
