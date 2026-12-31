# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

import array
from contextlib import suppress
import ctypes
from dataclasses import dataclass, field, replace
import errno
import json
import logging
import math
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import NamedTuple

from . import claim, coexist, hamlib, posix

fcntl = posix.module("fcntl")
termios = posix.module("termios")

OPEN_TIMEOUT_S = 12.0
REAP_GRACE_S = 12.0
KILL_WAIT_S = 5.0
POLL_S = 0.05
IDENTITY_CACHE_S = 1.0
WINDOWS_SHELL_UNSUPPORTED = (
    "native launch from the shell is not supported on Windows; "
    "the console and `hfmodem down` launch in-process")


class NativeSpawnError(claim.ClaimError):
    def __init__(self, message, child=None):
        super().__init__(message)
        self.child = child


def _process_state(pid, *, deadline=None):
    if sys.platform == "linux":
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            return "gone"
    result = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                            capture_output=True, text=True,
                            timeout=claim._discovery_timeout(5, deadline))
    if result.returncode or not result.stdout.strip():
        raise claim.ClaimError(f"cannot inspect pid {pid}")
    return result.stdout.strip()


@dataclass
class NativeChild:
    pid: int
    started: str
    stdin: object
    stdout: object
    stderr: object
    _process: object = field(default=None, repr=False, compare=False)
    # Set when the child had already exited, and been reaped, before its acknowledgement.
    returncode: int | None = field(default=None, compare=False, kw_only=True)
    _identity_checked_at: float = field(default=-math.inf, init=False, repr=False, compare=False)
    _win_entry: object = field(default=None, repr=False, compare=False, kw_only=True)

    def __post_init__(self):
        if os.name == "nt":
            from . import winproc, winclaim
            if self._win_entry is not None:
                entry, self._win_entry = self._win_entry, None
                self._win_entry = replace(
                    entry, handle=winclaim.duplicate(entry.handle))
            elif self._process is not None:
                handle = winclaim.duplicate(int(self._process._handle))
                try:
                    self._win_entry = winproc._pin(handle, self.pid)
                except BaseException:
                    winclaim.close_handle(handle)
                    raise
            else:
                self._win_entry = winproc.open(self.pid, winproc.END)
            if self._win_entry is not None and self._win_entry.started != self.started:
                self._win_entry.close()
                self._win_entry = None

    def __del__(self):
        entry = getattr(self, "_win_entry", None)
        if entry is not None:
            try:
                entry.close()
            except Exception:
                pass

    def alive(self):
        return self._alive()

    @property
    def exit_code(self):
        if self.returncode is not None:
            return self.returncode
        return self._process.poll() if self._process is not None else None

    def _alive(self, *, refresh_identity=False):
        if os.name == "nt":
            owner = getattr(self._process, '_hfhost_child', None)
            if owner is not None and owner.retired:
                self._record_exit()
                return False
            gone = self._win_entry is None or self._win_entry.wait()
            if gone:
                self._record_exit()
            return not gone
        if self.returncode is not None:
            return False
        # Our own child's pid is ours until we reap it, so poll() answers without
        # the ps calls an unwind's deadman would otherwise have to wait out.
        if self._process is not None:
            return self._process.poll() is None
        try:
            os.kill(self.pid, 0)
            now = time.monotonic()
            # Polls may conservatively report a reused PID alive for one second.
            # Signals always revalidate; a failed refresh must discard the cache.
            if refresh_identity or now - self._identity_checked_at >= IDENTITY_CACHE_S:
                self._identity_checked_at = -math.inf
                if not claim.process_matches(self.pid, self.started):
                    return False
                self._identity_checked_at = now
            state = _process_state(self.pid)
            return state != "gone" and not state.startswith("Z")
        except ProcessLookupError:
            return False
        except (OSError, claim.ClaimError, subprocess.TimeoutExpired) as exc:
            try:
                os.kill(self.pid, 0)
            except ProcessLookupError:
                return False
            raise claim.ClaimError(f"termination unresolved for pid {self.pid}: {exc}") from exc

    def _signal(self, sig):
        if os.name == "nt":
            raise claim.ClaimError("Windows children use stop and interrupt channels")
        if not self._alive(refresh_identity=True):
            return False
        try:
            os.kill(self.pid, sig)
            return True
        except ProcessLookupError:
            return False

    def terminate(self):
        if os.name == "nt":
            return self._stop(REAP_GRACE_S)
        return self._signal(signal.SIGTERM)

    def ask(self):
        """Give a launcher a copy of a Ctrl-C its terminal may have given it already."""
        return self._signal(signal.SIGUSR2)

    def interrupt(self):
        if os.name == "nt":
            from . import winproc
            if self._win_entry is None:
                return winproc.StopResult("stopped", "already exited")
            try:
                if winproc.notify("int", self._win_entry):
                    return winproc.StopResult("requested", "interrupt channel")
            except BaseException:
                # The event may have been set before the failure, so the
                # child may already be unkeying: it keeps its whole allowance.
                self._stop(REAP_GRACE_S)
                raise
            # No interrupt channel: the stop ladder, with its request and grace.
            return self._stop(REAP_GRACE_S)
        return self._signal(signal.SIGINT)

    def kill(self):
        if os.name == "nt":
            if self._process is not None and getattr(self._process, '_hfhost_child', None) is not None:
                return self._force('owned Job forced; PTT unconfirmed')
            return self._force("TerminateProcess")
        return self._signal(signal.SIGKILL)

    def _force(self, detail):
        from . import winproc, winownership
        if self._process is not None and getattr(self._process, '_hfhost_child', None) is not None:
            winownership.stop(self._process, 0, KILL_WAIT_S, force=True)
            self._record_exit(report=True)
            return winproc.StopResult('terminated', detail)
        if self._win_entry is None:
            return winproc.StopResult("stopped", "already exited")
        # Terminate before any observation; a process already gone refuses
        # the call and the wait below still reports it gone.
        deadline = time.monotonic() + KILL_WAIT_S
        error = None
        try:
            self._win_entry.terminate()
        except winproc.ProcessAccessError as exc:
            error = exc
        gone = self._win_entry.wait(max(0, deadline - time.monotonic()))
        result = winproc.StopResult(
            "terminated" if gone else "unresolved",
            f"{detail}; {error}" if not gone and error is not None else detail)
        if result:
            self._record_exit()
        return result

    def _record_exit(self, *, report=False):
        # Liveness answers come from the kernel and must survive a launch
        # record that cannot be written. The record stays pending; a
        # completed stop reports the failure once the tree is retired.
        try:
            publish = getattr(self._process, 'publish_exit', None)
            if publish is not None:
                self._process.poll()
                publish()
                return
            owner = getattr(self._process, '_hfhost_child', None)
            if owner is not None and owner.retired and self._win_entry is not None:
                from . import winownership
                winownership.record_exit(self._win_entry)
        except Exception:
            if report:
                raise

    def _stop(self, grace):
        from . import winproc, winownership
        if self._process is not None and getattr(self._process, '_hfhost_child', None) is not None:
            result = winownership.stop(self._process, grace)
            self._record_exit(report=True)
            return winproc.StopResult('terminated' if result.forced else 'stopped',
                                      'owned Job retired; PTT unconfirmed')
        if self._win_entry is None:
            return winproc.StopResult("stopped", "already exited")
        # The stopper is the first act: it has requested the stop, and owns
        # the deadline to TerminateProcess, before anything here can fail.
        stdin = self.stdin if not getattr(self.stdin, "closed", False) else None
        stopper = winproc.Stopper(self._win_entry, stdin=stdin, reap_grace=grace)
        try:
            coexist.event("native_stop", child_pid=self.pid, detail=stopper.channel)
            if stopper.grace is not None:
                winproc._inspect_checkpoint("native_after_term")
        finally:
            result = stopper.wait()
        if result:
            self._record_exit()
        if stopper.fault is not None:
            raise stopper.fault
        return result

    def wait_gone(self, timeout):
        if os.name == "nt":
            owner = getattr(self._process, '_hfhost_child', None)
            if owner is not None and owner.retired:
                self._record_exit()
                return True
            gone = self._win_entry is None or self._win_entry.wait(timeout)
            if gone:
                self._record_exit()
            return gone
        deadline = time.monotonic() + timeout
        while self.alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(POLL_S, remaining))
        return True


def _end(child, grace=None, *, kill_wait=None):
    grace = REAP_GRACE_S if grace is None else grace
    if os.name == "nt":
        return bool(child._stop(grace))
    child.terminate()
    coexist.checkpoint("native_after_term")
    if child.wait_gone(grace):
        return True
    child.kill()
    return child.wait_gone(KILL_WAIT_S if kill_wait is None else kill_wait)


def owner_alive(child, *, deadline):
    """Check a pinned owner without an unbounded inventory call."""
    if os.name == "nt":
        return child.alive()
    if child._process is not None:
        return child._process.poll() is None
    try:
        os.kill(child.pid, 0)
        if claim.process_started(child.pid, deadline=deadline) != child.started:
            return False
        state = _process_state(child.pid, deadline=deadline)
        return state != 'gone' and not state.startswith('Z')
    except ProcessLookupError:
        return False
    except (claim.ClaimError, subprocess.TimeoutExpired):
        try:
            os.kill(child.pid, 0)
        except ProcessLookupError:
            return False
        raise


def end_bounded(child, timeout):
    """Terminate a pinned owner, including bounded non-child discovery."""
    if os.name == "nt":
        from . import winproc
        try:
            # Also true of a child whose Job is retired and whose handles are closed.
            if child.wait_gone(0):
                return True
            entry = child._win_entry
            if winproc.notify("stop", entry) and entry.wait(timeout / 2):
                return True
            return bool(child.kill())
        except (OSError, RuntimeError):
            return False
    deadline = time.monotonic() + timeout
    def alive():
        return owner_alive(child, deadline=deadline)
    try:
        for sig, until in ((signal.SIGTERM, deadline - timeout / 2), (signal.SIGKILL, deadline)):
            if not alive():
                return True
            os.kill(child.pid, sig)
            while time.monotonic() < until:
                if not alive():
                    return True
                time.sleep(min(.01, max(0, until - time.monotonic())))
        return not alive()
    except (OSError, claim.ClaimError, subprocess.TimeoutExpired):
        return False


class _Descriptors:
    def __init__(self):
        self.fds = set()

    def __enter__(self):
        return self

    def add(self, fd):
        self.fds.add(fd)
        return fd

    def close(self, fd):
        self.fds.remove(fd)
        os.close(fd)

    def __exit__(self, *exc):
        for fd in self.fds:
            os.close(fd)


def _dup(fd, stack):
    copied = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 10)
    return stack.add(copied)


def _pipe(stack):
    read, write = os.pipe()
    try:
        return _dup(read, stack), _dup(write, stack)
    finally:
        os.close(read)
        os.close(write)


def _helper(verb, config, **kwargs):
    return subprocess.Popen([sys.executable, "-m", "hfmodem.core.native", verb,
                             json.dumps(config)], close_fds=True, **kwargs)


def _start(argv, claim_fd, hold_fd, cleanup, streams, own_session=False, *,
           open_timeout=OPEN_TIMEOUT_S, reap_grace=None, kill_wait=None):
    deadline = time.monotonic() + open_timeout
    with _Descriptors() as stack:
        inherited = _dup(claim_fd, stack)
        hold = _dup(hold_fd, stack)
        gate_read, gate_write = _pipe(stack)
        error_read, error_write = _pipe(stack)
        config = dict(argv=argv, claim=inherited, hold=hold, cleanup=cleanup,
                      gate=gate_read, error=error_write)
        process = _helper("--exec", config, pass_fds=(inherited, hold, gate_read, error_write),
                          stdin=streams[0], stdout=streams[1], stderr=streams[2],
                          start_new_session=own_session)
        child = None
        try:
            started = (claim.process_started(process.pid) if open_timeout == OPEN_TIMEOUT_S else
                       claim.process_started(process.pid, deadline=deadline))
            child = NativeChild(process.pid, started, process.stdin, process.stdout,
                                process.stderr, process)
            coexist.event("native_spawn", child_pid=child.pid, child_started=started, argv=argv)
            os.write(gate_write, b"1")
            # Only the exec trampoline owns the writer while we wait for exec's EOF.
            stack.close(error_write)
        except BaseException:
            # The unreleased gate prevents any device open when identification fails.
            process.kill()
            process.wait(timeout=KILL_WAIT_S if kill_wait is None else kill_wait)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
            raise
        finally:
            for fd in (inherited, hold, gate_read, gate_write):
                stack.close(fd)
        try:
            if not select.select([error_read], [], [], max(0., deadline - time.monotonic()))[0]:
                gone = _end(child, reap_grace, kill_wait=kill_wait)
                raise NativeSpawnError("native exec timed out" + (
                    "" if gone else "; termination unresolved"), child)
            error = os.read(error_read, 16384)
            if error:
                process.wait(timeout=KILL_WAIT_S if kill_wait is None else kill_wait)
                raise NativeSpawnError(error.decode(errors="replace"), child)
            return child
        except NativeSpawnError:
            raise
        except BaseException as exc:
            raise NativeSpawnError(f"native exec unresolved: {exc}", child) from exc
        finally:
            stack.close(error_read)


def _exec(config):
    error = config["error"]
    os.set_inheritable(error, False)
    try:
        if os.read(config["gate"], 1) != b"1":
            return 1
        os.close(config["gate"])
        os.dup2(config["claim"], 9)
        os.close(config["claim"])
        if config["cleanup"]:
            os.dup2(config["hold"], 8)
            os.close(config["hold"])
        else:
            os.set_inheritable(config["hold"], True)
        os.execvpe(config["argv"][0], config["argv"], os.environ)
    except BaseException as exc:
        os.write(error, str(exc).encode()[:16384])
        return 1


class _ProcFD(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int32), ("kind", ctypes.c_uint32)]


class _VnodePath(ctypes.Structure):
    # sys/proc_info.h: proc_fileinfo (24), vnode_info (152), MAXPATHLEN (1024).
    _fields_ = [("info", ctypes.c_uint64 * 22), ("path", ctypes.c_char * 1024)]


def _darwin_paths(pid, lib=None):
    if lib is None:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        lib.proc_pidinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                    ctypes.c_void_p, ctypes.c_int)
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_pidfdinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_void_p, ctypes.c_int)
        lib.proc_pidfdinfo.restype = ctypes.c_int
    size = lib.proc_pidinfo(pid, 1, 0, None, 0)
    if size <= 0:
        return ()
    entries = (_ProcFD * (size // ctypes.sizeof(_ProcFD) + 32))()
    count = lib.proc_pidinfo(pid, 1, 0, entries, ctypes.sizeof(entries))
    paths = []
    for entry in entries[:max(0, count) // ctypes.sizeof(_ProcFD)]:
        if entry.kind != 1:
            continue
        info = _VnodePath()
        if lib.proc_pidfdinfo(pid, entry.fd, 2, ctypes.byref(info),
                              ctypes.sizeof(info)) == ctypes.sizeof(info):
            paths.append(os.fsdecode(info.path))
    return tuple(paths)


def _opened(pid, nodes):
    if not nodes:
        return False
    try:
        if sys.platform == "darwin":
            paths = _darwin_paths(pid)
        else:
            paths = []
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                try:
                    paths.append(os.readlink(fd))
                except OSError:
                    continue
        return bool(set(nodes).intersection(os.path.realpath(p) for p in paths))
    except OSError:
        return False


def _audio(argv):
    if os.name == "nt" and (Path(argv[0]).name.casefold() == "ffmpeg.exe" or
                            any(argv[i:i + 2] == ["-f", "dshow"]
                                for i in range(len(argv) - 1))):
        return True
    return Path(argv[0]).name == "ffmpeg" or any(
        argv[i:i + 2] in (["-f", "alsa"], ["-f", "pulse"], ["-f", "avfoundation"])
        for i in range(len(argv) - 1))


def _option(argv, short, long, default=None):
    value = default
    for i, arg in enumerate(argv[1:], 1):
        if arg in (short, long):
            if i + 1 == len(argv):
                raise claim.ClaimError(f"{arg} requires a value")
            value = argv[i + 1]
        elif arg.startswith(long + "="):
            value = arg.split("=", 1)[1]
        elif arg.startswith(short) and not arg.startswith("--"):
            value = arg[len(short):]
    return value


def _rigctld(argv):
    return Path(argv[0]).name.casefold() in ("rigctld", "rigctld.exe")


def _long_lived(argv, requested=False):
    return requested or _audio(argv) or _rigctld(argv)


def _serial_device(argv, device):
    # Observe the port the command actually opens, including attached short options.
    device = _option(argv, "-r", "--rig-file", claim.serial_port(device))
    if claim.serial_port(device) is None:
        raise claim.ClaimError("long-lived native CAT child requires a device")
    return device


class _Observation(NamedTuple):
    nodes: tuple
    output: str | None
    audio: bool
    listener: tuple | None = None


def _observation(argv, device):
    audio = _audio(argv)
    if audio:
        endpoint = device
        if endpoint is None and "-i" in argv:
            endpoint = argv[argv.index("-i") + 1]
        # Server endpoints have no directly owned node; do not initialise PortAudio.
        nodes = claim.audio_nodes(endpoint, "capture") if (
            sys.platform == "linux" and isinstance(endpoint, str)
            and (endpoint.startswith("/dev/snd/") or re.fullmatch(r"(?:plug)?hw:\d+(?:,\d+)?", endpoint))
        ) else ()
        output = argv[-1]
        return _Observation(nodes, None if output in ("-", "pipe:", "pipe:1") else output, True)
    # Listener evidence is reserved for the exact argv form our launcher emits.
    if (_rigctld(argv) and len(argv) == 10
            and argv[1:7] == ["-P", "NONE", "-m", "1",
                              "--set-conf=ptt_type=None", "-T"]
            and argv[7] == "127.0.0.1" and argv[8] == "-t"
            and claim.serial_port(device) is None):
        host = argv[7]
        try:
            port = int(argv[9])
            if not 0 < port < 65536 or str(port) != argv[9]:
                raise ValueError("invalid TCP port")
        except ValueError as exc:
            raise claim.ClaimError(f"invalid rigctld listen endpoint: {host}") from exc
        return _Observation((), None, False, (host, port))
    pc_listener = _owned_listener(argv, device)
    device = _serial_device(argv, device)
    if hamlib.networked(device):
        listener = ("127.0.0.1", int(_option(argv, "-t", "--port", hamlib.RIGCTLD_PORT))) if _rigctld(argv) else None
        return _Observation((), None, False, listener)
    if os.name == "nt":
        from . import winclaim
        return _Observation((winclaim.serial_target(device),), None, False)
    return _Observation(claim.serial_nodes(device), None, False, pc_listener)


X6100_CONF = ('ptt_type=RIG,write_delay=0,timeout=1250,retry=0,timeout_retry=0,'
              'rts_state=OFF,dtr_state=OFF')


def owned_rigctld_argv(program, model, device, baud, port, conf=''):
    return [program, '-m', str(model), '-r', device, '-s', str(baud),
            *(['--set-conf=' + conf] if conf else []), '-T', '127.0.0.1', '-t', str(port)]


def x6100_rigctld_argv(program, device, baud, port):
    return owned_rigctld_argv(program, 3087, device, baud, port, X6100_CONF)


def _owned_listener(argv, device):
    """The endpoint of a daemon our CAT helper starts, or None for any other argv."""
    if not (_rigctld(argv) and len(argv) in (11, 12) and device):
        return None
    conf = argv[7].partition('--set-conf=')[2] if len(argv) == 12 else ''
    if argv != owned_rigctld_argv(argv[0], argv[2], device, argv[6], argv[-1], conf):
        return None
    if not all(re.fullmatch(r'[1-9][0-9]*', value) for value in (argv[2], argv[6], argv[-1])) or int(argv[-1]) > 65535:
        raise claim.ClaimError('invalid CAT daemon model, baud or port')
    return ('127.0.0.1', int(argv[-1]))


#: Opening the X6100 helper and its daemon is startup, outside any keyed-time
#: budget: lsof discovery and a daemon probing the radio take seconds on a busy
#: machine. Only teardown (reap_grace, kill_wait) stays short for the fatal budget.
X6100_OPEN_S = 10.0


def rigctld_open_s(argv):
    return hamlib.startup_seconds(argv[2], X6100_OPEN_S) if argv else X6100_OPEN_S


def spawn_owned_rigctld(argv, *, claim_fd, device, published):
    """Direct child for the CAT supervisor, with serial and listener evidence.

    The caller retains parenting and teardown; the usual detached native
    supervisor cannot reap a daemon on this owner's control-channel EOF.
    """
    listener = _owned_listener(argv, device)
    if listener is None:
        raise claim.ClaimError('expected the dedicated CAT daemon argv')
    config = dict(argv=argv, audio=False, listener=listener, cat_device=device,
                  open_timeout=rigctld_open_s(argv))
    if os.name == 'nt':
        child = _start_windows(argv, claim_fd, (subprocess.DEVNULL,) * 3, role='native', device=device, own_session=True)
        try:
            published(child)
            _observe_windows(child, dict(config, nodes=()), lambda: False)
            from . import winproc
            winproc.advance_launch(child._win_entry, 'acknowledged')
            return child
        except BaseException:
            child.kill()
            raise
    admission = claim.inherited(claim_fd, launch=True, deadline=time.monotonic() + X6100_OPEN_S)
    child = None
    try:
        observation = _observation(argv, device)
        child = _start(argv, claim._fd(claim_fd), admission.fd, False,
                       (subprocess.DEVNULL,) * 3, True,
                       open_timeout=X6100_OPEN_S, reap_grace=.25, kill_wait=.25)
        published(child)
        _observe_posix(child, dict(config, nodes=observation.nodes), lambda: False)
        return child
    except BaseException:
        if child is not None:
            _end(child, .25, kill_wait=.25)
        raise
    finally:
        admission.failed()


def spawn_control_helper(argv, *, claim_fd):
    """Claimed direct helper with a private control channel and bounded exec/reap.

    `stdin` and `stdout` are the channel's two ends: pipes, or on Windows one socket."""
    if os.name == 'nt':
        from hfhost._lifecycle_worker import worker
        return worker.call(_spawn_control_helper_windows, argv, claim_fd)
    admission = claim.inherited(claim_fd, launch=True, deadline=time.monotonic() + X6100_OPEN_S)
    try:
        return _start(argv, claim._fd(claim_fd), admission.fd, False,
                      (subprocess.PIPE,) * 3, True,
                      open_timeout=X6100_OPEN_S, reap_grace=.25, kill_wait=.25)
    finally:
        admission.failed()


def control_channel():
    """The helper's claim, and the ends it reads and writes its parent on."""
    if os.name != 'nt':
        held = claim.inherited(9)
        for stream in (sys.stdin, sys.stdout):
            os.set_inheritable(stream.fileno(), False)
        return held, sys.stdin, sys.stdout
    from . import winproc
    winproc.declare_grace(REAP_GRACE_S)
    admission = claim.received(launch=True)
    if winproc.dies_with_launcher():
        raise SystemExit(CAT_KEYING_CONTAINED)
    admission.opened()
    # The parent sends its end of the socket down stdin, then closes it.
    link = socket.fromshare(sys.stdin.buffer.read())
    link.set_inheritable(False)
    link.send(b'\n')
    return admission.claim, link, link


CAT_KEYING_CONTAINED = (
    'the program that started hfmodem ends everything hfmodem starts, so nothing could unkey the radio after it. '
    'Start hfmodem from a Command Prompt or PowerShell window')


def _spawn_control_helper_windows(argv, claim_fd):
    """The helper runs outside every Job of ours, because its work begins when we are killed."""
    from . import winclaim, winproc
    admission = claim.inherited(claim_fd, launch=True)
    process = here = None
    try:
        def start(flags):
            return winproc.python_suspended(
                argv[1:], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0,
                creationflags=flags | winproc.owned_creation_flags(winproc.creation_flags('supervisor')))
        try:
            process = start(winproc.BREAKAWAY)
        except PermissionError:
            # A Job around us allows no such request. The helper itself says whether it matters.
            process = start(0)
        started, _ = winclaim.process_info(process.pid, handle=int(process._handle))
        child = NativeChild(process.pid, started, None, None, process.stderr, process)
        coexist.event('native_spawn', child_pid=child.pid, child_started=started, argv=argv)
        _record_launch(child._win_entry, claim_fd, role='python')
        winproc.resume(child._win_entry)
        here, there = socket.socketpair()
        # Ours stays open until the helper has its own copy, and only its death then ends the channel.
        with there:
            with suppress(OSError), process.stdin:
                process.stdin.write(there.share(process.pid))
            deadline = time.monotonic() + X6100_OPEN_S
            while not select.select([here], [], [], POLL_S)[0]:
                if process.poll() is not None:
                    raise claim.ClaimError(process.stderr.read().decode(errors='replace').strip())
                if time.monotonic() >= deadline:
                    raise claim.ClaimError('the CAT keying helper did not start')
            here.recv(1)
        child.stdin = child.stdout = here
        return child
    except BaseException:
        if process is not None:
            process.kill()
            process.wait(KILL_WAIT_S)
        if here is not None:
            here.close()
        raise
    finally:
        admission.failed()


@dataclass
class _Probes:
    """Listener evidence gathered during one open, worded only if the open fails."""
    count: int = 0
    timeouts: int = 0
    slowest: float = 0.
    owners: set = field(default_factory=set)
    answered: bool = False

    def explain(self, reason, child, config):
        """The reason with this history appended; the bare reason if wording it fails."""
        try:
            device = config.get('cat_device')
            if (device and not hamlib.networked(device) and not self.answered
                    and self.count > self.timeouts and self.owners <= {child.pid}):
                model, baud = config['argv'][2], config['argv'][6]
                port = "the K4's first USB serial port" if model == '2047' else "the CAT port"
                reason = (f"The radio did not answer in time on {device} at {baud} baud. "
                          f"Check {port} and match the speed to the radio's CAT setting. "
                          "Close any other program using the port. "
                          f"Use Hamlib 4.6 or later for get_conf. {reason}")
            owners = sorted(self.owners)
            shown = ", ".join(map(str, owners[:4])) or "none"
            if len(owners) > 4:
                shown += f" and {len(owners) - 4} more"
            if child.alive():
                state = "alive"
            else:
                code = child.exit_code
                state = "exited" if code is None else f"exited {code}"
            return (f"{reason}: {self.count} owner probes, {self.timeouts} timed out, "
                    f"slowest {self.slowest:.2f} s, last owners {shown}, "
                    f"Hamlib answer {'seen' if self.answered else 'never seen'}, child {child.pid} {state}")
        except Exception:
            return reason


def _listener_owned(child, endpoint, *, deadline, cancelled, probes=None):
    probes = probes or _Probes()
    if cancelled():
        raise NativeSpawnError("native supervisor interrupted", child)
    started = time.monotonic()
    remaining = deadline - started
    if remaining <= 0:
        return False
    probes.count += 1
    host, port = endpoint
    if os.name == "nt":
        from .down import listeners
        try:
            owners = listeners(port, host, deadline=deadline, cancelled=cancelled)
        except claim.ClaimError:
            now = time.monotonic()
            probes.slowest = max(probes.slowest, now - started)
            if now >= deadline:
                probes.timeouts += 1
            raise
    else:
        from .down_posix import listeners
        # lsof takes most of a second on a loaded machine, so a short probe can
        # time out every attempt; the cap keeps one wedged lsof from taking the
        # whole open. An interrupt waits for the running lsof, up to the cap.
        try:
            owners = listeners(port, timeout=min(2., remaining))
        except subprocess.TimeoutExpired:
            probes.timeouts += 1
            probes.slowest = max(probes.slowest, time.monotonic() - started)
            return False
    now = time.monotonic()
    probes.slowest = max(probes.slowest, now - started)
    probes.owners = owners
    return (not cancelled() and now < deadline
            and owners == {child.pid} and child.alive())


def _child_listener_ready(child, endpoint, *, deadline, cancelled, probes):
    if not (_listener_owned(child, endpoint, deadline=deadline, cancelled=cancelled, probes=probes)
            and _listener_ready(endpoint, deadline=deadline, cancelled=cancelled)):
        return False
    probes.answered = True
    return _listener_owned(child, endpoint, deadline=deadline, cancelled=cancelled, probes=probes)


def _listener_ready(endpoint, *, deadline, cancelled):
    """A connect alone is not evidence; require a Hamlib configuration answer.

    Every socket operation shares the observation deadline and polls interrupt
    state, including a listener that accepts but never finishes its reply.
    """
    def budget():
        if cancelled():
            raise NativeSpawnError("native supervisor interrupted")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("native observation deadline")
        return min(POLL_S, remaining)

    host, port = endpoint
    try:
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET,
                           socket.SOCK_STREAM) as connection:
            connection.settimeout(budget())
            connection.connect((host, port))
            pending = b"\\get_conf ptt_type\n"
            while pending:
                connection.settimeout(budget())
                try:
                    sent = connection.send(pending)
                except socket.timeout:
                    continue
                if not sent:
                    return False
                pending = pending[sent:]
            response = bytearray()
            while b"\n" not in response and len(response) < 1024:
                connection.settimeout(budget())
                try:
                    data = connection.recv(1024 - len(response))
                except socket.timeout:
                    continue
                if not data:
                    return False
                response.extend(data)
            budget()
            answer = bytes(response).split(b"\n", 1)[0].strip()
            return b"\n" in response and re.fullmatch(
                rb"(?:ptt_type=)?(?:None|RIG|RIGMICDATA|DTR|RTS|PARALLEL|CM108|GPIO|GPION)",
                answer) is not None
    except OSError:
        return False


def _output_ready(fd, output, observed):
    if output is not None:
        try:
            info = Path(output).stat()
            current = (info.st_dev, info.st_ino, info.st_size)
            initial = observed.get("file")
            # An empty file is no baseline: ffmpeg creates the output before writing the
            # header, and a header is not captured audio.
            if (initial is None or initial[2] == 0 or current[:2] != initial[:2]
                    or current[2] < initial[2]):
                observed["file"] = current
                return False
            return current[2] > initial[2]
        except FileNotFoundError:
            observed.pop("file", None)
            return False
        except OSError:
            return False
    if os.name == "nt":
        from . import winproc
        return winproc.pipe_available(fd) > 0
    count = array.array("i", [0])
    fcntl.ioctl(fd, termios.FIONREAD, count, True)
    return count[0] > 0


def _record(path, data):
    temporary = path.with_name(path.name + ".tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _reply(fd, data):
    payload = (json.dumps(data) + "\n").encode()
    while payload:
        payload = payload[os.write(fd, payload):]


def _observe_posix(child, config, interrupted):
    """Return whether the child's output was seen: only that evidence outlives the child."""
    timeout = config.get('open_timeout', OPEN_TIMEOUT_S)
    deadline = time.monotonic() + timeout
    observed = {}
    probes = _Probes()
    while True:
        if interrupted():
            raise NativeSpawnError("native supervisor interrupted", child)
        if not child.alive():
            raise NativeSpawnError("native child exited before acknowledgement", child)
        if time.monotonic() >= deadline:
            reason = f"native open timed out after {timeout:g} s"
            if config.get("listener") is not None:
                reason = probes.explain(reason, child, config)
            raise NativeSpawnError(reason, child)
        output = False
        if config.get("listener") is not None:
            ready = _child_listener_ready(child, config["listener"], deadline=deadline,
                                          cancelled=interrupted, probes=probes)
            if config.get('nodes'):
                ready = ready and _opened(child.pid, config['nodes'])
        else:
            # A radio reached over the network has no device to be seen opening.
            ready = _opened(child.pid, config["nodes"]) or not (config["audio"] or config["nodes"])
            # Sampled even when a held node already readies the child: only seen output
            # lets a child that then exits be acknowledged.
            output = config["audio"] and _output_ready(config["output_fd"], config["output"], observed)
            ready = ready or output
        if ready:
            if interrupted() or time.monotonic() >= deadline:
                continue
            if not (output or child.alive()):
                raise NativeSpawnError("native child exited before acknowledgement", child)
            return output
        time.sleep(min(POLL_S, max(0, deadline - time.monotonic())))


def _wait_for_exit(owner, child, ready=lambda: None):
    if hasattr(select, "kqueue"):
        queue = select.kqueue()
        def watch(pid):
            queue.control([select.kevent(pid, filter=select.KQ_FILTER_PROC,
                           flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                           fflags=select.KQ_NOTE_EXIT)], 0, 0)
        try:
            watch(owner)
            try:
                watch(child)
            except ProcessLookupError:
                # kqueue refuses an exited, unreaped child, which pidfd_open accepts;
                # there is nothing left to watch, but the owner must still be ours.
                ready()
                return
            ready()
            queue.control(None, 1, None)
        except ProcessLookupError:
            return
        finally:
            queue.close()
    else:
        descriptors = []
        try:
            for pid in (owner, child):
                descriptors.append(os.pidfd_open(pid))
            ready()
            select.select(descriptors, [], [])
        except ProcessLookupError:
            return
        finally:
            for fd in descriptors:
                os.close(fd)


def _owner_identity():
    owner = os.environ.get("HFMODEM_OWNER_PID")
    if owner is None:
        return None
    started = os.environ.get("HFMODEM_OWNER_STARTED")
    if not started:
        raise NativeSpawnError("HFMODEM_OWNER_PID requires HFMODEM_OWNER_STARTED")
    try:
        pid = int(owner)
        if pid <= 0:
            raise ValueError
    except ValueError as exc:
        raise NativeSpawnError("invalid HFMODEM_OWNER_PID") from exc
    return pid, started


def _close_fds_except(kept):
    directories = ("/proc/self/fd", "/dev/fd") if sys.platform == "linux" else (
        "/dev/fd", "/proc/self/fd")
    for directory in directories:
        try:
            descriptors = os.listdir(directory)
        except OSError:
            continue
        for name in descriptors:
            fd = int(name)
            if fd >= 3 and fd != kept:
                try:
                    os.close(fd)
                except OSError as exc:
                    if exc.errno != errno.EBADF:
                        raise
        return
    os.closerange(3, kept)
    os.closerange(kept + 1, os.sysconf("SC_OPEN_MAX"))


def _owner_watchdog(child, owner, started):
    reader, writer = os.pipe()
    try:
        watcher = os.fork()
        if watcher == 0:
            try:
                os.close(reader)
                for sig in signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}:
                    signal.signal(sig, signal.SIG_DFL)
                # A lost supervisor must still reach child teardown.
                signal.signal(signal.SIGPIPE, signal.SIG_IGN)
                # Retain only readiness; inherited pipes and claims would keep the launch alive.
                _close_fds_except(writer)
                def ready():
                    if claim.process_started(owner) != started:
                        raise NativeSpawnError("owner identity changed")
                    os.write(writer, b"1")
                    os.close(writer)
                _wait_for_exit(owner, child.pid, ready=ready)
            finally:
                try:
                    _end(NativeChild(child.pid, child.started, None, None, None))
                finally:
                    os._exit(0)
        os.close(writer)
        writer = None
        if not select.select([reader], [], [], OPEN_TIMEOUT_S)[0] or os.read(reader, 1) != b"1":
            raise NativeSpawnError("owner watchdog failed to register", child)
    finally:
        os.close(reader)
        if writer is not None:
            os.close(writer)


def _supervise(config):
    if os.name == "nt":
        return _supervise_windows(config)
    interrupted = []
    for sig in (signal.SIGTERM, signal.SIGINT, posix.SIGHUP):
        signal.signal(sig, lambda signum, frame: interrupted.append(signum))
    admission = child = record = None
    completed = False
    try:
        owner = _owner_identity()
        admission = claim.inherited(config["claim"], launch=True)
        started = claim.process_started(os.getpid())
        directory = claim.claim_path().with_name("rig.claim.native.d")
        directory.mkdir(mode=0o700, exist_ok=True)
        record = directory / f"{os.getpid()}-{started}"
        data = dict(pid=os.getpid(), started=started, argv=config["argv"],
                    run=os.environ.get("HFMODEM_COEXIST_RUN"))
        _record(record, data)
        coexist.event("native_supervisor", started=started, argv=config["argv"])
        coexist.checkpoint("native_before_spawn")
        if interrupted:
            raise NativeSpawnError("native supervisor interrupted")
        child = _start(config["argv"], config["claim"], admission.fd, False,
                       config["streams"])
        coexist.checkpoint("native_before_child_publication")
        data.update(child_pid=child.pid, child_started=child.started)
        _record(record, data)
        coexist.checkpoint("native_after_child_publication")
        output = _observe_posix(child, config, lambda: bool(interrupted))
        coexist.checkpoint("native_before_acknowledgement")
        if interrupted:
            raise NativeSpawnError("native supervisor interrupted")
        # A short capture can finish once its output is seen; its exit then rides the reply.
        if child.alive():
            if owner is not None:
                _owner_watchdog(child, *owner)
        elif not output:
            raise NativeSpawnError("native child exited before acknowledgement", child)
        elif owner is not None and claim.process_started(owner[0]) != owner[1]:
            # The reaped pid may name another process now, so it gets no watchdog.
            raise NativeSpawnError("owner identity changed", child)
        fcntl.flock(admission.fd, fcntl.LOCK_UN)
        completed = True
        record.unlink(missing_ok=True)
        coexist.event("native_admitted", child_pid=child.pid, child_started=child.started)
        coexist.checkpoint("native_after_acknowledgement")
        if interrupted:
            raise NativeSpawnError("native supervisor interrupted")
        _reply(config["status"], dict(pid=child.pid, started=child.started,
                                      returncode=child._process.poll()))
        return 0
    except BaseException as exc:
        if child is None and isinstance(exc, NativeSpawnError):
            child = exc.child
        if child is not None:
            try:
                completed = _end(child)
            except Exception:
                completed = False
        else:
            completed = True
        if completed and record is not None:
            record.unlink(missing_ok=True)
        message = str(exc)
        if not completed:
            message += "; termination unresolved"
        try:
            _reply(config["status"], dict(error=message, pid=child.pid if child else None,
                                          started=child.started if child else None))
        except OSError:
            pass
        return 1
    finally:
        if admission is not None:
            admission.failed()


if os.name == "nt":
    class _WindowsPopen(subprocess.Popen):
        _launch_record = None
        _exit_unpublished = False

        def publish_exit(self):
            if self.returncode is not None and self._launch_record is not None:
                from hfhost._lifecycle_worker import worker
                worker.call(self._publish_exit)

        def _exited(self):
            # The stop ladder reads exit status through poll() and wait(). A
            # record that cannot be written is not an unobservable process:
            # it stays pending for the next observation and for stop to report.
            try:
                self.publish_exit()
            except Exception:
                if not self._exit_unpublished:
                    self._exit_unpublished = True
                    logging.getLogger(__name__).warning(
                        'pid %s exit record not published', self.pid, exc_info=True)

        def _publish_exit(self):
            if self.returncode is not None and self._launch_record is not None:
                from . import winproc
                with winproc._launch_lock:
                    if self._launch_record is not None:
                        winproc._update_launch(self._launch_record, "exited")
                        self._launch_record = None

        def wait(self, timeout=None):
            code = super().wait(timeout)
            self._exited()
            return code

        def poll(self):
            code = super().poll()
            self._exited()
            return code


def _start_windows(argv, claim_fd, streams, *, role, device=None, own_session=False):
    from hfhost._lifecycle_worker import worker
    return worker.call(_start_windows_owned, argv, claim_fd, streams, role=role,
                       device=device, own_session=own_session)


def _record_launch(entry, claim_fd, *, role, device=None):
    """Record a suspended child and give it the claim; it may be resumed after this."""
    from . import winclaim, winproc
    checkpoint = winproc._inspect_checkpoint
    winproc.create_launch(entry, role=role, device=device, grace=REAP_GRACE_S)
    checkpoint("native_after_record")
    pushed = {"claim": winproc.push_handle(entry, winclaim.handle(claim._fd(claim_fd)))}
    winproc.advance_launch(entry, "created", handles=pushed)
    checkpoint("native_after_push_claim")
    winproc.advance_launch(entry, "resuming")
    checkpoint("native_after_resuming")


def _start_windows_owned(argv, claim_fd, streams, *, role, device=None, own_session=False):
    from . import winclaim, winproc, winownership
    from .winconsole import child_streams
    streams = child_streams(streams)
    checkpoint = winproc._inspect_checkpoint
    python = os.path.normcase(os.path.abspath(argv[0])) in {
        os.path.normcase(os.path.abspath(path)) for path in (sys.executable, sys._base_executable)}
    flags = winproc.owned_creation_flags(
        winproc.creation_flags(role, python=python, own_session=own_session))
    child = owner = None
    admission = claim.inherited(claim_fd, launch=True)
    def prepare(process):
        nonlocal child
        started, _ = winclaim.process_info(process.pid, handle=int(process._handle))
        child = NativeChild(process.pid, started, process.stdin, process.stdout,
                            process.stderr, process)
        entry = child._win_entry
        process._hfmodem_launch_entry = entry
        process._launch_record = entry
        entry._lifecycle_process = process
        coexist.event("native_spawn", child_pid=child.pid, child_started=started, argv=argv)
        checkpoint("native_after_creation")
        _record_launch(entry, claim_fd, role=role, device=device)
    def request(process):
        if winproc.notify("stop", child._win_entry):
            return True
        if child.stdin is not None and not child.stdin.closed:
            result = winproc.bounded_write(child.stdin, b'q\n')
            if not result.confirmed:
                raise claim.ClaimError('native stop write unresolved')
            return result.status == 'written'
        return False
    try:
        owner = winownership.spawn(claim_fd, argv, prepare=prepare, native=not python,
                                   request_stop=request, creationflags=flags,
                                   resume_process=lambda proc: winproc.resume(child._win_entry),
                                   process_type=_WindowsPopen, bufsize=0,
                                   stdin=streams[0], stdout=streams[1], stderr=streams[2])
        checkpoint("native_after_resume")
        return child
    except BaseException as exc:
        if owner is not None:
            winownership.stop(owner.proc, REAP_GRACE_S)
        raise NativeSpawnError(str(exc), child) from exc
    finally:
        admission.failed()


def _check_windows_child(child):
    if not child.alive():
        code = child._process.poll() if child._process is not None else None
        detail = "" if code is None else f" (exit code {code})"
        raise NativeSpawnError("native child exited before acknowledgement" + detail, child)


def _observe_windows(child, config, interrupted):
    from . import winproc
    deadline = time.monotonic() + max(OPEN_TIMEOUT_S, config.get('open_timeout', 0))
    coexist.event("native_observing", child_pid=child.pid, deadline=deadline)
    observed = {}
    probes = _Probes()
    program = Path(config["argv"][0]).name
    def timed_out():
        reason = (f"{program} never produced audio" if config["audio"] else
                  probes.explain(f"{program} never answered on {config['listener']}", child, config)
                  if config.get("listener") is not None else
                  f"{program} never opened {config['port']}")
        return NativeSpawnError(reason, child)
    while True:
        if interrupted():
            raise NativeSpawnError("native supervisor interrupted", child)
        _check_windows_child(child)
        if not (config["audio"] or config["nodes"] or config.get("listener")):
            return
        if time.monotonic() >= deadline:
            raise timed_out()
        ready = False
        try:
            if config["audio"]:
                ready = _output_ready(config["output_fd"], config["output"], observed)
            elif config.get("listener") is not None:
                ready = _child_listener_ready(child, config["listener"], deadline=deadline,
                                              cancelled=interrupted, probes=probes)
            else:
                result = winproc.device_holders(
                    [child._win_entry], {config["port"]: config["nodes"][0]},
                    deadline=deadline, cancelled=interrupted)
        except (claim.ClaimError, OSError) as exc:
            _check_windows_child(child)
            if (isinstance(exc, claim.ClaimError) and config.get("listener") is not None
                    and not interrupted() and time.monotonic() >= deadline):
                raise timed_out() from exc
            raise
        if not config["audio"] and config.get("listener") is None:
            if interrupted() or time.monotonic() >= deadline:
                continue
            _check_windows_child(child)
            if result.status == "unavailable":
                raise NativeSpawnError(result.message, child)
            if result.message and result.status != "busy":
                raise NativeSpawnError(f"inspection unavailable: {result.message}", child)
            walk = result.entries.get(child.pid)
            if walk is not None and walk.message:
                raise NativeSpawnError(walk.message, child)
            ready = walk is not None and config["port"] in walk.devices
        if ready:
            if interrupted() or time.monotonic() >= deadline:
                continue
            _check_windows_child(child)
            return
        time.sleep(min(POLL_S, max(0, deadline - time.monotonic())))


def _supervise_windows(config):
    from . import winproc
    interrupted = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, posix.SIGHUP):
        signal.signal(sig, lambda *args: interrupted.set())
    posix.on_stop(interrupted.set)
    winproc.declare_grace(REAP_GRACE_S + KILL_WAIT_S + 1)
    admission = child = status = None
    replied = False
    try:
        admission = claim.received(launch=True)
        status = claim.extra("status")
        streams = tuple(claim.extra(name) for name in ("stdin", "stdout", "stderr"))
        config["output_fd"] = claim.extra("output")
        coexist.event("native_supervisor", started=admission.record.started, argv=config["argv"])
        winproc._inspect_checkpoint("native_before_spawn")
        if interrupted.is_set():
            raise NativeSpawnError("native supervisor interrupted")
        child = _start_windows(config["argv"], admission.claim, streams, role="native",
                               device=config.get("device"))
        _observe_windows(child, config, interrupted.is_set)
        winproc._inspect_checkpoint("native_before_acknowledgement")
        if interrupted.is_set():
            raise NativeSpawnError("native supervisor interrupted", child)
        _check_windows_child(child)
        winproc.advance_launch(child._win_entry, "acknowledged")
        winproc.advance_launch(admission.record, "acknowledged")
        admission.failed()
        coexist.event("native_admitted", child_pid=child.pid, child_started=child.started)
        winproc._inspect_checkpoint("native_after_acknowledgement")
        if interrupted.is_set():
            raise NativeSpawnError("native supervisor interrupted", child)
        _reply(status, dict(pid=child.pid, started=child.started))
        replied = True
        winproc._inspect_checkpoint("native_after_reply")
        return 0
    except BaseException as exc:
        if replied:
            return 0
        if child is None and isinstance(exc, NativeSpawnError):
            child = exc.child
        gone = child is None
        if child is not None:
            try:
                gone = _end(child)
                if gone:
                    child._process.wait(timeout=0)
            except Exception:
                gone = False
        message = str(exc) + ("" if gone else "; termination unresolved")
        if status is not None:
            try:
                _reply(status, dict(error=message, pid=child.pid if child else None,
                                   started=child.started if child else None))
            except OSError:
                pass
        return 1
    finally:
        if admission is not None:
            admission.failed()


def _spawn_windows(argv, *, claim_fd, cleanup_fd, long_lived, device, streams, own_session):
    from hfhost._lifecycle_worker import worker
    return worker.call(_spawn_windows_owned, argv, claim_fd=claim_fd, cleanup_fd=cleanup_fd,
                       long_lived=long_lived, device=device, streams=streams, own_session=own_session)


def _spawn_windows_owned(argv, *, claim_fd, cleanup_fd, long_lived, device, streams, own_session):
    from . import winproc, winownership
    if cleanup_fd is not None:
        raise claim.ClaimError(WINDOWS_SHELL_UNSUPPORTED)
    argv = list(map(os.fspath, argv))
    if not argv:
        raise ValueError("empty native command")
    long_lived = _long_lived(argv, long_lived)
    observation = _observation(argv, device) if long_lived else None
    child = _start_windows(argv, claim_fd, streams or (subprocess.PIPE,) * 3,
                           role="native" if long_lived else "one-shot", device=device,
                           own_session=own_session or long_lived)
    try:
        if long_lived:
            nodes, output, audio, listener = observation
            config = dict(argv=argv, nodes=nodes, output=output, audio=audio, device=device,
                          listener=listener, output_fd=child.stdout.fileno() if child.stdout else None,
                          port=None if audio or listener is not None else _serial_device(argv, device))
            _observe_windows(child, config, lambda: winownership.cancelled(claim_fd))
            if winownership.cancelled(claim_fd):
                raise NativeSpawnError('claim release cancelled native acknowledgement', child)
            _check_windows_child(child)
            winproc.advance_launch(child._win_entry, 'acknowledged')
            coexist.event('native_admitted', child_pid=child.pid, child_started=child.started)
        if winownership.cancelled(claim_fd):
            raise NativeSpawnError('claim release cancelled native launch', child)
        return child
    except BaseException as exc:
        try:
            _end(child)
        except BaseException as cleanup_error:
            raise NativeSpawnError(f'{exc}; retirement unresolved: {cleanup_error}', child) from exc
        raise


def spawn_native(argv, *, claim_fd, cleanup_fd=None, long_lived=False, device=None,
                 own_session=False, streams=None, owned=False, timeout=None):
    """`own_session` puts a one-shot in a session of its own, out of reach of the
    terminal's Ctrl-C; a long-lived child always has one, under its supervisor.
    `owned` ends a long-lived child when this process ends, however that happens.
    `timeout` bounds a POSIX one-shot's admission and exec, and kills one that is late."""
    return _spawn_native(argv, claim_fd=claim_fd, cleanup_fd=cleanup_fd, long_lived=long_lived,
                         device=device, own_session=own_session, streams=streams, owned=owned, timeout=timeout)


def _spawn_native(argv, *, claim_fd, cleanup_fd=None, long_lived=False, device=None,
                  streams=None, own_session=False, owned=False, timeout=None):
    deadline = None if timeout is None else time.monotonic() + timeout
    if os.name == "nt":
        return _spawn_windows(argv, claim_fd=claim_fd, cleanup_fd=cleanup_fd,
                              long_lived=long_lived, device=device,
                              streams=streams, own_session=own_session)
    _owner_identity()
    argv = [os.fspath(arg) for arg in argv]
    if not argv:
        raise ValueError("empty native command")
    long_lived = _long_lived(argv, long_lived)
    if cleanup_fd is not None and long_lived:
        raise claim.ClaimError("cleanup native children must be one-shots")
    observation = _observation(argv, device) if long_lived else None
    admission = None
    try:
        if cleanup_fd is None:
            admission = claim.inherited(claim_fd, launch=True,
                                        **({} if deadline is None else dict(deadline=deadline)))
            hold_fd = admission.fd
        else:
            hold_fd = claim.verify_cleanup(cleanup_fd)
            claim.inherited(claim_fd)
        claim_fd = claim._fd(claim_fd)
        if not long_lived:
            return _start(argv, claim_fd, hold_fd, cleanup_fd is not None,
                          streams or (subprocess.PIPE,) * 3, own_session,
                          **({} if deadline is None else
                             dict(open_timeout=max(0., deadline - time.monotonic()), reap_grace=0)))
        with _Descriptors() as stack:
            inherited = _dup(claim_fd, stack)
            status_read, status_write = _pipe(stack)
            stdin_read, stdin_write = _pipe(stack)
            stdout_read, stdout_write = _pipe(stack)
            stderr_read, stderr_write = _pipe(stack)
            nodes, output, audio, listener = _Observation(*observation)
            child_streams = (stdin_read, stdout_write, stderr_write)
            if streams is not None:
                if audio and output is None:
                    raise claim.ClaimError("shell capture requires file output; use spawn_native for pipes")
                child_streams = tuple(_dup(i if stream is None else stream, stack)
                                      for i, stream in enumerate(streams))
            config = dict(argv=argv, claim=inherited, status=status_write,
                          streams=child_streams,
                          output_fd=stdout_read, output=output, nodes=nodes, audio=audio,
                          listener=listener)
            env = dict(os.environ, HFMODEM_OWNER_PID=str(os.getpid()),
                       HFMODEM_OWNER_STARTED=claim.process_started(os.getpid())) if owned else None
            process = _helper("--supervise", config, start_new_session=True, env=env,
                              pass_fds=(inherited, status_write, *child_streams, stdout_read),
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
            # These copies must close before EOF can report a dead supervisor.
            stack.close(status_write)
            stack.close(stdin_read)
            stack.close(stdout_write)
            stack.close(stderr_write)
            result = bytearray()
            deadline = time.monotonic() + OPEN_TIMEOUT_S + REAP_GRACE_S + KILL_WAIT_S + 15
            while b"\n" not in result:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    process.terminate()
                    raise NativeSpawnError("native supervisor response timed out; termination unresolved")
                ready, _, _ = select.select([status_read], [], [], min(remaining, POLL_S))
                if ready:
                    chunk = os.read(status_read, 16384)
                    if not chunk:
                        process.wait(timeout=KILL_WAIT_S)
                        raise NativeSpawnError("native supervisor exited without acknowledgement")
                    result.extend(chunk)
            reply = json.loads(result)
            process.wait(timeout=KILL_WAIT_S)
            child = None
            if reply.get("pid") is not None:
                pipes = (None, None, None) if streams is not None else [
                    os.fdopen(os.dup(fd), mode, buffering=0) for fd, mode in
                    ((stdin_write, "wb"), (stdout_read, "rb"), (stderr_read, "rb"))]
                child = NativeChild(reply["pid"], reply["started"], *pipes,
                                    returncode=reply.get("returncode"))
            if "error" in reply:
                raise NativeSpawnError(reply["error"], child)
            return child
    finally:
        if admission is not None:
            admission.failed()


def _exit_status(code):
    return code if code >= 0 else 128 - code


def shell_spawn(args):
    if os.name == "nt":
        raise claim.ClaimError(WINDOWS_SHELL_UNSUPPORTED)
    timeout = args.timeout
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0
                                or timeout > claim.ADMISSION_TIMEOUT):
        raise claim.ClaimError("native timeout must be in (0, 30] seconds")
    argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    if not argv:
        raise claim.ClaimError("empty native command")
    if not _long_lived(argv, args.long_lived) and timeout is None:
        raise claim.ClaimError("native one-shot requires --timeout")
    child = _spawn_native(argv, claim_fd=args.fd, cleanup_fd=args.cleanup,
                          long_lived=args.long_lived, device=args.device,
                          streams=(None, None, None))
    if _long_lived(argv, args.long_lived):
        print(f"CLAIM NATIVE {child.pid} {child.started}", flush=True)
        return _exit_status(child.returncode or 0)
    stopped = threading.Event()
    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT, posix.SIGHUP):
        previous[sig] = signal.signal(sig, lambda signum, frame: stopped.set())
    try:
        deadline = time.monotonic() + timeout
        while not stopped.is_set() and child.alive():
            if time.monotonic() >= deadline:
                break
            stopped.wait(POLL_S)
        if child.alive():
            if not _end(child, grace=5.0):
                raise NativeSpawnError(f"termination unresolved for pid {child.pid}", child)
            return 124
        return _exit_status(child._process.wait(timeout=KILL_WAIT_S))
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    operation, configuration = sys.argv[1:]
    raise SystemExit((_exec if operation == "--exec" else _supervise)(json.loads(configuration)))
