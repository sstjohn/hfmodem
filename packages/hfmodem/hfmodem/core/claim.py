# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import secrets
import signal
import stat
import subprocess
import sys
import time

from . import coexist, hamlib, paths, posix, radio_slots, winclaim

fcntl = posix.module("fcntl")
pwd = posix.module("pwd")

MAX_NONCE = 2**40
ADMISSION_TIMEOUT = 30.0
_LINE_LIMIT = 16384
_adopted = None
_reserved = None


class ClaimError(RuntimeError):
    pass


class ClaimBusy(ClaimError):
    pass


class LineUnreadable(ClaimError):
    """The PTT line gave no reading, neither low nor high."""


class DiscoveryChanged(ClaimError):
    pass


def _state_root():
    chosen = os.environ.get("HFMODEM_STATE_DIR")
    if coexist.enabled() and chosen:
        return Path(chosen)
    if coexist.test_run():
        raise ClaimError("test run without both HFMODEM_COEXIST_HARNESS and "
                         "HFMODEM_STATE_DIR; refusing the operator's state directory")
    if os.name == "nt":
        return paths.windows_dir("state")
    return Path(pwd.getpwuid(os.getuid()).pw_dir) / ".local/state/hfmodem"


def state_dir():
    try:
        return radio_slots.directory(_state_root())
    except ValueError as error:
        raise ClaimError(str(error)) from error


@contextmanager
def _coordinate(path, devices=None, *, cleanup=False):
    try:
        with radio_slots.register(_state_root(), path, devices, cleanup=cleanup):
            yield
    except (OSError, ValueError) as error:
        raise ClaimError(f'Cannot check other radios: {error}') from error


def claim_path():
    return state_dir() / "rig.claim"


def mutex_path():
    return state_dir() / "rig.claim.cleanup"


def _open(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)


def bootstrap():
    for path in (claim_path(), mutex_path()):
        if os.name == "nt":
            winclaim.bootstrap(path)
            continue
        fd = _open(path)
        try:
            _check_inode(fd, path)
        finally:
            _close(fd)
    return claim_path(), mutex_path()


def _inode(fd):
    try:
        info = os.fstat(fd)
    except OSError as exc:
        if exc.errno != errno.EBADF:
            raise
        return None
    return info.st_dev, info.st_ino


def _is_claim(identity):
    try:
        info = os.stat(claim_path())
    except (FileNotFoundError, ClaimError):
        return False
    return identity == (info.st_dev, info.st_ino)


def reserve():
    """Hold descriptor 9 on the null device from process start, so no file opened
    later lands where a POSIX claim goes. An inherited claim keeps 9; anything else
    inherited there has no writer in this process and is replaced."""
    global _reserved
    if os.name == "nt" or _reserved is not None:
        return
    held = _inode(9)
    if held is not None and _is_claim(held):
        return
    fd = os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)
    if fd != 9:
        os.dup2(fd, 9, inheritable=False)
        os.close(fd)
    _reserved = _inode(9)


def vacate():
    """Descriptor 9's reservation or claim, set aside for a claim to take its place;
    None when 9 is free. Any other file there was opened by this process after
    start, and whatever writes to it by number would write into the claim."""
    if os.name == "nt":
        return None
    held = _inode(9)
    if held is None:
        return None
    if held != _reserved and not _is_claim(held):
        raise ClaimError("descriptor 9 is open on another file; a claim placed there "
                         "would take that file's writes")
    return fcntl.fcntl(9, fcntl.F_DUPFD_CLOEXEC, 10)


def restore(saved):
    if saved is not None:
        os.dup2(saved, 9, inheritable=False)
        os.close(saved)


def _fd(value):
    fd = value.fd if isinstance(value, ClaimDescriptor) else value
    if type(fd) is not int or fd < 3:
        raise ClaimError("missing inherited station claim descriptor")
    return fd


@dataclass(frozen=True)
class ClaimDescriptor:
    fd: int

    def pread(self, size=_LINE_LIMIT, offset=0):
        if os.name == "nt":
            return winclaim.read_record(claim_path(), fd=self.fd, size=size, offset=offset)
        return os.pread(self.fd, size, offset)

    def fstat(self):
        return os.fstat(self.fd)

    def offset(self):
        if os.name == "nt":
            return winclaim.offset(self.fd)
        return os.lseek(self.fd, 0, os.SEEK_CUR)


def _owned_regular(fd, *, info=None):
    if os.name == "nt":
        return winclaim.owned_regular(winclaim.handle(fd))
    info = os.fstat(fd) if info is None else info
    return stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()


def _close(fd):
    global _adopted
    if os.name == "nt":
        with winclaim.lock:
            if _adopted is not None and _adopted[0] == fd:
                _adopted = None
            winclaim.forget(fd)
            os.close(fd)
        return
    os.close(fd)


def _check_inode(fd, path):
    if os.name == "nt":
        return winclaim.check_inode(fd, path)
    try:
        owned, named = os.fstat(fd), path.stat()
    except OSError as exc:
        raise ClaimError(f"descriptor does not name {path}: {exc.strerror}") from None
    if (not _owned_regular(fd, info=owned)
            or (owned.st_dev, owned.st_ino) != (named.st_dev, named.st_ino)):
        raise ClaimError(f"descriptor does not name {path}")
    return owned


def check_inode(descriptor):
    return _check_inode(_fd(descriptor), claim_path())


def _linux_process_started(pid, proc=Path("/proc")):
    try:
        text = (proc / str(pid) / "stat").read_text(errors="surrogateescape")
        opening, closing = text.find("("), text.rfind(")")
        fields = text[closing + 1:].split()
        if (opening < 1 or closing < opening or text[:opening].strip() != str(pid)
                or len(fields) <= 19 or not re.fullmatch(r"[0-9]+", fields[19])):
            raise ValueError
        boot = (proc / "sys/kernel/random/boot_id").read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", boot):
            raise ValueError
        return f"linux:{boot}:{fields[19]}"
    except (OSError, ValueError) as exc:
        raise ClaimError(f"cannot identify pid {pid}: {exc}") from exc


def _discovery_timeout(seconds, deadline):
    if deadline is None:
        return seconds
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ClaimError("holder discovery deadline expired")
    return min(seconds, remaining)


def ps_started(pid, lstart=None, *, deadline=None):
    """`ps` start time: what process inventories off Linux record and compare among
    themselves. On Linux it moves with clock steps, so claim holders and inventories
    there use process_started instead."""
    if lstart is None:
        result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="],
                                capture_output=True, text=True, timeout=_discovery_timeout(5, deadline))
        if result.returncode:
            raise ClaimError(f"cannot identify pid {pid}")
        lstart = result.stdout
    value = "_".join(lstart.split())
    if not value:
        raise ClaimError(f"cannot identify pid {pid}")
    return value


def process_started(pid, *, deadline=None):
    if os.name == "nt":
        return winclaim.process_started(pid)
    if sys.platform.startswith("linux"):
        return _linux_process_started(pid)
    return ps_started(pid, deadline=deadline)


def process_matches(pid, started):
    current = process_started(pid)
    if started == current:
        return True
    # Existing Linux holders can still carry the pre-upgrade ps timestamp.
    if current.startswith("linux:") and not started.startswith("linux:"):
        return started == ps_started(pid)
    return False


def _command(pid):
    if os.name == "nt":
        redacted = re.sub(r"(--(?:mail-)?(?:password|passwd|secret|token)(?:=|\s+))\S+",
                          r"\1<redacted>", winclaim.command())
        return " ".join(redacted.split())
    result = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                            capture_output=True, text=True, timeout=5)
    if result.returncode or not result.stdout.strip():
        raise ClaimError(f"cannot identify pid {pid}")
    # Keep the same flag-shaped redaction as tools/lib/ports.sh.
    redacted = re.sub(r"(--(?:mail-)?(?:password|passwd|secret|token)(?:=|\s+))\S+",
                      r"\1<redacted>", result.stdout)
    return " ".join(redacted.split())


@dataclass(frozen=True)
class Holder:
    pid: int
    started: str
    nonce: int
    kind: str = ""
    operation: str = ""
    command: str = ""


def _parse_line(data, *, cleanup=False):
    try:
        if not data.endswith(b"\n") or data.count(b"\n") != 1:
            raise ValueError
        parts = data.decode().rstrip("\n").split(" ", 5)
        if cleanup:
            pid, started, nonce = parts
            kind = operation = command = ""
        else:
            pid, started, kind, operation, nonce, command = parts
        if not all(parts) or not 1 <= int(nonce) <= MAX_NONCE or int(pid) <= 0:
            raise ValueError
        return Holder(int(pid), started, int(nonce), kind, operation, command)
    except (ValueError, UnicodeError):
        raise ClaimError("holder unknown: incomplete holder line") from None


def holder(descriptor, *, cleanup=False, attempts=3):
    fd = None if os.name == "nt" and descriptor is None else _fd(descriptor)
    for attempt in range(attempts):
        try:
            data = (winclaim.read_record(mutex_path() if cleanup else claim_path(), fd=fd)
                    if os.name == "nt" else os.pread(fd, _LINE_LIMIT, 0))
            return _parse_line(data, cleanup=cleanup)
        except ClaimError:
            if attempt + 1 == attempts:
                raise
            coexist.event("holder_retry", fd=fd)
            time.sleep(0.01)


def current_holder(known=None):
    """Who has the rig: the published holder while its process lives, else None.

    Nothing is locked, so asking never turns away a session that is claiming the
    rig. ``known`` is an earlier answer; a holder still the same is not looked up again.
    """
    try:
        return find_holder(known)
    except (ClaimError, subprocess.TimeoutExpired):
        return None


def published():
    """The claim's holder line, or None when it was let go. A holder that died leaves its line behind."""
    try:
        if os.name == "nt":
            data = winclaim.read_record(claim_path()) if claim_path().exists() else b""
        else:
            data = claim_path().read_bytes()[:_LINE_LIMIT]
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ClaimError(f"holder unknown: {exc}") from None
    return _parse_line(data) if data else None


def find_holder(known=None):
    """`current_holder`, but raising when who has the rig cannot be told."""
    found = published()
    if found is None or _exited(found.pid):
        return None
    try:
        if found == known or found.pid == os.getpid() or process_matches(found.pid, found.started):
            return found
    except ClaimError:
        if not _exited(found.pid):
            raise
    return None


def _refusal_path(pid):
    return state_dir() / f"stopped.{pid}"


def refuse(pid, started):
    """Turn away this process's next acquisition: a STOP came while the rig was on its way to it."""
    path = _refusal_path(pid)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f"{path.name}.new")
    draft.write_text(started, encoding="utf-8")
    os.replace(draft, path)


def pardon(pid):
    _refusal_path(pid).unlink(missing_ok=True)


def _check_refused(pid):
    try:
        started = _refusal_path(pid).read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    pardon(pid)
    if process_started(pid) == started:
        raise ClaimError("STOP came while the radio was being handed over; nothing claimed")


def _identity(fd, nonce=None):
    info = os.fstat(fd)
    return dict(start=process_started(os.getpid()), fd=fd, dev=info.st_dev,
                ino=info.st_ino, nonce=nonce)


def _event(name, fd, nonce=None, **fields):
    if coexist.enabled():
        coexist.event(name, **_identity(fd, nonce), **fields)


def _publish(fd, *, kind=None, operation=None, pid=None, cleanup=False):
    pid = os.getpid() if pid is None else pid
    started = process_started(pid)
    nonce = secrets.randbelow(MAX_NONCE) + 1
    if cleanup:
        line = f"{pid} {started} {nonce}\n"
    else:
        if not all(isinstance(s, str) and s and not any(c.isspace() for c in s)
                   for s in (kind, operation)):
            raise ClaimError("kind and operation must be nonempty words")
        line = f"{pid} {started} {kind} {operation} {nonce} {_command(pid)}\n"
    data = line.encode()
    if len(data) >= _LINE_LIMIT:
        raise ClaimError("holder line too long")
    coexist.checkpoint("before_holder_line")
    if os.name == "nt":
        winclaim.publish(fd, data, nonce)
    else:
        os.ftruncate(fd, 0)
        if os.pwrite(fd, data, 0) != len(data):
            raise ClaimError("short holder line write")
        if os.lseek(fd, nonce, os.SEEK_SET) != nonce:
            raise ClaimError("holder nonce seek failed")
    _event("holder_published", fd, nonce, cleanup=cleanup)
    coexist.checkpoint("after_holder_line")
    return nonce


def parse_offset(value):
    if value.startswith("0t"):
        return int(value[2:], 10)
    if value.startswith("0x"):
        return int(value[2:], 16)
    if value.isdecimal():
        return int(value, 10)
    raise ValueError("unrecognised descriptor offset")


def fdinfo_offset(text):
    for line in text.splitlines():
        if line.startswith("pos:"):
            return parse_offset(line.split(":", 1)[1].strip())
    raise ValueError("fdinfo has no pos")


@dataclass(frozen=True)
class Opener:
    pid: int
    fd: int
    offset: int | None
    command: str
    started: str = ""


def parse_lsof(text):
    rows = []
    pid = fd = offset = None
    command = ""

    def append():
        if pid is not None and fd is not None:
            rows.append(Opener(pid, fd, offset, command))

    for line in text.replace("\0", "\n").splitlines():
        key, value = line[:1], line[1:]
        if key == "p":
            append()
            pid, fd, offset, command = int(value), None, None, ""
        elif key == "c":
            command = value
        elif key == "f":
            append()
            match = re.fullmatch(r"(\d+)[a-zA-Z]*", value)
            if pid is None or match is None:
                raise ValueError("unresolved lsof descriptor")
            fd, offset = int(match[1]), None
        elif key == "o":
            offset = parse_offset(value)
        else:
            raise ValueError("unrecognised lsof field")
    append()
    return rows


def _lsof(paths, *, deadline=None):
    paths = [path for path in map(str, paths) if os.path.exists(path)]
    if not paths:
        return ""
    try:
        result = subprocess.run(["lsof", "-w", "+c", "0", "-nP", "-o", "-Fpcfo", "--", *paths],
                                capture_output=True, text=True, timeout=_discovery_timeout(20, deadline))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ClaimError(f"device discovery unavailable: {exc}") from exc
    if result.returncode not in (0, 1) or result.stderr.strip():
        raise ClaimError(f"device discovery failed: {result.stderr.strip()}")
    return result.stdout


def _exited(pid):
    if os.name == "nt":
        return winclaim.process_info(pid)[1]
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def openers(paths, *, lsof=None, fdinfo=None, started=None, platform=None, deadline=None):
    if os.name == "nt":
        raise ClaimError("holder discovery is not supported on Windows")
    if lsof is None:
        lsof = (lambda paths: _lsof(paths, deadline=deadline)) if deadline is not None else _lsof
    if started is None:
        started = (lambda pid: process_started(pid, deadline=deadline)) if deadline is not None else process_started
    platform = platform or sys.platform
    if fdinfo is None:
        fdinfo = lambda pid, fd: Path(f"/proc/{pid}/fdinfo/{fd}").read_text()

    def identity(pid):
        _discovery_timeout(5, deadline)
        try:
            value = started(pid)
        except ClaimError:
            if _exited(pid):
                return None
            raise
        _discovery_timeout(5, deadline)
        return value

    def listing():
        _discovery_timeout(20, deadline)
        value = lsof(paths)
        _discovery_timeout(20, deadline)
        return parse_lsof(value)

    result = []
    try:
        rows = listing()
        identities = {pid: identity(pid) for pid in {row.pid for row in rows}}
        dropped = None in identities.values()
        if rows and not platform.startswith("linux"):
            rows = listing()
        else:
            rows = [row for row in rows if identities[row.pid] is not None]
        for row in rows:
            if identities.get(row.pid) is None:
                raise DiscoveryChanged("openers changed during discovery; retry")
            before = identities[row.pid]
            offset = row.offset
            if platform.startswith("linux"):
                try:
                    offset = fdinfo_offset(fdinfo(row.pid, row.fd))
                except (FileNotFoundError, ProcessLookupError):
                    if not _exited(row.pid):
                        # A live opener closed the descriptor after lsof listed it.
                        raise DiscoveryChanged("openers changed during discovery; retry")
                    dropped = True
                    continue
            after = identity(row.pid)
            if after is None:
                dropped = True
                continue
            if before != after:
                raise ClaimError(f"pid {row.pid} changed during discovery")
            result.append(Opener(row.pid, row.fd, offset, row.command, before))
        if dropped and {row.pid for row in listing()} - {row.pid for row in result}:
            raise DiscoveryChanged("openers changed during discovery; retry")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise ClaimError(f"holder discovery unavailable: {exc}") from exc
    _discovery_timeout(20, deadline)
    return result


def settled_openers(paths, *, attempts=10, deadline=None, **discovery):
    for attempt in range(attempts):
        _discovery_timeout(20, deadline)
        try:
            rows = openers(paths, deadline=deadline, **discovery)
            _discovery_timeout(20, deadline)
            return rows
        except DiscoveryChanged:
            if attempt + 1 == attempts:
                raise
            time.sleep(_discovery_timeout(0.05, deadline))


def holders(descriptor, *, cleanup=False, attempts=10, deadline=None, **discovery):
    fd = _fd(descriptor)
    path = mutex_path() if cleanup else claim_path()
    _check_inode(fd, path)
    published = holder(fd, cleanup=cleanup)
    rows = settled_openers([path], attempts=attempts, deadline=deadline, **discovery)
    return [row for row in rows if row.offset == published.nonce]


def _mutex_busy(fd, **discovery):
    try:
        rows = settled_openers([mutex_path()], **discovery)
        try:
            nonce = holder(fd, cleanup=True).nonce
        except ClaimError:
            nonce = None
        exclusive = [row for row in rows if nonce is not None and row.offset == nonce]
        if exclusive:
            return True, "cleanup in progress (pids " + ", ".join(
                str(pid) for pid in sorted({row.pid for row in exclusive})) + ")"
        if any(row.offset not in (0, None) for row in rows):
            return True, "cleanup in progress (holder unknown)"
        admission = [row for row in rows if row.offset == 0
                     and (row.pid, row.fd) != (os.getpid(), fd)]
        names = ", ".join(str(pid) for pid in sorted({row.pid for row in admission}))
        return False, f"admission in progress ({'pids ' + names if names else 'holder unknown'})"
    except ClaimError:
        return True, "cleanup in progress (holder unknown)"


def _shared(fd=None, *, deadline=None):
    if os.name == "nt":
        return winclaim.shared(fd)
    owned = fd is None
    fd = _open(mutex_path()) if owned else _fd(fd)
    try:
        _check_inode(fd, mutex_path())
        if ClaimDescriptor(fd).offset() != 0:
            raise ClaimError("admission requires a fresh mutex descriptor")
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            _, message = (_mutex_busy(fd) if deadline is None else
                          _mutex_busy(fd, deadline=deadline))
            if message.startswith("admission"):
                message = "cleanup in progress (holder unknown)"
            raise ClaimBusy(message) from None
        _check_inode(fd, mutex_path())
        _event("admission_acquired", fd, 0)
        return fd
    except BaseException:
        _close(fd)
        raise


def cleanup_share():
    """A share of the cleanup mutex: no cleanup starts until `close_share`. Raises ClaimBusy during one."""
    return _shared()


def close_share(fd):
    _event("admission_closed", fd, 0)
    _close(fd)


def mutex(fd=None, *, timeout=ADMISSION_TIMEOUT, pid=None, **discovery):
    if os.name == "nt":
        return winclaim.mutex(fd, timeout=timeout, pid=pid, **discovery)
    fd = _open(mutex_path()) if fd is None else _fd(fd)
    locked = False
    try:
        _check_inode(fd, mutex_path())
        if ClaimDescriptor(fd).offset() != 0:
            raise ClaimError("cleanup requires a fresh mutex descriptor")
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                exclusive, message = _mutex_busy(fd, **discovery)
                if exclusive or time.monotonic() >= deadline:
                    raise ClaimBusy(message) from None
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        _check_inode(fd, mutex_path())
        with _coordinate(mutex_path(), cleanup=True):
            nonce = _publish(fd, pid=pid, cleanup=True)
        _event("cleanup_acquired", fd, nonce)
        coexist.checkpoint("after_mutex")
        return fd
    except BaseException:
        try:
            if locked:
                os.ftruncate(fd, 0)
                _event("cleanup_closed", fd, ClaimDescriptor(fd).offset(), failed=True)
        finally:
            _close(fd)
        raise


def verify_cleanup(fd):
    fd = _fd(fd)
    if os.name == "nt":
        return winclaim.verify_cleanup(fd)
    _check_inode(fd, mutex_path())
    probe = _open(mutex_path())
    try:
        _check_inode(probe, mutex_path())
        try:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ClaimError("cleanup mutex is not held exclusively")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ClaimError("cleanup mutex belongs to another description") from None
    finally:
        _close(probe)
    return fd


@dataclass
class Admission:
    claim: ClaimDescriptor
    fd: int | None
    record: object = None
    active: bool = True

    def opened(self):
        coexist.checkpoint("before_acknowledgement")
        if self.record is not None:
            from . import winproc
            winproc.advance_launch(self.record, "acknowledged")
        self.failed()
        print("CLAIM ADMITTED", flush=True)
        coexist.checkpoint("after_acknowledgement")

    def failed(self):
        # A running child owns acknowledgement; failure leaves admission until exit.
        self.active = False
        if self.fd is not None:
            fd, self.fd = self.fd, None
            try:
                _event("admission_closed", fd, 0)
            finally:
                _close(fd)


def inherited(fd, *, launch=False, deadline=None):
    admission_fd = None
    try:
        if launch is not False:
            source = None if launch is True else launch
            admission_fd = (_shared(source) if deadline is None else
                            _shared(source, deadline=deadline))
        fd = _fd(fd)
        descriptor = ClaimDescriptor(fd)
        check_inode(descriptor)
        coexist.checkpoint("inherited_after_inode")
        if os.name == "nt":
            winclaim.check_access(fd)
        published = holder(descriptor)
        offset = descriptor.offset()
        if offset != published.nonce:
            raise ClaimError("claim descriptor does not possess the holder nonce")
        _event("inherited", fd, published.nonce, offset=offset, verdict=True)
        coexist.checkpoint("after_launch_validation" if launch is not False else "after_inherited")
        return Admission(descriptor, admission_fd) if launch is not False else descriptor
    except BaseException:
        if admission_fd is not None:
            Admission(ClaimDescriptor(-1), admission_fd).failed()
        coexist.event("inherited", verdict=False)
        raise


def adopt():
    global _adopted
    if os.name != "nt":
        raise ClaimError("claim handle adoption requires Windows")
    with winclaim.lock:
        token = winclaim.take_handle("claim")
        if _adopted is not None:
            fd, identity = _adopted
            try:
                if token is not None:
                    h = winclaim.token_handle(str(token))
                    if winclaim.managed(h):
                        raise ClaimError("inherited station claim handle is already managed")
                    raise ClaimError("station claim handle is already adopted")
                entry = winclaim.entries().get(fd)
                if entry is None or entry.role != "adopted":
                    raise ClaimError("adopted claim descriptor is no longer live")
                descriptor = inherited(fd)
                published = holder(descriptor)
                if (published.pid, published.started, published.nonce) != identity:
                    raise ClaimError("adopted claim descriptor changed holder")
            except Exception as exc:
                _adopted = None
                raise ClaimError(f"adopted claim descriptor refused: {exc}") from exc
            from . import winproc
            winproc.install_channels()
            return descriptor
        h = winclaim.token_handle(str(token) if token is not None else "")
        if winclaim.managed(h):
            raise ClaimError("inherited station claim handle is already managed")
        tmp = winclaim.duplicate(h)
        try:
            if not winclaim.names(tmp, claim_path()):
                raise ClaimError("inherited handle does not name the station claim")
        except BaseException as exc:
            winclaim.close_handle(tmp)
            if isinstance(exc, OSError):
                raise ClaimError(f"cannot classify inherited station claim handle: {exc}") from exc
            raise
        try:
            fd = winclaim._crt(tmp, os.O_RDWR | os.O_BINARY | os.O_NOINHERIT, role="adopted")
            try:
                descriptor = inherited(fd)
                published = holder(descriptor)
                from . import winproc
                winproc.install_channels()
            except BaseException:
                _close(fd)
                raise
            _adopted = (fd, (published.pid, published.started, published.nonce))
            return descriptor
        except OSError as exc:
            raise ClaimError(f"cannot adopt inherited station claim handle: {exc}") from exc
        finally:
            winclaim.close_handle(h)


@dataclass
class Launch:
    process: subprocess.Popen
    child: object = None


def spawn(descriptor, argv, *, role, handles=None, **popen):
    if os.name == "nt":
        return winclaim.spawn(descriptor, argv, role=role, handles=handles or {}, **popen)
    descriptor = descriptor.claim if isinstance(descriptor, Admission) else descriptor
    fd = inherited(descriptor).fd
    if fd != 9:
        raise ClaimError("POSIX claim spawn requires descriptor 9")
    handles = dict(handles or {})
    if 9 in handles.values():
        raise ClaimError("POSIX launch extras cannot use reserved descriptor 9")
    environment = popen.pop("env", None)
    environment = dict(os.environ if environment is None else environment)
    environment["HFMODEM_CLAIM_EXTRAS"] = json.dumps(handles)
    own_session = popen.pop("own_session", False)
    if own_session:
        popen["start_new_session"] = True
    passed = set(popen.pop("pass_fds", ())) | set(handles.values()) | {fd}
    # Popen restores SIGPIPE's disposition but not the mask, and a native library
    # can leave it blocked in this thread (PortAudio's initialisation does on
    # Linux). The child takes this thread's mask. Ignored here, as Python starts
    # it, a pending SIGPIPE is discarded when unblocked; a caller that installed
    # its own disposition keeps its mask.
    blocked = (signal.getsignal(signal.SIGPIPE) == signal.SIG_IGN
               and signal.SIGPIPE in signal.pthread_sigmask(signal.SIG_BLOCK, []))
    if blocked:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGPIPE])
    try:
        return Launch(subprocess.Popen(argv, pass_fds=tuple(sorted(passed)),
                                       env=environment, **popen))
    finally:
        if blocked:
            signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGPIPE])


def received(launch=False):
    if os.name != "nt":
        return inherited(9, launch=launch)
    descriptor = adopt()
    return winclaim.received_admission(descriptor) if launch else descriptor


def extra(name, *, optional=False):
    if os.name == "nt":
        return winclaim.extra(name, optional=optional)
    try:
        handles = json.loads(os.environ.get("HFMODEM_CLAIM_EXTRAS", "{}"))
        if not isinstance(handles, dict):
            raise ValueError('launch extras must be a mapping')
        if optional and name not in handles:
            return None
        return _fd(handles[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ClaimError(f"missing launch extra {name}") from exc


@dataclass(frozen=True)
class Devices:
    cat_port: str | None = None
    ptt_port: str | None = None
    capture: str | int | None = None
    playback: str | int | None = None
    cat: str = "serial"

    def __post_init__(self):
        object.__setattr__(self, "cat_port", serial_port(self.cat_port))
        object.__setattr__(self, "ptt_port", serial_port(self.ptt_port))


@dataclass(frozen=True)
class DeviceVerdict:
    endpoint: str
    verdict: str
    nodes: tuple[str, ...] = ()
    pids: tuple[int, ...] = ()


def serial_port(value):
    """The port `value` names, or None: nothing, or a keying device that is no port."""
    return value if value is not None and str(value).strip() not in ("", "cat", "vox") else None


def serial_nodes(path, *, platform=None):
    if serial_port(path) is None or hamlib.networked(path):
        return ()
    if os.name == "nt":
        from .serialline import device_name
        return (device_name(path),)
    path = os.path.realpath(path)
    if (platform or sys.platform) == "darwin":
        if path.startswith("/dev/cu."):
            return (path, path.replace("/dev/cu.", "/dev/tty.", 1))
        if path.startswith("/dev/tty."):
            return (path.replace("/dev/tty.", "/dev/cu.", 1), path)
    return (path,)


def audio_nodes(endpoint, direction, *, sounddevice=None, platform=None):
    if (platform or sys.platform) != "linux":
        return ()
    if isinstance(endpoint, str) and endpoint.startswith("/dev/snd/"):
        return (os.path.realpath(endpoint),)
    name = endpoint
    if not isinstance(name, str) or not re.search(r"(?:plug)?hw:\d+(?:,\d+)?", name):
        if sounddevice is None:
            import sounddevice
        if endpoint is None or endpoint == -1 or endpoint == "default":
            endpoint = sounddevice.default.device[0 if direction == "capture" else 1]
        name = sounddevice.query_devices(endpoint, "input" if direction == "capture" else "output")["name"]
    match = re.search(r"(?:plug)?hw:(\d+)(?:,(\d+))?(?![\w,])", str(name))
    if not match:
        return ()
    card, device = match[1], match[2] or "0"
    suffix = "c" if direction == "capture" else "p"
    return (f"/dev/snd/pcmC{card}D{device}{suffix}",)


def check_devices(devices=None, *, sounddevice=None, platform=None, **discovery):
    devices = devices or Devices()
    platform = platform or sys.platform
    verdicts = []
    for label, endpoint in (("cat", devices.cat_port), ("ptt", devices.ptt_port)):
        if label == "cat" and devices.cat in ("rigctld", "none"):
            verdicts.append(DeviceVerdict(label, "delegated" if devices.cat == "rigctld" else "none"))
            continue
        if endpoint is None:
            continue
        nodes = serial_nodes(endpoint, platform=platform)
        if os.name == "nt":
            verdicts.append(DeviceVerdict(label, "exclusive" if nodes else "clear", nodes))
            continue
        rows = settled_openers(nodes, platform=platform, **discovery) if nodes else []
        if rows:
            raise ClaimBusy(f"{label} held by pid " + ", ".join(str(r.pid) for r in rows))
        verdicts.append(DeviceVerdict(label, "clear", nodes))
    for direction in ("capture", "playback"):
        endpoint = getattr(devices, direction)
        try:
            nodes = audio_nodes(endpoint, direction, sounddevice=sounddevice, platform=platform)
        except Exception:
            nodes = ()
        rows = settled_openers(nodes, platform=platform, **discovery) if nodes else []
        servers = {"pipewire", "pulseaudio", "coreaudiod", "wireplumber", "jackd"}
        direct = [r for r in rows if Path(r.command).name not in servers]
        if direct:
            raise ClaimBusy(f"{direction} held by pid " + ", ".join(str(r.pid) for r in direct))
        verdicts.append(DeviceVerdict(direction, "cooperative", nodes, tuple(r.pid for r in rows)))
    for verdict in verdicts:
        coexist.event("device_check", endpoint=verdict.endpoint, verdict=verdict.verdict,
                      nodes=verdict.nodes, pids=verdict.pids)
    return tuple(verdicts)


def line_proof(ptt_factory=None):
    if ptt_factory is None:
        print("PTT LINE none", flush=True)
        return "none"
    from .ptt import PortHeld, PttError
    ptt = None
    verdict = "unreadable"
    try:
        coexist.checkpoint("during_line_proof")
        try:
            ptt = ptt_factory()
            ptt.assert_(False)
            sensed, cause = ptt.sense(), "the driver reported no line state"
        except PortHeld as exc:
            # A holder may be keying: no CAT reading of this instant outweighs it.
            verdict = f"held: {exc}"
            raise ClaimError(f"NOT CONFIRMED: PTT LINE {verdict}") from exc
        except (PttError, OSError) as exc:
            sensed, cause = None, str(exc)
        verdict = {False: "low", True: "high"}.get(sensed, f"unreadable: {cause}")
        coexist.event("line_readback", verdict=verdict.partition(":")[0])
    finally:
        try:
            if ptt is not None:
                ptt.release()
        finally:
            print(f"PTT LINE {verdict}", flush=True)
    if sensed is None:
        raise LineUnreadable(f"NOT CONFIRMED: PTT LINE {verdict}")
    if verdict != "low" or getattr(ptt, "released_low", True) is not True:
        raise ClaimError(f"NOT CONFIRMED: PTT LINE {verdict}")
    return verdict


def line_factory(port, *, line=None):
    if serial_port(port) is None:
        return None

    from .config import ptt_line
    line = ptt_line() if line is None else line

    def open_line():
        from .ptt import RtsPtt
        ptt = RtsPtt(port, line=line)
        ptt.open()
        return ptt
    return open_line


def _retire_orphan_daemon(fd, published):
    """Only end a tuning daemon left alone on the dead publisher's claim."""
    from . import native
    rows = holders(fd, deadline=time.monotonic() + 5)
    if len(rows) != 1:
        return
    row = rows[0]
    if row.fd != 9 or row.offset != published.nonce:
        return
    try:
        words = _command(row.pid).split()
    except ClaimError:
        if _exited(row.pid):
            return
        raise
    if (any(Path(word).name == "rigctld" for word in words[:2])
            and "--set-conf=ptt_type=None" in words and holder(fd) == published):
        child = native.NativeChild(row.pid, row.started, None, None, None)
        if not native.end_bounded(child, 5):
            raise ClaimBusy(f"rig claimed: rigctld pid {row.pid} did not stop")


def _lock_claim(fd, *, recover):
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            try:
                previous = holder(fd)
            except ClaimError:
                raise ClaimBusy("rig claimed: holder unknown") from None
        if not recover or not _exited(previous.pid):
            raise ClaimBusy(f"rig claimed: {previous}")
        _retire_orphan_daemon(fd, previous)
        recover = False


def acquire(kind, operation, *, prove_line=False, cleanup=None, devices=None,
            ptt_factory=None, fd=None, pid=None, publish=True, **device_options):
    """Acquire exclusively; cleanup may retain the previous arm's publication.

    With publish=False, close preserves that publication on failure; release
    with the same cleanup mutex clears it after confirmed cleanup.
    """
    if not publish and cleanup is None:
        raise ClaimError("unpublished acquisition requires the cleanup mutex")
    if os.name == "nt" and fd is not None:
        _close(_fd(fd))
        raise ClaimError("claim requires its own share-mode open on Windows")
    admission_fd = claim_fd = None
    locked = False
    try:
        if cleanup is None:
            admission_fd = _shared()
        else:
            verify_cleanup(cleanup)
        coexist.checkpoint("after_mutex")
        if os.name == "nt":
            coexist.checkpoint("before_claim_lock")
            claim_fd = winclaim.acquire_open(claim_path())
            locked = True
            winclaim.check_access(claim_fd)
        else:
            claim_fd = _open(claim_path()) if fd is None else _fd(fd)
            flags = fcntl.fcntl(claim_fd, fcntl.F_GETFL)
            if flags & os.O_ACCMODE != os.O_RDWR or flags & os.O_APPEND:
                raise ClaimError("claim requires O_RDWR without O_APPEND")
            if ClaimDescriptor(claim_fd).offset() != 0:
                raise ClaimError("acquisition requires a fresh claim descriptor")
            coexist.checkpoint("before_claim_lock")
            with _coordinate(claim_path(), devices, cleanup=cleanup is not None):
                _lock_claim(claim_fd, recover=cleanup is None)
        locked = True
        _check_inode(claim_fd, claim_path())
        _event("claim_acquired", claim_fd)
        coexist.checkpoint("after_claim_flock")
        if publish:
            _publish(claim_fd, kind=kind, operation=operation, pid=pid)
            # After the holder line: a STOP that wrote its refusal too late for this reads that line.
            _check_refused(os.getpid() if pid is None else pid)
        check_devices(devices, **device_options)
        coexist.checkpoint("after_device_check")
        if prove_line:
            if devices is not None and devices.ptt_port and ptt_factory is None:
                raise ClaimError("configured PTT line requires a proof factory")
            line_proof(ptt_factory)
        if os.name == "nt":
            from . import winproc
            winproc.install_channels()
        if admission_fd is not None:
            completed, admission_fd = admission_fd, None
            Admission(ClaimDescriptor(claim_fd), completed).failed()
        return ClaimDescriptor(claim_fd)
    except BaseException:
        if claim_fd is not None:
            try:
                if locked and publish:
                    os.ftruncate(claim_fd, 0)
                    _event("claim_closed", claim_fd, ClaimDescriptor(claim_fd).offset(), failed=True)
            finally:
                _close(claim_fd)
        raise
    finally:
        if admission_fd is not None:
            Admission(ClaimDescriptor(-1), admission_fd).failed()


def close(descriptor):
    fd = _fd(descriptor)
    try:
        _event("claim_closed", fd, ClaimDescriptor(fd).offset())
    finally:
        _close(fd)


def release(descriptor, *, pid=None, cleanup=None):
    if cleanup is not None:
        # An unpublished cleanup claim keeps the arm's handoff recoverable
        # until proof and evidence publication both succeed.
        verify_cleanup(cleanup)
        descriptor = ClaimDescriptor(_fd(descriptor))
        _check_inode(descriptor.fd, claim_path())
        if not _owned_regular(descriptor.fd) or descriptor.offset() != 0:
            raise ClaimError("cleanup release requires an unpublished description")
        if os.name != "nt":
            fcntl.flock(descriptor.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            os.ftruncate(descriptor.fd, 0)
            _event("claim_released", descriptor.fd)
        finally:
            close(descriptor)
        return
    if os.name == 'nt':
        from . import winownership
        return winownership.release(descriptor, pid=pid)
    _release(descriptor, pid=pid)


def mutex_close(descriptor):
    if os.name == "nt":
        with winclaim.lock:
            fd = _fd(descriptor)
            verify_cleanup(fd)
            _close(fd)
        return
    os.close(_fd(descriptor))


def mutex_release(descriptor, *, pid=None):
    """End cleanup after descendant teardown; shell callers then close fd 8."""
    verify_cleanup(descriptor)
    _release(descriptor, pid=pid, cleanup=True)


def _release(descriptor, *, pid=None, cleanup=False):
    descriptor = ClaimDescriptor(_fd(descriptor))
    published = holder(descriptor, cleanup=cleanup)
    info = descriptor.fstat()
    if (not _owned_regular(descriptor.fd, info=info)
            or descriptor.offset() != published.nonce):
        raise ClaimError("release requires the acquired description")
    pid = os.getpid() if pid is None else pid
    if published.pid != pid or not process_matches(pid, published.started):
        raise ClaimError("only the acquirer may release the " + ("mutex" if cleanup else "claim"))
    coexist.checkpoint("before_release")
    os.ftruncate(descriptor.fd, 0)
    try:
        _event("cleanup_released" if cleanup else "claim_released", descriptor.fd, published.nonce)
    finally:
        _close(descriptor.fd)
    coexist.checkpoint("after_release")


def build_parser():
    parser = argparse.ArgumentParser()
    verbs = parser.add_subparsers(dest="verb", required=True)
    paths = verbs.add_parser("path")
    paths.add_argument("--mutex", action="store_true")
    paths.add_argument("--both", action="store_true")
    verbs.add_parser("bootstrap")
    spawn = verbs.add_parser("spawn", aliases=["claim_spawn"])
    spawn.add_argument("--fd", type=int, default=9)
    spawn.add_argument("--cleanup", type=int)
    spawn.add_argument("--long-lived", action="store_true")
    spawn.add_argument("--device")
    spawn.add_argument("--timeout", type=float)
    spawn.add_argument("argv", nargs=argparse.REMAINDER)
    for verb in ("mutex", "mutex_release", "acquire", "inherited", "close", "release"):
        sub = verbs.add_parser(verb)
        sub.add_argument("fd", type=int)
        if verb == "mutex":
            sub.add_argument("--timeout", type=float, default=ADMISSION_TIMEOUT)
        elif verb == "acquire":
            sub.add_argument("--kind", required=True)
            sub.add_argument("--operation", required=True)
            sub.add_argument("--cleanup", type=int)
            sub.add_argument("--prove-line", action="store_true")
            sub.add_argument("--cat", choices=("serial", "rigctld", "none"), default="serial")
            sub.add_argument("--cat-port")
            sub.add_argument("--ptt-port")
            sub.add_argument("--capture")
            sub.add_argument("--playback")
        elif verb == "inherited":
            sub.add_argument("--launch", type=int)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if os.name == "nt" and args.verb not in ("path", "bootstrap"):
            if args.verb in ("spawn", "claim_spawn"):
                from .native import WINDOWS_SHELL_UNSUPPORTED
                raise ClaimError(WINDOWS_SHELL_UNSUPPORTED)
            raise ClaimError(f"claim {args.verb} with an fd is not supported on Windows")
        if args.verb in ("spawn", "claim_spawn"):
            from .native import shell_spawn
            return shell_spawn(args)
        if args.verb in ("path", "bootstrap"):
            paths = bootstrap()
            if args.verb == "path" and args.both:
                print(*paths, sep="\n")
            else:
                print(paths[1] if args.verb == "path" and args.mutex else paths[0])
            return 0
        if args.verb == "mutex":
            mutex(args.fd, timeout=args.timeout, pid=os.getppid())
            print("CLAIM MUTEX", flush=True)
        elif args.verb == "mutex_release":
            mutex_release(args.fd, pid=os.getppid())
            print("CLAIM MUTEX RELEASED", flush=True)
        elif args.verb == "acquire":
            factory = line_factory(args.ptt_port) if args.prove_line else None
            acquire(args.kind, args.operation, fd=args.fd, pid=os.getppid(),
                    cleanup=args.cleanup, prove_line=args.prove_line, ptt_factory=factory,
                    devices=Devices(args.cat_port, args.ptt_port, args.capture, args.playback, args.cat))
            print("CLAIM ACQUIRED", flush=True)
        elif args.verb == "inherited":
            inherited(args.fd, launch=False if args.launch is None else args.launch)
            print("CLAIM INHERITED", flush=True)
        elif args.verb == "close":
            close(args.fd)
            print("CLAIM CLOSED", flush=True)
        else:
            release(args.fd, pid=os.getppid())
            print("CLAIM RELEASED", flush=True)
        return 0
    except Exception as exc:
        print(f"CLAIM REFUSED {exc}", file=sys.stderr, flush=True)
        return 2 if isinstance(exc, ClaimBusy) else 1


if __name__ == "__main__":
    raise SystemExit(main())
