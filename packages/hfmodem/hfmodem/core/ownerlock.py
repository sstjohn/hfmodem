# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import errno
import os
from pathlib import Path

from . import posix

fcntl = posix.module("fcntl")


class OwnershipError(RuntimeError):
    pass


class OwnerLock:
    """Exclusive non-blocking OS lock.

    On POSIX, pass ``fileno()`` in subprocess ``pass_fds`` for every writable
    backend; inherited descriptors retain ownership after the parent dies.
    Never explicitly unlock that shared description. Windows byte locks belong
    to this process and do not provide the backend inheritance contract.
    Never unlink lock files.
    """
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.name == 'nt':
                import msvcrt
                os.lseek(self._fd, 0, os.SEEK_SET)
                msvcrt.locking(self._fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException as exc:
            os.close(self._fd)
            self._fd = None
            if (isinstance(exc, BlockingIOError) or
                    (os.name == 'nt' and isinstance(exc, OSError) and
                     exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK))):
                raise OwnershipError(f"BBS/world already owned: {self.path}") from exc
            raise

    def fileno(self):
        if self._fd is None:
            raise ValueError("closed ownership lock")
        return self._fd

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
