# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One program's exclusive hold on a PTC's serial name."""
import os
import select
import time

from hfhost.ptc import PtcError

from . import posix

fcntl = posix.module('fcntl')
termios = posix.module('termios')
tty = posix.module('tty')


class PtyStream:
    """Complete bounded writes for PtcClient, which expects a write-all stream."""
    def __init__(self, path, *, trace=None):
        self.trace = trace or (lambda direction, data: None)
        self.deadline = float('inf')
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.original = termios.tcgetattr(self.fd)
            tty.setraw(self.fd)
        except BaseException:
            os.close(self.fd)
            raise

    def _check(self):
        if time.monotonic() >= self.deadline:
            raise PtcError('PTC I/O deadline expired')

    def read(self, size):
        self._check()
        try:
            data = os.read(self.fd, min(size, 4096))
        except (BlockingIOError, InterruptedError):
            return b''
        except OSError as error:
            raise PtcError('PTC detached') from error
        if not data:
            raise PtcError('PTC EOF')
        self.trace('read', data)
        return data

    def write(self, data):
        offset = 0
        while offset < len(data):
            self._check()
            try:
                n = os.write(self.fd, data[offset:])
            except (BlockingIOError, InterruptedError):
                select.select([], [self.fd], [], .01)
                continue
            except OSError as error:
                raise PtcError('PTC write failed') from error
            if n <= 0:
                raise PtcError('PTC writer made no progress')
            self.trace('write', data[offset:offset + n])
            offset += n
        return offset

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            try:
                termios.tcsetattr(fd, termios.TCSANOW, self.original)
            except OSError:
                pass
            finally:
                os.close(fd)
