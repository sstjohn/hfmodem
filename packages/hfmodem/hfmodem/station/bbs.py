# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station lifetime, with one entrance driving the board on its owner thread."""
from concurrent.futures import Future
from pathlib import Path
import queue
import threading
import time

from hfhost.waits import join
from hfmodem.bbs.model import BusyError


# Driver retirement and service close each take up to five seconds after the driver stops.
RETIRE_S = 10


class StationBBS:
    def __init__(self, path=None, *, station_file=None, opener=None):
        self.path = Path(path).expanduser() if path else None
        if self.path is not None and not self.path.is_absolute() and station_file:
            self.path = Path(station_file).parent / self.path
        self._opener = opener
        self.service = None
        self._queue = queue.Queue(1)
        self._lock = threading.Lock()
        self._driver = None
        self._thread = None
        self._closing = False
        self._failure = None

    def _resolved(self):
        if not self.path.is_absolute():
            raise ValueError('injected BBS configuration path must be absolute')
        return self.path

    def config(self):
        from hfmodem.bbs.config import load
        return load(self._resolved())

    def submit(self, run, stop):
        """Lease the board to one driver, idle or not; run and retirement share the owner thread.

        ``stop(deadline)`` asks the driver to return by that monotonic deadline.
        """
        with self._lock:
            if self._closing or self._driver is not None or self._failure:
                raise BusyError('BBS driver busy or retiring')
            future = Future()
            future.set_running_or_notify_cancel()
            self._driver = stop
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name='station-bbs-owner', daemon=True)
                self._thread.start()
            self._queue.put_nowait((run, future))
            return future

    def _owner(self):
        if threading.current_thread() is not self._thread:
            raise RuntimeError('BBS access outside owner loop')

    def borrow(self):
        self._owner()
        if self.service is None:
            if self._opener is not None:
                self.service = self._opener()
            elif self.path is not None:
                from hfmodem.bbs.service import open_service
                self.service = open_service(self._resolved())
        return self.service

    def release(self, *, deadline=None):
        self._owner()
        if self.service is not None:
            self.service.retire_driver(deadline=deadline)

    def _run(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                run, future = item
                error = None
                try:
                    value = run()
                except BaseException as exc:
                    error = exc
                try:
                    self.release()
                except BaseException as exc:
                    self._failure = error = exc
                with self._lock:
                    if self._failure is None:
                        self._driver = None
                if error is None:
                    future.set_result(value)
                else:
                    future.set_exception(error)
            if self.service is not None:
                self.service.close()
        except BaseException as exc:
            self._failure = exc

    def close(self, *, deadline=None):
        deadline = deadline if deadline is not None else time.monotonic() + 30
        with self._lock:
            first = not self._closing
            self._closing = True
            stop, thread = self._driver, self._thread
        if stop is not None:
            stop(deadline - RETIRE_S)
        if thread is not None:
            if first:
                self._queue.put(None, timeout=max(0, deadline - time.monotonic()))
            if not join(thread, deadline):
                raise RuntimeError('BBS owner retirement pending')
        if self._failure is not None:
            raise RuntimeError('BBS owner retirement failed') from self._failure
