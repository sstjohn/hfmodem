# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The sole process-lifecycle executor.

CPython dispatches Python signals on the main thread. No lifecycle mutation,
including Popen's initializer, runs there. SimpleQueue.put publishes a complete
request in one reentrant C operation; abandoning a result wait never cancels it.
"""
from functools import wraps
from collections import deque
import logging
import os
import queue
import threading
from time import sleep as _posix_sleep

WAIT_S = 30.0
_LOG = logging.getLogger(__name__)

if os.name == 'nt':
    import ctypes
    _sleep = ctypes.WinDLL('kernel32', use_last_error=True).Sleep
    _sleep.argtypes, _sleep.restype = [ctypes.c_uint32], None


def _idle():
    # CPython 3.13's blocking queue creates a semaphore for each wait, and
    # time.sleep creates a timer on Windows. Native Sleep keeps idle kernel
    # identities stable; the mailbox is still an atomic SimpleQueue.
    if os.name == 'nt':
        _sleep(10)
    else:
        _posix_sleep(.01)


class Request:
    def __init__(self, function, args, kwargs):
        self.function, self.args, self.kwargs = function, args, kwargs
        self.done = threading.Event()
        self.value = self.error = None

    def is_call(self, method, receiver):
        """Inspect a published method call without invoking any queued code."""
        function = getattr(self.function, '__wrapped__', self.function)
        return function is method.__wrapped__ and self.receiver is receiver

    @property
    def receiver(self):
        target = getattr(self.function, '__self__', None)
        return target if target is not None else (self.args[0] if self.args else None)

    def argument(self, name, position):
        args = self.args if getattr(self.function, '__self__', None) is not None else self.args[1:]
        return args[position] if len(args) > position else self.kwargs.get(name)

    def result(self, timeout=WAIT_S):
        """Bound only the caller's wait; timeout/interrupt leaves ownership intact."""
        if not self.done.wait(timeout):
            raise TimeoutError('lifecycle request still pending; ownership retained by worker')
        if self.error is not None:
            raise self.error
        return self.value

    def execute(self):
        try:
            self.value = self.function(*self.args, **self.kwargs)
        except BaseException as exc:
            self.error = exc


class LifecycleWorker:
    def __init__(self):
        self.requests = queue.SimpleQueue()
        self.children = set()
        self.pending = deque()
        self.thread = threading.Thread(target=self._run, name='hfhost-lifecycle', daemon=False)
        # Runs before Python joins non-daemon threads, including on main-thread
        # KeyboardInterrupt. Pending work and owned children finish on the worker.
        threading._register_atexit(self.requests.put, None)
        self.thread.start()

    def submit(self, function, *args, **kwargs):
        request = Request(function, args, kwargs)
        self.requests.put(request)
        return request

    def call(self, function, *args, **kwargs):
        if threading.current_thread() is self.thread:
            return function(*args, **kwargs)
        return self.submit(function, *args, **kwargs).result()

    def checkpoint(self):
        """Stage a bounded mailbox snapshot; never execute another request.

        The current lifecycle operation may inspect cancellation intent in this
        FIFO before launch/completion. Only the outer loop executes requests.
        Producers still publish without acquiring any lifecycle ownership lock.
        """
        assert threading.current_thread() is self.thread
        for _ in range(self.requests.qsize()):
            self.pending.append(self.requests.get_nowait())

    def _run(self):
        while True:
            self.checkpoint()
            if not self.pending:
                _idle()
                continue
            request = self.pending.popleft()
            if request is None:
                break
            request.execute()
            request.done.set()
            request = None
        # Includes launches whose callers were interrupted before receiving the
        # result. Keep failed retirement owners until process shutdown as well.
        for child in list(self.children):
            try:
                child.stop(7.0, 5.0)
            except BaseException:
                _LOG.exception('lifecycle shutdown could not prove retirement')


worker = LifecycleWorker()


def on_worker(function):
    @wraps(function)
    def invoke(*args, **kwargs):
        return worker.call(function, *args, **kwargs)
    return invoke
