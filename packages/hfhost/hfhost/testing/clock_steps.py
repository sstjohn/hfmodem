# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Wall-clock steps as a CPython built without sem_clockwait sees them.

Such a build parks timed waits on the wall clock: a forward step ends one early,
as if it had timed out, and a backward step stretches it.

A test that holds the monotonic clock still is the opposite hazard: hfhost.waits
polls it, so a wait whose condition never comes true never ends either.
"""
import threading
import time
from types import SimpleNamespace

from hfhost import waits

PARK, JOIN = threading.Event.wait, threading.Thread.join
STEP_S = 0.005
MONOTONIC = time.monotonic


def _capped(wait):
    return lambda self, timeout=None: wait(self, None if timeout is None else min(timeout, STEP_S))


def step_forward(patcher, *, joins=False):
    """Every timed Event wait, and with `joins` every timed join, ends within 5 ms."""
    patcher.setattr(threading.Event, 'wait', _capped(PARK))
    if joins:
        patcher.setattr(threading.Thread, 'join', _capped(JOIN))


def step_backward(patcher, *, joins=False):
    """Every timed Event wait, and with `joins` every timed join, outlasts its
    timeout until set or ended."""
    patcher.setattr(threading.Event, 'wait', lambda self, timeout=None: PARK(self))
    if joins:
        patcher.setattr(threading.Thread, 'join', lambda self, timeout=None: JOIN(self))


class SteppedLock:
    """A lock whose timed acquire gives up within 5 ms, as one parked on a
    wall clock that steps forward does."""

    def __init__(self, lock):
        self._lock = lock

    def acquire(self, blocking=True, timeout=-1):
        return self._lock.acquire(blocking, timeout if timeout < 0 else min(timeout, STEP_S))

    def release(self):
        self._lock.release()

    __enter__ = acquire

    def __exit__(self, *exc):
        self.release()


def waits_keep_time(patcher, *consumers):
    """hfhost.waits reads the monotonic clock a test has patched in, plus the real
    time since this call, so a wait under a clock the test holds still ends on its
    budget instead of polling for a deadline the held clock never reaches.

    Named consumer modules have their imported deadline helpers rebased too:
    their deadlines are made on the held clock, without the elapsed real time
    the wait clock includes. Rebase at entry, so fixture setup never spends a
    later wait's budget.
    """
    start = MONOTONIC()
    patcher.setattr(waits, 'time', SimpleNamespace(
        monotonic=lambda: time.monotonic() + MONOTONIC() - start,
        sleep=lambda seconds: time.sleep(seconds)))

    for consumer in consumers:
        for name in ('wait_until', 'join', 'result', 'sleep_until'):
            helper = getattr(consumer, name, None)
            if helper is None:
                continue
            helper = getattr(helper, '_held_clock_helper', helper)
            def rebased(operation, deadline, _helper=helper):
                return _helper(operation, deadline + MONOTONIC() - start)
            rebased._held_clock_helper = helper
            patcher.setattr(consumer, name, rebased)
