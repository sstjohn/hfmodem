# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Replay tests as a computer several times slower than this one would run them.

    python -m hfmodem.tests.slowclock 4 <pytest arguments>

Every wall clock the receiver budgets by reads the process's own CPU time,
multiplied, so what other programs are doing cannot change the result. Zero
stops the clock.
"""
import os
import sys
import time

import pytest

ENV = 'HFMODEM_SLOW_CLOCK'
PLUGIN = 'hfmodem.tests.slowclock'      # `__name__` is `__main__` when run with -m

if ENV in os.environ:
    # Loaded by `-p` ahead of any receiver module, so names imported from `time`
    # and default arguments are the slowed clock too.
    FACTOR = float(os.environ[ENV])
    _cpu, _start = time.process_time, time.monotonic()

    def _clock():
        return _start + FACTOR * _cpu()

    _thread = time.thread_time
    time.monotonic = time.perf_counter = _clock
    time.thread_time = lambda: FACTOR * _thread()


def _native_deadline(deadline):
    """The LONG engine reads the system clock itself, so its limit is given there."""
    if deadline is None:
        return None
    left = deadline - _clock()
    if left > 0 and not FACTOR:
        return None
    clock = time.CLOCK_UPTIME_RAW if sys.platform == 'darwin' else time.CLOCK_MONOTONIC
    return time.clock_gettime(clock) + (left / FACTOR if FACTOR else left)


@pytest.fixture(autouse=ENV in os.environ)
def _slow_native_clock(monkeypatch):
    from hfmodem.shrike import p4longnative
    call = p4longnative.NativeBackend.__call__
    monkeypatch.setattr(p4longnative.NativeBackend, '__call__',
                        lambda self, job, deadline: call(self, job, _native_deadline(deadline)))


def command(factor, *args):
    """The arguments and environment that run pytest under the slowed clock."""
    return ([sys.executable, '-m', 'pytest', '-p', PLUGIN, '-p', 'no:cacheprovider', *args],
            dict(os.environ, **{ENV: str(factor)}, OMP_NUM_THREADS='1'))


if __name__ == '__main__':
    argv, env = command(float(sys.argv[1]), *sys.argv[2:])
    os.execve(argv[0], argv, env)
