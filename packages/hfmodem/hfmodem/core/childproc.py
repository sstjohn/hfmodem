# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Child-process setup shared by every decoder process: its end with its owner, thread caps and low priority."""
from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager

# A BLAS or OpenMP pool sizes itself when its library loads, which in a spawn child
# is while the target is unpickled, before it runs: the cap has to be in the
# environment the child starts with. The follower's matrices are small, so on a
# Linux OpenBLAS a pool only spins (3 workers at 50% each beside an 86% decoder).
SINGLE_THREADED = dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                                 'RAYON_NUM_THREADS'), '1')


@contextmanager
def _single_threaded():
    saved = {name: os.environ.get(name) for name in SINGLE_THREADED}
    os.environ.update(SINGLE_THREADED)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def start_single_threaded(process):
    with _single_threaded():
        process.start()


def load_single_threaded():
    """Load this process's own BLAS so; the programs it starts choose for themselves."""
    with _single_threaded():
        import scipy.linalg  # noqa: F401 -- numpy and scipy each bring a BLAS


def end_with_owner():
    """End this process as soon as the one that started it is gone, however that ended.

    A child holds both ends of a `multiprocessing` queue, so an owner that was killed
    never reads there as end of file. The owner's sentinel does, on every system.
    """
    owner = multiprocessing.parent_process()
    if owner is not None:
        threading.Thread(target=_await_end, args=(owner,), name='owner-watch', daemon=True).start()


def _await_end(owner):
    owner.join()
    # Nothing here may be waited for: a decode or a full queue can hold the main thread.
    os._exit(0)


# Its parent is the one process that can end a program without mistaking a reused pid for it.
_KEEPER = """
import os, subprocess, sys, threading
program = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL)
def end():
    os.read(0, 1)
    program.terminate()
    try:
        program.wait(5)
    except subprocess.TimeoutExpired:
        program.kill()
threading.Thread(target=end, daemon=True).start()
sys.exit(program.wait() and 1)
"""


def start_program_with_owner(argv, **streams):
    """Start an outside program that ends when this process does, however that ends.

    The process returned keeps the program and exits when the program does.
    `end_program` ends both.
    """
    return subprocess.Popen([sys.executable, '-c', _KEEPER, *argv], stdin=subprocess.PIPE,
                            start_new_session=True,     # a Ctrl-C is the owner's to act on
                            creationflags=getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0), **streams)


def end_program(keeper):
    if keeper.stdin.closed:
        return
    keeper.stdin.close()
    try:
        keeper.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # One that exited has seen its program end. One that was killed or hangs has not, and the
    # program still in its group, or the keeper itself, keeps the group's number from reuse.
    if keeper.returncode is None or keeper.returncode < 0:
        if os.name == 'nt':
            keeper.kill()
        else:
            try:
                os.killpg(keeper.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):     # macOS: all have ended, one unreaped
                pass
        keeper.wait(timeout=5)


def lower_priority(increment):
    if os.name == 'nt':
        # The watch decodes on this thread; Windows has no os.nice.
        from . import winproc
        winproc.lower_thread_priority()
        return
    # nice() stops at 19, and macOS runs processes at 20: from there it asks for a
    # higher priority and is refused.
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        os.nice(increment)
    # Linux nice is per thread: carry it to any thread an import already started.
    if os.path.isdir('/proc/self/task'):
        nice = os.getpriority(os.PRIO_PROCESS, 0)
        for tid in os.listdir('/proc/self/task'):
            try:
                os.setpriority(os.PRIO_PROCESS, int(tid), nice)
            except ProcessLookupError:
                pass
