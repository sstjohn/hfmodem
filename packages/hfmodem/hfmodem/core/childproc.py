# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Child-process setup shared by every decoder process: thread caps and low priority."""
from __future__ import annotations

import os

# A BLAS or OpenMP pool sizes itself when its library loads, which in a spawn child
# is while the target is unpickled, before it runs: the cap has to be in the
# environment the child starts with. The follower's matrices are small, so on a
# Linux OpenBLAS a pool only spins (3 workers at 50% each beside an 86% decoder).
SINGLE_THREADED = dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                                 'RAYON_NUM_THREADS'), '1')


def start_single_threaded(process):
    saved = {name: os.environ.get(name) for name in SINGLE_THREADED}
    os.environ.update(SINGLE_THREADED)
    try:
        process.start()
    finally:
        for name, value in saved.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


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
