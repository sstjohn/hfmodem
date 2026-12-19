# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The audio callback has to get in, and the load it has to get in past is nasty.

`core.gil` exists because of a CPython handover rule that is easy to state and
very easy to disbelieve: a thread is forced off the GIL only once a waiter has sat
out a whole switch interval *with the GIL never changing hands*, so a thread that
drops it now and then -- which is every numpy call over a few hundred elements --
rearms nothing and keeps the waiter out indefinitely. The load below is the
smallest thing that shows it, and it is the decode's own shape: mostly bytecode,
one small numpy call per thousand instructions.

The margins here are wide on purpose, and both timing arms are `realtime`. What
is being held is the gap between a starved waiter and a fed one, which measures
two orders of magnitude on this machine; a test that pinned either arm to a tight
number would be measuring the scheduler's mood instead.
"""
from __future__ import annotations

from contextlib import nullcontext
import threading
import time

import numpy as np
import pytest

from hfmodem.core import gil
from hfmodem.tests.timing import within

BLOCK_S = 128 / 48000
BURST_S = 1.5


def _waiter(stop: threading.Event, lags: list[float]) -> None:
    """The callback, without the audio: wake on the block grid, note the wait."""
    due = time.monotonic() + BLOCK_S
    while not stop.is_set():
        rest = due - time.monotonic()
        if rest > 0:
            time.sleep(rest)
        now = time.monotonic()
        lags.append(now - due)
        due = max(now, due) + BLOCK_S


def _release(a: np.ndarray) -> np.ndarray:
    """A python frame around the numpy call, because the breather watches for
    python frames. A kernel of pure bytecode and C calls raises none and cannot
    be breathed -- see `core.gil`. A decode raises about seven hundred thousand
    a second."""
    return np.abs(a)


def _starve(seconds: float) -> None:
    """Bytecode with a GIL-releasing numpy call every thousand instructions."""
    a = np.zeros(1000, np.float32)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for _ in range(50):
            x = 0
            for _ in range(1000):
                x += 1
            _release(a)


def _worst_wait(breathing: bool) -> float:
    lags: list[float] = []
    stop = threading.Event()
    th = threading.Thread(target=_waiter, args=(stop, lags), daemon=True)
    th.start()
    time.sleep(0.2)
    lags.clear()
    if breathing:
        with gil.breathing():
            _starve(BURST_S)
    else:
        _starve(BURST_S)
    stop.set()
    th.join(timeout=20)
    assert lags, "the waiter never ran at all"
    return max(lags)


@pytest.mark.realtime
def test_a_waiting_thread_is_starved_by_a_decode_shaped_load():
    worst = _worst_wait(breathing=False)
    within(worst, "the load meant to starve a waiter let it in; either CPython's handover "
           "changed or the numpy call stopped releasing", at_least=0.025)


@pytest.mark.realtime
def test_breathing_lets_the_waiting_thread_in_on_a_clock():
    worst = _worst_wait(breathing=True)
    assert worst < 0.015, (
        f"breathing left a waiter out for {worst * 1e3:.1f} ms against a "
        f"{gil.PERIOD * 1e3:.0f} ms period")


def _builtins_only(seconds: float) -> None:
    """`rxfront._p1_runs`' shape: bytecode and builtins, no Python frame to nap in."""
    on = np.random.default_rng(0).random(20000) > 0.3
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        n = 0
        for i in range(len(on)):
            if on[i]:
                n += 1


@pytest.mark.realtime
def test_a_loop_with_no_python_frame_lets_the_waiter_in_within_the_short_interval():
    lags: list[float] = []
    stop = threading.Event()
    th = threading.Thread(target=_waiter, args=(stop, lags), daemon=True)
    th.start()
    time.sleep(0.2)
    try:
        with gil.breathing():
            lags.clear()
            _builtins_only(BURST_S)
    finally:
        stop.set()
        th.join(timeout=20)
    # 6.9 ms here against the default 5 ms interval, 1.9 ms against 1 ms.
    assert lags, "the waiter never ran at all"
    within(max(lags), "the longest the waiter was kept out", at_most=0.005)


def test_the_window_holds_the_short_switch_interval_and_gives_it_back():
    import sys

    before = sys.getswitchinterval()
    with gil.breathing():
        assert sys.getswitchinterval() == gil.SWITCH
        with gil.breathing():
            pass
        assert sys.getswitchinterval() == gil.SWITCH
    assert sys.getswitchinterval() == before


def test_breathing_gives_its_monitoring_slot_back():
    import sys

    with gil.breathing():
        assert gil._tool in gil._TOOL_IDS
        taken = gil._tool
    assert gil._tool is None
    sys.monitoring.use_tool_id(taken, "check")       # free, or this raises
    sys.monitoring.free_tool_id(taken)


def test_atexit_releases_a_never_closed_window(monkeypatch):
    import sys

    callbacks = []
    monkeypatch.setattr(gil.atexit, 'register', callbacks.append)
    before = sys.getswitchinterval()
    window = gil.breathing()
    window.__enter__()
    try:
        tool = gil._tool
        assert sys.monitoring.get_tool(tool) == 'hfmodem.breathing'
        assert sys.getswitchinterval() == gil.SWITCH
        release, = callbacks
        release()
        assert sys.monitoring.get_tool(tool) is None
        assert gil._tool is None
        assert sys.getswitchinterval() == before
        release()
    finally:
        window.__exit__(None, None, None)
    assert sys.getswitchinterval() == before


def test_breathing_nests_without_claiming_two_slots():
    with gil.breathing():
        outer = gil._tool
        with gil.breathing():
            assert gil._tool == outer
        assert gil._tool == outer            # the inner exit takes nothing down
    assert gil._tool is None


@pytest.mark.realtime
def test_a_joined_worker_breathes_while_another_thread_holds_the_window():
    """A recording worker's load lets the callback in like the decoder's does."""
    lags: list[float] = []
    stop, opened = threading.Event(), threading.Event()

    def worker():
        with gil.joined():
            opened.wait(20)
            _starve(BURST_S)

    waiter = threading.Thread(target=_waiter, args=(stop, lags), daemon=True)
    busy = threading.Thread(target=worker, daemon=True)
    waiter.start()
    busy.start()
    time.sleep(0.2)
    with gil.breathing():
        lags.clear()
        opened.set()
        busy.join(timeout=10 * (BURST_S + 2.0))
        assert not busy.is_alive()
    stop.set()
    waiter.join(timeout=20)
    assert lags and max(lags) < 0.015, f"a joined worker kept the waiter out {max(lags) * 1e3:.1f} ms"
    assert busy.ident not in gil._due


def test_no_nap_inside_the_locks_own_python(monkeypatch):
    """A signal answered in that nap left Condition.wait's lock released under its `with`."""
    me = threading.get_ident()
    monkeypatch.setitem(gil._due, me, (threading.current_thread(), 0.0))
    monkeypatch.setattr(gil.time, 'sleep', lambda s: pytest.fail('napped inside threading'))
    gil._on_call(threading.Condition._acquire_restore.__code__, 0)
    naps = []
    monkeypatch.setattr(gil.time, 'sleep', naps.append)
    gil._on_call(_release.__code__, 0)
    assert naps == [gil.NAP]


def test_a_window_closed_on_another_thread_releases_its_claimer():
    from contextlib import ExitStack
    held = ExitStack()
    held.enter_context(gil.breathing())
    me = threading.get_ident()
    assert me in gil._due
    closer = threading.Thread(target=held.close)
    closer.start()
    closer.join(20)
    assert gil._tool is None and me not in gil._due


def test_a_reused_ident_inherits_no_naps(monkeypatch):
    """The station's opener exits after `own`; the OS hands its ident on."""
    me = threading.get_ident()
    dead = threading.Thread(target=lambda: None)
    monkeypatch.setitem(gil._due, me, (dead, 0.0))
    monkeypatch.setattr(gil.time, 'sleep', lambda s: pytest.fail('napped on a dead thread\'s entry'))
    gil._on_call(_release.__code__, 0)
    assert me not in gil._due


@pytest.mark.parametrize('closer', ['window', 'joiner'])
def test_an_entry_released_during_its_nap_stays_released(monkeypatch, closer):
    """Another thread closes the window, or the ExitStack holding a join, while
    this thread sleeps its nap: the nap must not write the entry back."""
    me = threading.get_ident()
    monkeypatch.setitem(gil._due, me, (threading.current_thread(), 0.0))
    entry = gil._due[me]

    def released_meanwhile(seconds):
        gil._release(me, entry[0])
    monkeypatch.setattr(gil.time, 'sleep', released_meanwhile)
    gil._on_call(_release.__code__, 0)
    assert me not in gil._due


def _decision() -> int:
    """A control decision's size: a few hundred Python calls."""
    return sum(_one(i) for i in range(300))


def _one(i: int) -> int:
    return i & 7


def _decision_delays(window: bool, seconds: float = 3.0):
    """(wake lateness, decision time) per 10 ms cycle of a joined decision thread,
    with a joined decode-shaped load beside it when the window is open."""
    stop = threading.Event()
    late, spent = [], []

    def decider():
        with gil.joined():
            due = time.monotonic() + 0.01
            while not stop.is_set():
                rest = due - time.monotonic()
                if rest > 0:
                    time.sleep(rest)
                woke = time.monotonic()
                _decision()
                late.append(woke - due)
                spent.append(time.monotonic() - woke)
                due = max(woke, due) + 0.01

    def decode():
        with gil.joined():
            _starve(seconds)

    threads = [threading.Thread(target=decider)]
    if window:
        threads.append(threading.Thread(target=decode))
    with gil.breathing() if window else nullcontext():
        for th in threads:
            th.start()
        time.sleep(seconds)
        stop.set()
        for th in threads:
            th.join(10 * seconds)
    return np.array(late), np.array(spent)


@pytest.mark.realtime
def test_a_joined_decision_thread_is_delayed_little_under_the_window(capsys):
    quiet = _decision_delays(window=False)
    loaded = _decision_delays(window=True)
    with capsys.disabled():
        for name, (late, spent) in (('alone, no window', quiet), ('window + joined decode', loaded)):
            print(f"\n  decision thread, {name}: wake late ms p50 {np.median(late) * 1e3:.2f} "
                  f"p99 {np.percentile(late, 99) * 1e3:.2f} max {late.max() * 1e3:.2f}; "
                  f"decision ms p50 {np.median(spent) * 1e3:.2f} p99 {np.percentile(spent, 99) * 1e3:.2f} "
                  f"max {spent.max() * 1e3:.2f}")
    late, spent = loaded
    assert np.percentile(late + spent, 99) < 0.010, 'a joined decision waited past a 10 ms cycle'
