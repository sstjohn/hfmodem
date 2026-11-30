# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Timer ticks coalesce: a busy worker finds at most one tick waiting."""
from __future__ import annotations

import queue
import types

from hfmodem.kestrel.arq import modem as modem_mod
from hfmodem.kestrel.arq.modem import AudioChannel, KestrelModem


def _run_timer(m: KestrelModem, monkeypatch, periods: int) -> None:
    left = [periods]

    def sleep(_s):
        left[0] -= 1
        if left[0] == 0:
            m._running = False

    monkeypatch.setattr(modem_mod, "time", types.SimpleNamespace(sleep=sleep))
    m._running = True
    m._timer_loop()


def _drain(q: queue.Queue) -> list:
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


def test_ticks_do_not_pile_up_while_the_worker_is_busy(monkeypatch):
    m = KestrelModem(AudioChannel().a)
    fired = []
    m._fsm.on_timer = lambda: fired.append(m._tick_pending.is_set())

    _run_timer(m, monkeypatch, 40)
    pending = _drain(m._events)
    assert pending == [("timer",)]

    for ev in pending:
        m._dispatch(ev)
    assert fired == [False]

    _run_timer(m, monkeypatch, 40)
    assert _drain(m._events) == [("timer",)]
