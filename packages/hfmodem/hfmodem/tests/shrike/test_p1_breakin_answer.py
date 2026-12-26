# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The packet a PACTOR-1 break-in answers holds no answer to the break-in."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import threading
from types import SimpleNamespace

import numpy as np

from hfmodem.shrike import onair, p1rx, spec, station_runtime
from hfmodem.shrike.arq import State
from hfmodem.tests.shrike.test_p2_peer_opened_1223 import attended, drive
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, station


def test_the_peer_s_own_packet_confirms_nothing(tmp_path, monkeypatch):
    """At 23 ms each way the caller cannot read the break-in, and a stretch of
    its own packet reads as CS1 with no bit errors."""
    path = dict.fromkeys(range(1, 40), lambda burst: np.pad(burst, (round(.023 * onair.FS), 0)))
    turn, owned = threading.Condition(), threading.local()
    caller, called = (Duplex(turn, path, seconds=20) for _ in range(2))
    caller.far, called.far = called, caller
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)

    def run(side, call):
        owned.side = side
        try:
            tx, host = station(tmp_path, side, call)
            host.settings.update(MYLEVEL='3', CWID='0')
            station_runtime._apply_level(host, tx)
            host.enable_owner(defer_connect=True)
            host.set_listen(side is called)
            a = host.arq
            stop = (lambda: side.now > 11 * onair.FS, a.on_host_abort)
            if side is caller:
                a.on_host_connect(call, 'N0CALL')
                attended(side, [stop])
                start = dict(started=True)
            else:
                def take_turn():
                    a.on_host_data(b'a line the caller never reads')
                    a.on_host_breakin()

                attended(side, [(lambda: a.state == State.CONNECTED, take_turn),
                                stop])
                at, packet = onair._await_call(side, call, 8)
                with turn:
                    side.now = side.pos = max(side.now, at + p1rx.CALL_B_N)
                    turn.notify_all()
                start = dict(called=(at, packet))
            drive(tmp_path, tx, host, side, **start)
            return host, [what for what, refused, _ in tx.labels if not refused]
        finally:
            side.finish()

    with ExitStack() as stack:
        declared(stack, SimpleNamespace(
            sample_now=lambda: owned.side.now if hasattr(owned, 'side') else 0))
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(run, side, call) for side, call in ((caller, 'W9SSJ'), (called, 'N0CALL'))]
            _, (host, keyed) = (job.result() for job in jobs)
    assert sum('BREAK-IN' in what for what in keyed) >= 3
    assert host.arq.tx_acked_bytes == 0 and host.protocol == spec.Protocol.PACTOR1
