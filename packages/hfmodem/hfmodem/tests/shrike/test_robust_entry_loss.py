# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A lost burst at the robust P2 to P3 handoff must leave the peers in touch."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import threading
from types import SimpleNamespace

import pytest

from hfmodem.core.identification import CallIdentity
from hfmodem.shrike import onair, p1rx, station_runtime
from hfmodem.tests.shrike.test_p2_peer_opened_1223 import attended
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, station


@pytest.mark.parametrize('caller_loss,called_loss', [(7, None), (None, 4), (None, 6)],
                         ids=['caller-7', 'called-4', 'called-6'])
def test_robust_entry_survives_one_lost_burst(tmp_path, caller_loss, called_loss):
    turn, owned = threading.Condition(), threading.local()
    caller, called = (Duplex(turn, loss, seconds=60) for loss in (caller_loss, called_loss))
    caller.far, called.far = called, caller
    message = b'Testing the link.\r'
    received = bytearray()

    def drive(bench, mycall, dx):
        owned.bench = bench
        out = tmp_path / mycall
        out.mkdir()
        tx, host = station(out, bench, mycall)
        host.enable_owner(defer_connect=True)
        host.settings.update(MYLEVEL='3', CWID='0')
        station_runtime._apply_level(host, tx)
        args = onair.build_parser().parse_args(['--transmit', '--mycall', mycall])
        args.p1_status_bits45 = tx.p1_status_bits45
        args.answer = int(bench is called)
        host.set_listen(bench is called)
        if bench is caller:
            args.connect, args.after_robust = 'robust', 'p2'
            host.arq.on_host_connect(mycall, '%' + dx)
            attended(bench, [(lambda: host._link_up, lambda: host.arq.on_host_data(message)),
                             (lambda: message in received, host.arq.on_host_disconnect)])
            start = dict(dx=dx, started=True)
        else:
            deliver = host.deliver

            def heard(data):
                received.extend(data)
                return deliver(data)

            host.deliver = heard
            at, call = onair._await_call(bench, mycall, 8)
            with turn:
                bench.now = bench.pos = max(bench.now, at + p1rx.CALL_B_N)
                turn.notify_all()
            start = dict(dx='', called=(at, call))
        return onair._drive_session(
            args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None, reply=None,
            outdir=out, host_controlled=True, identity=CallIdentity(mycall, dx, 'station configuration'),
            **start)

    def run(bench, mycall, dx):
        try:
            return drive(bench, mycall, dx)
        finally:
            bench.finish()

    with ExitStack() as stack:
        declared(stack, SimpleNamespace(
            sample_now=lambda: owned.bench.now if hasattr(owned, 'bench') else 0))
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(run, caller, 'W9SSJ', 'N0CALL')
            b = pool.submit(run, called, 'N0CALL', 'W9SSJ')
            ended = a.result(), b.result()
    assert received == b'w9ssj\r' + message
    assert ended == (0, 0)
