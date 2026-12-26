# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The first answer to a closing caller can be the other station's turn."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.core.identification import CallIdentity
from hfmodem.shrike import arq, onair, p1rx, pactor1, pactor2, rxfront, spec, station_runtime
from hfmodem.tests.shrike.p3_arq_support import cs_event
from hfmodem.tests.shrike.test_p2_granted_retry import granted
from hfmodem.tests.shrike.test_p2_peer_opened_1223 import attended
from hfmodem.tests.shrike.test_p2_policy import grant, linked
from hfmodem.tests.shrike.test_p2_transition import receiver
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, station

P2 = spec.Protocol.PACTOR2


@pytest.mark.parametrize('closing, word, expected', [
    (True, arq.CS_BREAKIN, arq.CS_BREAKIN),
    (False, arq.CS_BREAKIN, None),
    (True, arq.CS_ACK, None),
])
def test_only_a_closing_cs3_can_use_the_early_reference(closing, word, expected):
    host, rx, grid = receiver()
    host.peer.tr_switch_s = .070
    if closing:
        host.arq.on_host_data(b'73')
        host.arq.on_host_disconnect()
    # The shaped entry ends 829 ms past its reference. At zero path
    # delay the answer reference is only 63 ms behind the emitted tail.
    key = grid._p2_keyed_reply._replace(emitted_end=round(.829 * onair.FS))
    grid._p2_keyed_reply = key
    audio = np.zeros(key.cycle_n)
    start = key.nominal - pactor2.pulse_lead()
    burst = pactor2.control_signal(word)
    audio[start:start + len(burst)] = burst
    heard, _ = rx.control_signal_in(audio, 0, grid)
    assert heard == expected
    assert host.arq.p2_entry_pending == (expected is None)


def test_ack_the_changeover_then_take_the_turn_for_text_and_qrt():
    host, peer = granted()
    a = host.arq
    a.on_host_data(b'73')
    a.on_host_disconnect()
    host.on_rx_event(cs_event(arq.CS_BREAKIN, P2))
    host.on_rx_event(rxfront.Event(0, 'packet', '', protocol=P2,
                                  packet=(1, 0, b'RMS', True), breakin=True))
    host.tick()
    assert not a.p2_entry_pending and a.role == arq.IRS
    assert peer.cs[-1] == (P2, arq.CS_ACK)
    assert bytes(a._outbuf) == b'73' and not a.said_goodbye
    host.on_rx_event(rxfront.Event(0, 'packet', '', protocol=P2, packet=(1, 1, b'', True)))
    host.tick()
    assert a.unconfirmed_breakin and a._inflight.payload == b'73'
    assert not a._inflight.status & spec.STATUS_QRT
    host.on_rx_event(cs_event(0, P2))
    host.tick()
    assert a.said_goodbye and not a._inflight.breakin and not a._inflight.payload
    host.on_rx_event(cs_event(1, P2))
    assert a.goodbye_acked and a.state == arq.State.DISCONNECTED


def test_repeated_p2_turns_cannot_extend_close():
    host, _ = granted()
    a = host.arq
    host.on_rx_event(cs_event(a.tx_seq & 1, P2))
    a.on_host_disconnect()
    host.tick()
    assert a.said_goodbye
    for _ in range(arq.GOODBYE_CYCLES + arq.BREAKIN_GOODBYE_CYCLES + 1):
        a.on_rx_packet(1, b'', 0, True, breakin=True, protocol=P2)
        host.tick()
        if a.state == arq.State.DISCONNECTED:
            break
    assert a.state == arq.State.DISCONNECTED and not a.goodbye_acked


def test_late_grant_cannot_settle_closing_text():
    host, peer = linked()
    a = host.arq
    a.on_host_data(b'73')
    a.on_host_disconnect()
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    host.tick()
    packet = a._inflight
    assert packet.payload == b'73' and packet.p1_keyed.announcement == 0
    confirmed = a.tx_acked_bytes
    host.on_rx_event(grant(pactor1.CS_6A9))
    host.tick()
    assert a.tx_acked_bytes == confirmed and a._inflight is packet
    assert peer.packets[-1] == (spec.Protocol.PACTOR1, b'73')


@pytest.mark.parametrize('robust, delay_ms', [
    pytest.param(False, 0, id='granted-p2'),
    pytest.param(True, 0, id='robust'),
    pytest.param(False, 20, id='p1-fallback-20'),
    pytest.param(False, 21, id='p1-fallback-21'),
])
def test_close_crosses_the_first_breakin(tmp_path, robust, delay_ms):
    # Leave text in both directions after the 18-byte P1 changeover fields.
    message = b'73 from the caller.\r' if delay_ms else b'73'
    reply = b'Hello from the peer.\r' if delay_ms else b''
    delay = round(delay_ms * onair.FS / 1000)

    class Channel(Duplex):
        def _advance(self, to):
            assert to < 40 * onair.FS, 'station still active after close'
            super()._advance(to)

    turn, owned = threading.Condition(), threading.local()
    path = dict.fromkeys(range(1, 41), lambda burst: np.pad(burst, (delay, 0)))
    caller, called = (Channel(turn, path if delay else None, seconds=42) for _ in range(2))
    caller.far, called.far = called, caller
    received, returned = bytearray(), bytearray()

    def drive(bench, mycall, dx):
        owned.bench = bench
        out = tmp_path / mycall
        out.mkdir()
        tx, host = station(out, bench, mycall)
        deliver = host.deliver

        def heard(data):
            (received if bench is called else returned).extend(data)
            return deliver(data)

        host.deliver = heard
        host.enable_owner(defer_connect=True)
        host.settings.update(MYLEVEL='3' if robust else '2', CWID='0')
        station_runtime._apply_level(host, tx)
        args = onair.build_parser().parse_args(['--transmit', '--mycall', mycall])
        args.p1_status_bits45 = tx.p1_status_bits45
        args.answer = int(bench is called)
        host.set_listen(bench is called)
        a = host.arq
        if bench is caller:
            if robust:
                args.connect, args.after_robust = 'robust', 'p2'
            a.on_host_connect(mycall, ('%' if robust else '') + dx)

            def close():
                a.on_host_data(message)
                a.on_host_disconnect()

            entry = 'SL1 ENTRY' if robust else 'P2 SL1-short'
            attended(bench, [(lambda: any(w.startswith(entry) and not refused
                                          for w, refused, _ in tx.labels), close)])
            start = dict(dx=dx, started=True)
        else:
            host.grant_pactor2 = True

            def take_turn():
                if reply:
                    a.on_host_data(reply)
                a.on_host_breakin()

            attended(bench, [(lambda: host._grant_keyed, take_turn)])
            at, call = onair._await_call(bench, mycall, 8)
            with turn:
                bench.now = bench.pos = max(bench.now, at + p1rx.CALL_B_N)
                turn.notify_all()
            start = dict(dx='', called=(at, call))
        identity = CallIdentity(mycall, mycall, 'station configuration')
        result = onair._drive_session(
            args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None, reply=None,
            outdir=out, host_controlled=True, identity=identity, **start)
        return result, a, [w for w, refused, _ in tx.labels if not refused]

    def run(bench, mycall, dx):
        try:
            return drive(bench, mycall, dx)
        finally:
            bench.finish()

    with ExitStack() as stack:
        declared(stack, SimpleNamespace(
            sample_now=lambda: owned.bench.now if hasattr(owned, 'bench') else 0))
        stack.enter_context(patch.object(onair, '_save_capture_async', lambda *a, **kw: None))
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(run, caller, 'W9SSJ', 'N0CALL')
            second = pool.submit(run, called, 'N0CALL', 'W9SSJ')
            (left, a, sent), (right, _, replies) = first.result(), second.result()
    prefix = 'P3 BREAK-IN' if robust else 'P2 BREAK-IN'
    if delay:
        prefix = 'P1 BREAK-IN'
        assert any(w.startswith('P2 SL1-short') for w in sent)
    assert any(w.startswith(prefix) for w in replies)
    assert received == (b'w9ssj\r' if robust else b'1w9ssj\r') + message
    assert returned == reply
    assert any(w.startswith(prefix) for w in sent)
    assert a.said_goodbye and a.goodbye_acked
    assert (left, right) == (0, 0)
