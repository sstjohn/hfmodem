# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A peer that read the entry is already listening in PACTOR-3."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import threading
from types import SimpleNamespace

import pytest

from hfmodem.shrike import arq, onair, p1rx, pactor1, spec, station_runtime
from hfmodem.tests.shrike.test_no_p3_fallback import acknowledge, entered, grant
from hfmodem.tests.shrike.test_p2_peer_opened_1223 import attended, drive
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, station


@pytest.mark.parametrize('text, reply, losses', [(b'', b'Hi', 0), (b'73', b'Hi', 2),
                                                 (b'73', b'', 2)])
def test_close_before_the_first_answer(tmp_path, monkeypatch, text, reply, losses):
    class Channel(Duplex):
        def _advance(self, to):
            assert to < 35 * onair.FS
            super()._advance(to)

    turn, owned = threading.Condition(), threading.local()
    caller, called = (Channel(turn, seconds=40) for _ in range(2))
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
            heard, deliver = bytearray(), host.deliver

            def receive(data):
                heard.extend(data)
                return deliver(data)

            host.deliver = receive
            a = host.arq
            if side is caller:
                a.on_host_connect(call, 'N0CALL')

                def close():
                    assert a.entry_pending
                    if text:
                        a.on_host_data(text)
                    a.on_host_disconnect()
                    assert a.answering_grant and a.terminal_pending

                attended(side, [(lambda: any(w.startswith('SL1 ENTRY') and not refused
                                             for w, refused, _ in tx.labels), close)])
                start = dict(started=True)
            else:
                def take_turn():
                    a.on_host_data(reply)
                    a.on_host_breakin()

                if reply:
                    attended(side, [(lambda: host._grant_keyed, take_turn)])
                drops = iter(range(losses))
                side.drop = lambda: (host.protocol == spec.Protocol.PACTOR3
                                     and next(drops, None) is not None)
                at, packet = onair._await_call(side, call, 8)
                with turn:
                    side.now = side.pos = max(side.now, at + p1rx.CALL_B_N)
                    turn.notify_all()
                start = dict(called=(at, packet))
            result = drive(tmp_path, tx, host, side, **start)
            assert result == 0
            return a, heard, [at for w, refused, at in tx.labels
                              if w.startswith('SL1 ENTRY') and not refused]
        finally:
            side.finish()

    with ExitStack() as stack:
        declared(stack, SimpleNamespace(
            sample_now=lambda: owned.side.now if hasattr(owned, 'side') else 0))
        with ThreadPoolExecutor(2) as pool:
            left = pool.submit(run, caller, 'W9SSJ')
            right = pool.submit(run, called, 'N0CALL')
            (a, back, keys), (_, received, _) = left.result(), right.result()
    assert len(keys) == (2 if reply else 3) + losses
    assert all(y - x == round(spec.CYCLE_SHORT_S * onair.FS) for x, y in zip(keys, keys[1:]))
    assert back == reply and received == b'1w9ssj\r' + text
    assert a.goodbye_acked and a.transfer_unconfirmed is None


@pytest.mark.parametrize('answered', [False, True])
@pytest.mark.parametrize('ladder', [('template',), ('template', 'data')])
def test_last_entry_answer_slot_or_one_p1_goodbye(answered, ladder):
    host, tx, start = entered()
    a = host.arq
    a.cfg.entry_ladder = ladder
    a.on_host_data(b'73')
    a.on_host_disconnect()
    for _ in range(arq.UPGRADE_SILENCE_CYCLES):
        grant(host)
        a.on_host_disconnect()
        host.tick()
    assert tx.emissions[start:] == [tx.emissions[start]] * (1 + arq.UPGRADE_SILENCE_CYCLES)
    assert bytes(a._outbuf) == b'73' and a.transfer_unconfirmed is None
    if answered:
        acknowledge(host)
        assert a._inflight.payload == b'73' and not a.said_goodbye
        acknowledge(host)
        assert a.said_goodbye and host.protocol == spec.Protocol.PACTOR3
        acknowledge(host)
        assert a.goodbye_acked and a.transfer_unconfirmed is None
    else:
        host.tick()
        assert tx.emissions[-1][:3] == (spec.Protocol.PACTOR1, 'packet',
                                       pactor1.qrt_field('WS8EOC', host.p1_baud))
        host.tick()
        assert len(tx.emissions) == start + arq.UPGRADE_SILENCE_CYCLES + 2
        assert not a.goodbye_acked and a.transfer_unconfirmed['host_unconfirmed'] == b'73'
    assert a.state == arq.State.DISCONNECTED


def test_capture_gap_invalidates_the_grant():
    host, tx, _ = entered(payload=b'73')
    tx.live = SimpleNamespace(lost=480)
    host.arq.on_host_disconnect()
    host.tick()
    assert host.protocol == spec.Protocol.PACTOR1 and host.arq.said_goodbye


def test_skipped_slots_and_refusals_spend_the_same_wait():
    host, tx, mark = entered(payload=b'73')
    a = host.arq
    a.on_host_disconnect()
    tx.send_entry_packet = lambda *args, **kwargs: arq.REFUSED
    host.tick(elapsed_ticks=arq.UPGRADE_SILENCE_CYCLES)
    assert a.entry_pending and a._refused_burst
    a.on_host_disconnect()
    host.tick()
    assert a.said_goodbye and len(tx.emissions) == mark + 2
    assert tx.emissions[-1][0] == spec.Protocol.PACTOR1


def test_abort_ends_the_pending_close_immediately():
    host, tx, mark = entered(payload=b'73')
    host.arq.on_host_disconnect()
    host.arq.on_host_abort()
    host.tick()
    assert host.arq.state == arq.State.DISCONNECTED
    assert not host.arq.said_goodbye and len(tx.emissions) == mark + 1
