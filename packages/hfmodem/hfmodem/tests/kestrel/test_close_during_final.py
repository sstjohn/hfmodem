# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CHAT disconnect during the last ten bytes of a delivery."""
import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import _Clock, _IO, clock as clock
from .test_responder_control_stream import feed
from .test_wide_answer_query import on_air, timed_transmit
from .test_wide_final_turn_request import replay, sender


@pytest.mark.parametrize('bw', ['500', '2300'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
def test_close_during_missed_final(bw, role):
    prefix = bytes(range(43 if bw == '500' else 89))
    tail = b'last text\r'
    tx, ti = sender(bw, role, payload=prefix + tail, final=False)
    tx.chat = tx._chat_profile = True
    ri = _IO()
    rx = A.VaraStationHandshake([tx.called if role == 'initiator' else tx.caller], ri,
                                bw=bw, chat=True)
    rx.role = 'responder' if role == 'initiator' else 'initiator'
    rx.called, rx.caller = tx.called, tx.caller
    rx.state, rx.turn = A.VaraState.CONNECTED, A._TURN_PEER
    if rx.role == 'initiator':
        rx.step = A._I_CONNECTED
    rx._chat_profile = True
    rx.over_continue = A.OVER_CONTINUE_BURST
    rx._start_compression('OFF')
    timed_transmit(ri)
    replay(rx, ti)
    assert b''.join(ri.host) == prefix and rx._peer_delivery_open, ri.msgs
    replay(tx, ri)
    assert tx.payload_ledger.confirmed == len(prefix) and tx.payload_ledger.pending == len(tail)
    assert A._phy.over_is_last(tx._tx_pending[0], tx.caller)

    _Clock.t = ti.at[-1] + .02
    rx.disconnect(acquire=True)
    assert len(ri.sent) == 1, ri.msgs
    _Clock.t = tx._pending_answer_at
    feed(tx, np.zeros(round(tx.intermediate_query_due_in() * M.FS) + 1))
    assert tx.query_intermediate_answer(), ti.msgs
    _Clock.t = ti.at[-1]
    assert rx.disconnect_due_in() > len(ti.sent[-1]) / M.FS
    replay(rx, ti)
    assert len(ri.sent) == 2 and rx._rx_window.A.kind == 'nak', ri.msgs
    replay(tx, ri)
    assert tx._tx_retries == 1 and tx.payload_ledger.pending == len(tail), ti.msgs
    assert tx.payload_ledger.confirmed == len(prefix)
    _Clock.t = ti.at[-1]
    assert rx.disconnect_due_in() > len(ti.sent[-1]) / M.FS
    replay(rx, ti)
    assert b''.join(ri.host) == prefix + tail, ri.msgs
    # The close request can follow the ACK in the same receive callback.
    answer = F.control_bursts(tx.caller, bw, 1)[role == 'initiator']
    np.testing.assert_allclose(ri.sent[2], M.synth_tone_pairs(answer), rtol=1e-7, atol=1e-9)
    assert ri.at[2] >= tx._pending_answer_at
    _Clock.t = ri.at[2] - 4800 / M.FS
    feed(tx, np.r_[on_air(ri.sent[2]), np.zeros(M.FS // 2)])
    assert tx.payload_ledger.confirmed == len(prefix + tail), ti.msgs


@pytest.mark.parametrize('bw', ['500', '2300'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
def test_traffic_request_does_not_continue_a_full_over(bw, role):
    data = bytes(range(120))
    tx, io = sender(bw, role, payload=data, final=False)
    tx.chat = tx._chat_profile = True
    pending = tx._tx_pending
    ask = F.control_bursts(tx.caller, bw, 0)[role == 'initiator']
    feed(tx, on_air(M.synth_tone_pairs(ask)))
    assert tx._tx_pending is pending and tx.payload_ledger.confirmed == 0, io.msgs
    assert tx.retire_payload() == data


@pytest.mark.parametrize('bw', ['500', '2300'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
def test_close_with_only_the_delivery_still_open(bw, role):
    io = _IO()
    rx = A.VaraStationHandshake(['W9SSJ'], io, bw=bw, chat=True)
    rx.role, rx.called, rx.caller = role, 'W9SSJ', 'W1AW'
    rx.state, rx.turn = A.VaraState.CONNECTED, A._TURN_PEER
    rx._peer_delivery_open = True
    start = _Clock.t
    rx.disconnect(acquire=True)
    assert not io.sent
    _Clock.t += rx.disconnect_due_in()
    rx.disconnect(acquire=True)
    assert rx.state is A.VaraState.DISCONNECTED
    assert len(io.sent) == 1 and _Clock.t - start <= 12.01


@pytest.mark.parametrize('bw', ['500', '2300'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('delay', [.1, 1.86])
def test_frame_zero_must_fit_the_final_query_reply(bw, role, delay):
    tx, io = sender(bw, role, payload=b'last text\r')
    tx.chat = tx._chat_profile = True
    feed(tx, np.zeros(round(tx.intermediate_query_due_in() * M.FS) + 1))
    assert tx.query_intermediate_answer(), io.msgs
    ask = F.control_bursts(tx.caller, bw, 0)[role == 'initiator']
    feed(tx, np.r_[np.zeros(round(delay * M.FS)), M.synth_tone_pairs(ask), np.zeros(24000)])
    assert tx.payload_ledger.confirmed == (10 if delay == .1 else 0), io.msgs
    assert tx.retire_payload() == (b'' if delay == .1 else b'last text\r')
