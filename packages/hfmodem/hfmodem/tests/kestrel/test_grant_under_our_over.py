# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The answerer's turn grant heard while an over of ours is out is not that
over's answer: frame 13 answers a turn request, a full frame draws the 8-symbol
step code and the last one control frame 0
(docs/protocols/vara/evidence/ACK-LEVEL-REQUEST.md). Both share the control
preamble, so the tail decides. The answers that do credit an over are
covered end to end in test_answerer_greets_first, whose ledgers settle."""
import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import clock as clock, _IO, _Clock
from .test_responder_control_stream import feed
from .test_wide_answer_query import timed_transmit

CALLER, CALLED = 'N0CALL', 'N1CALL-10'


def sending(bw, payload):
    io = _IO()
    hs = A.VaraStationHandshake([CALLER], io, bw=bw)
    hs.caller, hs.called, hs.role = CALLER, CALLED, 'initiator'
    hs.state, hs.step, hs.turn = A.VaraState.CONNECTED, A._I_CONNECTED, A._TURN_OURS
    timed_transmit(io)
    hs.send(payload)
    assert hs._tx_pending is not None
    return hs, io


def heard(pairs):
    return np.concatenate([np.zeros(4800), M.synth_tone_pairs(pairs), np.zeros(24000)])


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('size', [20, 400])
def test_a_grant_leaves_the_over_out_and_uncredited(bw, size):
    hs, io = sending(bw, bytes(i % 256 for i in range(size)))
    pending, sent = hs._tx_pending, len(io.sent)
    feed(hs, heard(F.turn_grant(CALLED, bw)))
    assert hs._tx_pending is pending and hs.payload_ledger.confirmed == 0, io.msgs
    assert len(io.sent) == sent
    assert any('not its answer' in m for m in io.msgs)


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
def test_a_repeat_grant_renews_liveness_without_credit_or_retry_budget(bw):
    hs, io = sending(bw, b'last')
    pending, sent, progress = hs._tx_pending, len(io.sent), hs.progress
    hs._tx_retries = A._OVER_RETRY_MAX
    hs._final_query_attempts = A._FINAL_QUERY_MAX
    hs._intermediate_query_attempts = hs._query_budget()
    began = hs._pending_answer_at
    _Clock.t = began + 30
    feed(hs, heard(F.turn_grant(CALLED, bw)))
    assert any('not its answer' in m for m in io.msgs)
    decoded_at = hs._peer_heard_at
    assert began + 30 <= decoded_at <= _Clock.t
    assert hs._tx_pending is pending and hs.payload_ledger.confirmed == 0
    assert hs.progress == progress and len(io.sent) == sent
    assert hs._tx_retries == A._OVER_RETRY_MAX
    assert hs._final_query_attempts == A._FINAL_QUERY_MAX
    assert hs._intermediate_query_attempts == hs._query_budget()
    for elapsed in (61, 89.9):
        _Clock.t = began + elapsed
        hs.idle_keepalive()
        assert hs.state == A.VaraState.CONNECTED
        assert hs._tx_pending is pending and hs.payload_ledger.confirmed == 0
        assert len(io.sent) == sent
    _Clock.t = decoded_at + 60.1
    hs.idle_keepalive()
    assert hs.state != A.VaraState.CONNECTED
    assert hs.payload_ledger.confirmed == 0

