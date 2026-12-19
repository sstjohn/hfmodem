# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.kestrel.vara import vara_arq as A
from .test_idle_poll import _station, _Clock, clock  # noqa: F401


@pytest.mark.parametrize('kind', ['final', 'intermediate', 'answerer', 'nak'])
def test_a_recovery_budget_keeps_pending_data_until_no_decode_loss(kind):
    h, io = _station('2300')
    h.turn = A._TURN_OURS
    h.send(b'last' if kind == 'final' else bytes(range(200)))
    pending = h._tx_pending
    h._final_query_attempts = A._FINAL_QUERY_MAX
    h._intermediate_query_attempts = h._query_budget()
    h._answer_queries = h._answer_query_budget()
    h._answer_query_at = _Clock.t + 1
    h._tx_retries = A._OVER_RETRY_MAX
    if kind == 'answerer':
        h.role = 'responder'
    _Clock.t += 20
    count = len(io.sent)
    if kind == 'final':
        h._query_final_answer()
    elif kind == 'answerer':
        h._query_answerer_over()
    else:
        h._retry_data_over(peer_asked=kind == 'nak')
    assert h.state == A.VaraState.CONNECTED
    assert h._tx_pending is pending and h.payload_ledger.confirmed == 0
    assert len(io.sent) == count
    # An exhausted local wait cannot shorten the measured 60 s no-decode loss.
    began = _Clock.t if kind == 'nak' else h._pending_answer_at
    _Clock.t = began + 59.9
    h.idle_keepalive()
    assert h.state == A.VaraState.CONNECTED
    _Clock.t = began + 60.1
    h.idle_keepalive()
    assert h.state != A.VaraState.CONNECTED
    assert h.payload_ledger.confirmed == 0


def test_idle_answers_keep_a_spent_data_wait_link_alive_without_delivery_progress():
    h, io = _station('2300')
    h.turn = A._TURN_OURS
    h.send(b'last')
    h._final_query_attempts = A._FINAL_QUERY_MAX
    pending, progress = h._tx_pending, h.progress
    for _ in range(6):
        _Clock.t += 30
        h._took_idle_response()
        h.idle_keepalive()
        assert h.state == A.VaraState.CONNECTED
        assert h._tx_pending is pending and h.payload_ledger.confirmed == 0
    assert h.progress == progress
