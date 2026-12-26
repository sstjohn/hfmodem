# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""BW500 DATA while the host waits to close."""
import pytest

from hfmodem.kestrel.vara import vara_arq as A
from .receive_window_helpers import burst, feed, station
from .test_idle_poll import clock as clock


@pytest.mark.parametrize('role', ['initiator', 'responder'])
def test_asked_turn_reads_through_the_final_over(role):
    h, io = station('500', role)
    h._next_500 = h._expect_level = 1
    h.turn = A._TURN_ASKED
    h._close_asked_at = h._clock()
    h._owed_block = True
    first = b'001 002 0'
    feed(h, burst(1, first))
    assert h.turn == A._TURN_ASKED and h._rx_window.A.kind == 'continue'
    assert h._peer_delivery_open and h._rx_resend is None
    assert not h._owed_block and not h._nak_data_due
    assert h._base_window_owned()
    feed(h, burst(1, b'0'))
    assert io.host == [first, b'0'], io.msgs
    assert h._rx_window.A.kind == 'final' and not h._peer_delivery_open
    assert not h._base_window_owned()
