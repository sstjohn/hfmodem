# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.besra.arq import session as S
from .test_arq_session import Pair


def test_floor_naks_do_not_renew_the_data_timeout_or_send_extra_copies():
    pair = Pair(timeout_s=90)
    pair.connect()
    pair.caller.queue_data(b'pending data')
    pair.relay.q.clear()
    started = pair.caller._last_progress
    for now in range(10, 90, 10):
        pair.caller.tick(now)
        copies = len(pair.relay.log)
        pair.caller.on_receive(S._datanak_for(50), b'', pair.caller._session, True)
        assert pair.caller._last_progress == started
        assert len(pair.relay.log) == copies
        assert pair.caller.connected
        assert pair.caller._outbound == b'pending data'
    pair.caller.tick(90.01)
    assert not pair.caller.connected


def test_only_a_nak_that_shifts_mode_renews_the_timeout():
    pair = Pair()
    pair.connect()
    s = pair.caller
    s._rung = 1
    s._rungs_worked.add(1)
    s.queue_data(bytes(range(100)))
    pair.relay.q.clear()
    started = s._last_progress
    s._now = 10
    copies = len(pair.relay.log)
    s.on_receive(S._datanak_for(50), b'', s._session, True)
    assert s._rung == 1 and s._last_progress == started
    assert len(pair.relay.log) == copies
    s._now = 20
    s.on_receive(S._datanak_for(50), b'', s._session, True)
    assert s._rung == 0 and s._last_progress == 20
    assert len(pair.relay.log) == copies + 1
