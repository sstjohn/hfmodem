# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F
from .test_idle_poll import _Clock, clock  # noqa: F401
from .test_query_answers_0927 import (
    air, drive, k5fit_1518, last_over_at_record_6, over_nak as reply_audio,
)
from .test_rxwindow_adapter import full, query, receive, short, station


@pytest.mark.parametrize('final', [False, True])
@pytest.mark.parametrize('attempt', [3, 8])
def test_first_short_nak_after_lost_queries(monkeypatch, final, attempt):
    h, io, now = (last_over_at_record_6 if final else k5fit_1518)(monkeypatch)
    pending = h._tx_pending
    confirmed = h.payload_ledger.confirmed
    for _ in range(attempt):
        now[0] += 4.51
        assert h.query_intermediate_answer(), io.msgs
    nak = reply_audio(h, F.SESSION_OVER_NAK_RESPONDER_SHORT)
    assert drive(h, io, now, air((.17, nak), seed=14)) == 'stream', io.msgs
    assert h._tx_retries == 1 and h._tx_pending[1] == pending[1]
    assert h._tx_pending[2] == pending[2] - 2
    assert h.payload_ledger.confirmed == confirmed
    now[0] += 4.51
    assert h.query_intermediate_answer()
    reply = air((.17, nak), seed=16)
    assert h._short_over_nak_at(reply, None) is None
    assert h._held_over_nak(reply) is None


def test_eighth_query_can_confirm_the_over(monkeypatch):
    h, io, now = k5fit_1518(monkeypatch)
    pending = h._tx_pending
    confirmed = h.payload_ledger.confirmed
    for _ in range(8):
        now[0] += 4.51
        assert h.query_intermediate_answer()
    reply = reply_audio(h, F.SESSION_INTERMEDIATE_QUERY_ANSWER)
    assert drive(h, io, now, air((.17, reply), seed=2)) == 'stream', io.msgs
    assert h._tx_pending[1] == pending[1] + 1
    assert h.payload_ledger.confirmed == confirmed + len(pending[0]) - 1
    assert h._tx_retries == 0


@pytest.mark.parametrize('chat,limit', [(True, 7), (False, 18)])
def test_final_query_allowance(monkeypatch, chat, limit):
    h, io, now = last_over_at_record_6(monkeypatch)
    h.chat = chat
    for _ in range(limit):
        now[0] += 2.01
        assert h.query_intermediate_answer()
    now[0] += 2.01
    assert not h.query_intermediate_answer()
    assert h._final_query_attempts == limit and h._tx_retries == 0
    assert h.state == A.VaraState.CONNECTED


@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('unread', [False, True])
@pytest.mark.parametrize('end', ['delivery', 'silence', 'limit'])
def test_peer_repeats_query_over_a_minute(monkeypatch, role, unread, end):
    h, io = station(role, bw='2750')
    receive(monkeypatch, h, full(b'first'))
    if unread:
        h._owe_unread_over()
    else:
        receive(monkeypatch, h, full(b'second'))
    delivered = full(b'first')[:-1] + (b'' if unread else full(b'second')[:-1])
    progress, count = h.progress, len(io.sent)
    for n in range(1, 18):
        _Clock.t += 3.6
        assert query(h, phase=1, delay=3.6), io.msgs
        assert h._rx_window.A.kind == ('nak' if unread else 'continue')
        if n % 3 == 0 or n == 17:
            h.idle_keepalive()
        assert h.state == A.VaraState.CONNECTED and h.progress == progress
        assert len(io.sent) == count + n and b''.join(io.host) == delivered
    assert h._since_progress == h._reacks == 0
    if end == 'limit':
        assert query(h, phase=1)
        assert h.state == A.VaraState.CONNECTED
        assert not query(h, phase=1)
        assert len(io.sent) == count + 18 and h.state == A.VaraState.DISCONNECTED
    elif end == 'silence':
        # Leave room for the longest pair and its receive guard between checks.
        for tick in range(1, 6):
            _Clock.t += 12
            h.idle_keepalive()
            assert (h.state == A.VaraState.CONNECTED) == (tick < 5)
        assert len(io.sent) == count + 17 + (1 if role == 'responder' else 4)
    else:
        receive(monkeypatch, h, short(h, b'last'))
        assert b''.join(io.host) == delivered + b'last'
        assert h._peer_replies == 0


def test_wide_silence_closes_before_query_allowance(monkeypatch):
    h, io, now = k5fit_1518(monkeypatch)
    pending = h._tx_pending
    now[0] += 1.81
    for _ in range(13):
        assert h.query_intermediate_answer()
        now[0] += 4.51
    assert not h.query_intermediate_answer()
    assert h.state == A.VaraState.DISCONNECTED
    assert h._tx_pending is pending and h._tx_retries == 0
    assert h._intermediate_query_attempts == 13


def test_recognized_query_covers_one_tick_even_when_reply_is_refused(monkeypatch):
    h, io = station('initiator', bw='2750')
    receive(monkeypatch, h, full())
    h._owe_unread_over()
    io.accept = False
    _Clock.t += 11
    assert not query(h, phase=1)
    io.accept = True
    before = len(io.sent)
    _Clock.t += 1
    h.idle_keepalive()
    assert len(io.sent) == before
    assert h._peer_replies == h._reacks == h._since_progress == 0
    _Clock.t += 12
    h.idle_keepalive()
    assert len(io.sent) == before + 1
    assert h._reacks == h._since_progress == 1
    assert h._peer_replies == 0
