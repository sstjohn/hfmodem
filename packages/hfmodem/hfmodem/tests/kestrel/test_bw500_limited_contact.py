# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Two speed-limited BW500 stations: a delivery after a handover is answered on the
eight-symbol burst, which ends before the sender's first query is due."""
import numpy as np
import pytest

from hfmodem.kestrel.host.staged_runtime import StagedHostRuntime
from hfmodem.kestrel.vara import vara_arq as VA
from .two_stations import carry


def test_no_over_is_answered_late_or_asked_after(monkeypatch):
    late, send = [], VA.VaraStationHandshake._send_burst

    def count(station, kind, *args, **kwargs):
        if 'answer-query' in kind.name or 'over-response' in kind.name:
            late.append(kind.name)
        return send(station, kind, *args, **kwargs)

    monkeypatch.setattr(VA.VaraStationHandshake, '_send_burst', count)
    rng = np.random.default_rng(1)
    data = rng.bytes(120)
    ends = [StagedHostRuntime(mycall=call, bandwidth='500', high_speed=False)
            for call in ('W9SSJ', 'W1AW')]
    assert carry(ends, data, rng, seconds=60, step=480) == data
    assert not late


@pytest.mark.parametrize('delay_ms', [0, 30, 50])
def test_first_continue_lost_behind_the_echo_guard(monkeypatch, delay_ms):
    from . import two_stations as air

    monkeypatch.setattr(air, 'DELAY', delay_ms * air.FS // 1000)

    rng = np.random.default_rng(1)
    data = rng.integers(32, 127, 450, dtype=np.uint8).tobytes()
    ends = [StagedHostRuntime(mycall=call, bandwidth='500', high_speed=False)
            for call in ('W9SSJ', 'W1AW')]
    sent = False
    erased = []
    query_end = None
    replies = []

    def channel(i, tx, pcm):
        nonlocal query_end
        if sent and len(pcm) == VA._ANSWER_MIN:
            if i == 0 and not erased:
                erased.append(tx)
                return np.zeros_like(pcm)
            if i == 1 and erased and query_end is None:
                query_end = tx.end_sample
        if i == 0 and query_end is not None and len(pcm) == VA._SESSION_NEED:
            replies.append(tx)
            assert tx.start_sample >= query_end + air.DELAY + VA._ANSWER_HELD_S * air.FS
        return pcm

    def commands(host, at, got):
        nonlocal sent
        if not sent and all(end.modem.connected for end in ends):
            host(1, at, 'send', data)
            sent = True
        confirmed = ends[1].station.payload_ledger.confirmed
        assert confirmed <= len(got[0]) and data.startswith(got[0])
        return confirmed == len(data)

    received, _ = air.exchange(ends, rng, commands, seconds=100,
                               noise=np.sqrt(.008), channel=channel)
    assert erased and len(replies) == 1
    assert received == data and ends[1].station.payload_ledger.confirmed == len(data)


@pytest.mark.parametrize('delay_ms', [0, 50, 200])
def test_first_data_erased_before_a_full_query(monkeypatch, delay_ms):
    from hfmodem.kestrel.vara import vara_frames as F
    from . import two_stations as air

    monkeypatch.setattr(air, 'DELAY', delay_ms * air.FS // 1000)
    original = VA.VaraStationHandshake._tx_responder_reply
    queries = (F.SESSION_RESPONDER_IDLE, F.SESSION_RESPONDER_OVER_IDLE)

    def full_query(h, pairs, packet_kind):
        # Keep the sender keyed for the entire 32-symbol query.
        if packet_kind == 'answer-query':
            return h._send_burst(queries[h._data_query_phase])
        return original(h, pairs, packet_kind)

    monkeypatch.setattr(VA.VaraStationHandshake, '_tx_responder_reply', full_query)
    ends = [StagedHostRuntime(mycall=call, bandwidth='500', high_speed=False)
            for call in ('W9SSJ', 'W1AW')]
    data = b'x' * 86
    sent = erased = False
    query_end = None
    nak = None

    def channel(i, tx, pcm):
        nonlocal erased, query_end, nak
        if sent and i == 1 and not erased and len(pcm) > VA._SESSION_NEED:
            erased = True
            return np.zeros_like(pcm)
        if erased and len(pcm) == VA._SESSION_NEED:
            if i == 1 and query_end is None:
                query_end = tx.end_sample
            elif i == 0 and nak is None:
                assert tx.start_sample >= query_end + air.DELAY + VA._ANSWER_HELD_S * air.FS
                assert ends[0].station._rx_window.A.kind == 'nak'
                nak = tx
        return pcm

    def commands(host, at, got):
        nonlocal sent
        if not sent and all(e.modem.connected for e in ends):
            host(1, at, 'send', data)
            sent = True
        confirmed = ends[1].station.payload_ledger.confirmed
        assert confirmed <= len(got[0]) and data.startswith(got[0])
        return confirmed == len(data)

    received, _ = air.exchange(ends, np.random.default_rng(1), commands, seconds=120,
                               noise=np.sqrt(.008), channel=channel)
    assert erased and nak is not None
    assert received == data and ends[1].station.payload_ledger.confirmed == len(data)
