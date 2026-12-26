# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as arq, vara_frames as vf, vara_mfsk as mk
from .test_data_over_gate import _connected, _on_air
from .test_idle_poll import clock, _Clock  # noqa: F401


@pytest.mark.parametrize('bw', ['2300', '2750'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('level', [1, 2, 3])
def test_two_clean_wide_reads_request_one_step(bw, role, level):
    peer = 'responder' if role == 'initiator' else 'initiator'
    tx, out = _connected(bw, role=peer)
    hs, io = _connected(bw, role=role)
    tx.turn, hs.turn = arq._TURN_OURS, arq._TURN_PEER
    tx._start_at(level)
    data = bytes(range(251)) * 2
    tx.send(data)
    for index, current in enumerate((level, level, level + 1)):
        assert phy.host_level(bw, tx._tx_pending[2]) == current
        _Clock.t += len(out.sent[-1]) / mk.FS + .2
        assert hs._answer_data_over(_on_air(out.sent[-1]))
        assert len(io.sent) == index + 1
        answer = io.sent[-1]
        _Clock.t += len(answer) / mk.FS + .1
        if index == 1:
            heard = mk.demod_tone_pairs(answer, 8, mk.band_for(bw))
            want = vf.over_continue_frames(hs.called, bw, (6,))[6][role == 'responder']
            assert tuple(tuple(sorted(pair)) for pair in heard) == want
            assert tx._peer_over_continue(np.pad(answer, mk.FS // 10))
        else:
            assert tx._peer_short_continue(np.pad(answer, mk.FS // 10))
        assert tx._continue_frame == (tx._tx_pending, 6 if index == 1 else 0)
        tx._took_over_continue()
        assert tx.payload_ledger.confirmed == len(b''.join(io.host))
    assert phy.host_level(bw, tx._tx_pending[2]) == level + 1
    assert b''.join(io.host) == data[:tx.payload_ledger.confirmed]


@pytest.mark.parametrize('interrupt', ['nak', 'turn'])
def test_wide_climb_needs_consecutive_clean_reads(interrupt):
    hs, _ = _connected('2300')
    hs._rx_read = (2, None)
    hs._tx_over_response(False)
    assert hs._read_streak == 1
    if interrupt == 'nak':
        hs._peer_answer_keyed(1)
    else:
        hs._receive_window_event('T')
    hs._expect_level = 2
    hs._tx_over_response(False)
    assert hs._continue_step == 0 and hs._read_streak == 1
