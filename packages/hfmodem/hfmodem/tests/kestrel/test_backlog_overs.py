# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Seeded 256-byte OFF writes behind a rate-selected, announced delivery."""
import random

import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as VA
from .test_host_multiwrite import IO, VB6Rnd, VF


def backlogged(bw, record):
    hs = VA.VaraStationHandshake(['W9SSJ'], IO(), bw=bw)
    hs.role, hs.caller, hs.called = 'initiator', 'W9SSJ', 'W1AW'
    hs.state, hs.step, hs.turn = VA.VaraState.CONNECTED, VA._I_CONNECTED, VA._TURN_OURS
    hs._link_high_speed = True
    hs._lead = VB6Rnd(VF.lead_state(hs.caller, False, bw))
    rng = random.Random(20261203)
    initial = rng.randbytes(8192)
    hs.send(initial)
    # Rate changes use the same per-block level list as recovery. They must
    # protect the current delivery, without freezing unrelated host writes.
    hs._relevel(phy.level_key(bw, record), 'seeded backlog')
    pending = hs._tx_pending
    prefix, levels = list(hs._txq), list(hs._tx_recovery_levels)
    assert levels and not hs._tx_recovering
    later = b''
    for _ in range(32):
        payload = rng.randbytes(256)
        later += payload
        hs.send(payload)
    assert hs._tx_pending is pending
    assert hs.pending_bytes == hs.payload_ledger.pending == len(initial) + len(later)
    assert phy.vara_payload(pending[0], caller=hs.caller, body_len=len(pending[0])) + b''.join(hs._txq) == initial + later
    return hs, prefix, levels, later


@pytest.mark.parametrize('bw,record', [('500', 13)])
def test_backlog_after_rate_change_fills_the_next_delivery(bw, record):
    hs, prefix, levels, later = backlogged(bw, record)
    assert hs._txq[:len(prefix)] == prefix
    assert hs._tx_recovery_levels == levels
    n = hs._tx_payload_size()
    expected = [later[i:i+n] for i in range(0, len(later), n)]
    if len(later) % n == 0:
        expected.append(b'')
    assert hs._txq[len(prefix):] == expected

    # Finish only the already announced delivery. Its final still releases.
    while not phy.over_is_last(hs._tx_pending[0], hs.caller):
        hs._took_control_burst(continue_reply=True)
    hs._took_control_burst()
    assert hs.turn == VA._TURN_PEER and hs._tx_pending is None
    assert hs._txq == expected and hs.pending_bytes == len(later)
    hs._turn_granted((), said='session-drained-responder')
    body, _, level = hs._tx_pending
    capacity = phy.body_size(bw, level) - 1
    assert not phy.over_is_last(body, hs.caller)
    assert len(phy.vara_payload(body, caller=hs.caller, body_len=len(body))) == capacity
    assert phy.fit_hint(body[-1]) == 6
    assert hs.pending_bytes == len(later)


@pytest.mark.parametrize('bw,record', [('2300', 12), ('2750', 12)])
def test_wide_backlog_after_rate_change_extends_the_open_delivery(bw, record):
    hs, _, _, _ = backlogged(bw, record)
    assert phy.fit_hint(hs._tx_pending[0][-1]) == 6
    assert len({len(block) for block in hs._txq[:-1]}) == 1
    while not phy.over_is_last(hs._tx_pending[0], hs.caller):
        assert hs.turn == VA._TURN_OURS
        hs._took_control_burst(continue_reply=True)
    hs._took_control_burst()
    assert hs.turn == VA._TURN_PEER and not hs._txq and not hs.pending_bytes
