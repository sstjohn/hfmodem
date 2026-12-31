# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A caller's 32-symbol NAK of an over it could not decode draws the resend."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_responder_control_stream import station, feed
from .test_idle_poll import clock, _Clock  # noqa: F401

KIND = F.SESSION_DATA_NAK_CALLER_QUERY


def pending(query=True):
    h, io = station('W9SSJ')
    h.caller, h.chat, h.turn = 'NC3Z', True, A._TURN_OURS
    h._link_high_speed, h._rec500 = True, 5
    h._lead = A.VB6Rnd(F.lead_state(h.caller, True, '500'))
    h._start_compression('OFF')
    h.send(b'x' * 200)
    if query:
        assert h._query_answerer_over()
    return h, io


def recorded():
    p = Path(__file__).parent / 'fixtures/nc3z-nak-1217'
    meta = json.loads((p / 'provenance.json').read_text())
    assert hashlib.sha256((p / 'reply.wav').read_bytes()).hexdigest() == meta['sha256']
    rate, x = wavfile.read(p / 'reply.wav')
    assert rate == M.FS
    return x.astype(float) / 32768


def generated(call='W9SSJ', kind=KIND):
    return np.r_[np.zeros(4800), M.synth_burst(call, F.for_bw(kind, '500')), np.zeros(4800)]


def test_the_form_sits_beside_its_short_partner():
    short = F.SESSION_DATA_NAK_CALLER_SHORT
    assert (KIND.seed_off, KIND.preadv, KIND.n_payload) == (60, 63, 31)
    assert (KIND.seed_off + 1, (KIND.preadv - 1) // 62) == (short.seed_off, (short.preadv - 1) // 30)


@pytest.mark.parametrize('block', [960, 4096, 24000])
def test_recorded_nak_resends_one_step_down_once(block):
    h, io = pending()
    count, old, ledger = len(io.sent), h._tx_pending, h.payload_ledger.pending
    x = recorded()
    feed(h, x, block)
    assert len(io.sent) == count + 1, io.msgs
    assert h._tx_retries == 1 and h._tx_pending[1] == old[1]
    assert h._tx_pending[2] == A._phy.level_key('500', A._phy.host_level('500', old[2]) - 1)
    assert h.payload_ledger.confirmed == 0 and h.payload_ledger.pending == ledger
    assert h._answer_query_for is None
    assert any(KIND.name in m for m in io.msgs)
    feed(h, x, block)
    assert len(io.sent) == count + 1 and h._tx_retries == 1


@pytest.mark.parametrize('case', ['no-query', 'stale', 'wrong-call', 'wrong-role', 'truncated',
                                  'answerer-stream'])
def test_no_resend_outside_a_whole_reply_to_our_query(case):
    h, io = pending(query=case != 'no-query')
    if case == 'stale': _Clock.t += 3
    if case == 'wrong-role': h.role = 'initiator'
    x = generated('N0ZZZ' if case == 'wrong-call' else 'W9SSJ',
                  F.SESSION_DATA_NAK_QUERY if case == 'answerer-stream' else KIND)
    if case == 'truncated': x = x[:4800 + 29 * M.HOP]
    old, count = h._tx_pending, len(io.sent)
    feed(h, x)
    assert h._tx_retries == 0 and h._tx_pending is old, io.msgs
    assert len(io.sent) == count


def test_a_low_speed_link_repeats_the_over_unchanged():
    h, io = pending()
    h._link_high_speed = False
    old = h._tx_pending
    feed(h, generated())
    assert h._tx_retries == 1 and h._tx_pending == old, io.msgs
