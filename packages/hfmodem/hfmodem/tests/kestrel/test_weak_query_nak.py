# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A BW500 NAK answering our query, read whole where its tones are too weak to count.

AJ6LG refused a level-4 over behind the second query on 2026-12-24, and the retry
went only behind the sixth, 13 s later."""
from pathlib import Path

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_bw500_query_recovery import _IO, _drive, clock as clock  # noqa: F401
from .test_w1hpc_query_recovery import feed, retained
from .test_weak_link_turn_request import steady_carriers

CLIPS = Path(__file__).parent / 'fixtures/weak-query-nak-1224'
BODY = bytes(range(209))


def clip(name):
    return np.asarray(wav.read(CLIPS / f'{name}.wav', M.FS), dtype=float)


def queried(clock, called='AJ6LG'):
    io = _IO()
    h = A.VaraStationHandshake(['W9SSJ'], io, bw='500')
    h.role, h.caller, h.called = 'initiator', 'W9SSJ', called
    h.state, h.turn = A.VaraState.CONNECTED, A._TURN_OURS
    h._link_high_speed, h._rec500 = True, 4
    h._lead = A.VB6Rnd(F.lead_state(h.caller, False, '500'))
    h._start_compression('OFF')
    h.send(BODY)
    clock.now += 2
    h._heard += 2 * M.FS
    assert h._probe_intermediate_answer()
    return h, io


def turnaround(h, clock, x, block=960):
    """The audio between one query and the next, and the tick the next is due on."""
    feed(h, clock, x, block)
    _drive(h, clock, clock.now + .04)


@pytest.mark.parametrize('block', [512, 960, 4096])
def test_the_nak_is_retried_where_the_next_query_was_due(clock, block):
    h, io = queried(clock)
    before = len(io.sent)
    turnaround(h, clock, clip('nak'), block)
    assert h._tx_retries == 1 and len(io.sent) == before + 1, io.msgs
    assert h._tx_pending[2] < 4 and retained(h) == BODY
    assert h.payload_ledger.confirmed == 0


@pytest.mark.parametrize('name', ['quiet', 'weak-nak'])
def test_a_turnaround_below_the_bar_is_queried_again(clock, name):
    h, io = queried(clock)
    turnaround(h, clock, clip(name))
    assert h._tx_retries == 0 and h._intermediate_query_attempts == 2, io.msgs


def test_the_nak_of_another_station_is_not_ours(clock):
    h, io = queried(clock)
    h.called = 'N0ZZZ'
    turnaround(h, clock, clip('nak'))
    assert h._tx_retries == 0 and h._intermediate_query_attempts == 2, io.msgs


@pytest.mark.parametrize('kind', [F.SESSION_OVER_NAK_RESPONDER, *A._QUERY_ANSWERS.values()])
def test_another_answer_in_noise_is_never_the_nak(clock, kind):
    rng = np.random.default_rng(5)
    x = M.synth_tones(F.handshake_tones('AJ6LG', F.for_bw(kind, '500')))
    level = np.sqrt(np.mean(x ** 2))
    for noise in (2., 4., 6.):
        h, io = queried(clock)
        y = np.r_[np.zeros(7000), x, np.zeros(9000)]
        turnaround(h, clock, y + rng.normal(0, noise * level, len(y)))
        assert not any('session-data-nak' in m for m in io.msgs), io.msgs


def test_steady_carriers_do_not_answer_a_query(clock):
    # This call's NAK uses just nine bins, so steady lines can clear the NAK score.
    h, io = queried(clock, 'K0ABB')
    x, score = steady_carriers(h, h.called, F.SESSION_DATA_NAK_QUERY)
    assert score > A._NAK_WHOLE_500
    turnaround(h, clock, np.pad(x, (7000, 15000)))
    assert h._tx_retries == 0 and h._intermediate_query_attempts == 2, io.msgs
