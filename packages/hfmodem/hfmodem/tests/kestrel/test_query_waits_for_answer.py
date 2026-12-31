# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A query that falls due while the peer's answer is arriving waits for it."""
import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import clock, _Clock  # noqa: F401
from .test_responder_control_stream import feed
from .test_wide_answer_query import pending

BWS = ['500', '2300', '2750']


def awaiting(bw):
    h, io = pending(bw)
    h._pending_answer_at = h._unkeyed_at = _Clock.t
    return h, io


def noise(seconds, seed=3):
    return np.random.default_rng(seed).normal(0, 0.05, int(seconds * M.FS))


@pytest.mark.parametrize('bw', BWS)
def test_nothing_arriving_leaves_the_query_where_it_was(bw):
    h, io = awaiting(bw)
    first = h.intermediate_query_due_in()
    assert first == pytest.approx(A._ANSWER_QUERY_S)
    feed(h, noise(first + 0.02))
    assert h.intermediate_query_due_in() == 0
    assert h.query_intermediate_answer(), io.msgs


@pytest.mark.parametrize('bw', BWS)
def test_a_burst_still_arriving_holds_the_query_until_it_ends(bw):
    h, io = awaiting(bw)
    sent = len(io.sent)
    first = h.intermediate_query_due_in()
    burst = M.synth_burst('K1ABC', F.for_bw(F.SESSION_OVER_NAK_SHORT, bw))
    burst = burst + noise(len(burst) / M.FS)
    cut = int(0.44 * M.FS)
    feed(h, np.r_[noise(first - 0.4, seed=4), burst[:cut]])
    assert h.intermediate_query_due_in() == 0
    assert not h.query_intermediate_answer()
    assert h.intermediate_query_due_in() == A._ARRIVING_POLL_S
    assert len(io.sent) == sent
    feed(h, np.r_[burst[cut:], noise(A._ARRIVING_SPAN / M.FS, seed=5)])
    assert h.intermediate_query_due_in() == 0
    assert h.query_intermediate_answer(), io.msgs


@pytest.mark.parametrize('bw', BWS)
def test_a_standing_carrier_holds_nothing(bw):
    h, io = awaiting(bw)
    first = h.intermediate_query_due_in()
    t = np.arange(int((first + 0.04) * M.FS)) / M.FS
    lo, hi = M.band_for(bw)
    feed(h, 0.5 * np.sin(2 * np.pi * ((lo + hi) // 2) * M.FS / M.NFFT * t) + noise(first + 0.04))
    assert h.intermediate_query_due_in() == 0
    assert h.query_intermediate_answer(), io.msgs


@pytest.mark.parametrize('bw', BWS)
def test_keying_that_never_ends_delays_the_query_and_does_not_stop_it(bw):
    h, io = awaiting(bw)
    first = h.intermediate_query_due_in()
    burst = M.synth_burst('K1ABC', F.for_bw(F.SESSION_OVER_NAK_SHORT, bw))
    keying = np.tile(burst, 8)
    keying = keying + noise(len(keying) / M.FS)
    at = int((first + 0.04) * M.FS)
    held = int((A._ARRIVING_MAX_S - 0.1) * M.FS)
    feed(h, keying[:at])
    assert not h.query_intermediate_answer()
    assert h.intermediate_query_due_in() == A._ARRIVING_POLL_S
    feed(h, keying[at:at + held])
    assert h.intermediate_query_due_in() == A._ARRIVING_POLL_S
    feed(h, keying[at + held:at + held + int(0.2 * M.FS)])
    assert h.intermediate_query_due_in() == 0
    assert h.query_intermediate_answer(), io.msgs
