# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""U1's seeded BW500 B→A collision, reduced to its scheduling boundary.

hfinterop U1 cell 939892207b0d0c3564054d0337a727aa64299e8b53341ee2af328c40cc3e9dfe,
root seed 00000000000000000000000020261203, replicate 0, source 25afb7033:
B unkeys its grant at 3472074; A polls [3484554, 3507114); B asks at
3486474. The 2400-sample path delay puts the poll at B [3486954, 3509514).
An idle receive gate at B's ask time therefore cannot protect A's poll.
This is a state/timing reduction, not a replacement bit-exact PCM reference.
"""
import pytest
import numpy as np

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import _Clock, _IO, clock  # noqa: F401
from .test_responder_control_stream import feed


def queued_responder(bw='500'):
    io = _IO()
    h = A.VaraStationHandshake(['N1CALL'], io, bw=bw)
    h.role, h.called, h.caller = 'responder', 'N1CALL', 'N0CALL'
    h.state = A.VaraState.CONNECTED
    h._start_compression('OFF')
    # The retained cell has just delivered DATA. Do not let a synthetic
    # connected station's zero progress epoch trigger an inactivity close.
    h._progressed()
    h.turn = A._TURN_OURS
    h._last_tx_level = 11
    h._txq.extend([b'queued'] * 102)
    assert h._release_turn()
    assert h._released_form == 'grant' and h.turn == A._TURN_PEER
    return h, io


def ask(h, route):
    if route == 'stream-debt':
        h._ask_owed = True
        h._ask_answerer_turn()
    elif route == 'tick':
        h.idle_keepalive()
    else:
        h.send(b'more')


@pytest.mark.parametrize('route', ['stream-debt', 'tick', 'host-write'])
@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
def test_u1_queued_responder_does_not_ask_across_post_grant_poll(route, bw):
    h, io = queued_responder(bw)
    sent = len(io.sent)
    unkey = _Clock.t
    # First request's recorded start, 10 ms before B sees A's poll head.
    _Clock.t = unkey + (3486474 - 3472074) / 48000
    ask(h, route)
    assert len(io.sent) == sent, 'U1: responder keyed across caller post-grant poll'
    assert h.turn == A._TURN_PEER and h._txq


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
def test_post_grant_caller_poll_is_recognized_after_its_turnaround(bw):
    h, io = queued_responder(bw)
    sent = len(io.sent)
    unkey = _Clock.t
    poll = M.synth_tone_pairs(F.control_bursts(h.caller, bw, 1)[0])
    feed(h, np.zeros(3486954 - 3472074), block=480)
    h._ask_owed = True
    feed(h, .25 * poll, block=480)
    assert len(io.sent) == sent
    feed(h, np.zeros(round(.09 * M.FS)), block=480)
    assert len(io.sent) == sent
    feed(h, np.zeros(round(.3 * M.FS)), block=480)
    assert len(io.sent) == sent + 1, io.msgs
    assert h.turn == A._TURN_ASKED
    assert round((io.at[-1] - unkey) * M.FS) >= 3509514 - 3472074 + round(A._ANSWER_HELD_S * M.FS)
    assert io.at[-1] < unkey + A._POST_GRANT_POLL_WAIT_S
    expected = M.synth_burst(h.caller, F.for_bw(F.SESSION_TURN_REQUEST_RESPONDER, bw))
    np.testing.assert_allclose(io.sent[-1], expected, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize('route', ['stream-debt', 'tick', 'host-write'])
@pytest.mark.parametrize('busy', ['quiet', 'receiving', 'band'])
def test_missing_poll_waits_out_window_and_busy_peer_then_retries_identically(route, busy):
    h, io = queued_responder()
    sent = len(io.sent)
    deadline = h._ask_not_before
    _Clock.t = deadline - 1 / M.FS
    ask(h, route)
    assert len(io.sent) == sent
    _Clock.t = deadline
    io.receiving = busy == 'receiving'
    h._band_quiet_s = lambda: -.1 if busy == 'band' else None
    ask(h, route)
    if busy != 'quiet':
        assert len(io.sent) == sent
        io.receiving = False
        h._band_quiet_s = lambda: A._ANSWER_HELD_S
        ask(h, route)
    assert len(io.sent) == sent + 1 and h.turn == A._TURN_ASKED
    first = io.sent[-1]
    _Clock.t = h._ask_not_before - 1 / M.FS
    h.idle_keepalive()
    assert len(io.sent) == sent + 1
    _Clock.t = h._ask_not_before
    h.idle_keepalive()
    assert len(io.sent) == sent + 2
    np.testing.assert_allclose(io.sent[-1], first, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize('high_speed', [False, True])
@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('route', ['stream-debt', 'tick', 'host-write'])
def test_late_poll_on_real_responder_stream_blocks_ask_past_timeout(bw, high_speed, route):
    h, io = queued_responder(bw)
    h._link_high_speed = high_speed
    io.receiving = False
    sent, unkey = len(io.sent), _Clock.t
    poll = .25 * M.synth_tone_pairs(F.control_bursts(h.caller, bw, 1)[0])
    # The caller arrives at +0.80 s and remains on air through +1.27 s,
    # beyond the +1.065 s missing-poll deadline, without opening the gate.
    feed(h, np.zeros(round(.80 * M.FS)), block=480)
    if route == 'stream-debt':
        h._ask_owed = True
    head = round(.27 * M.FS)
    feed(h, poll[:head], block=480)
    ask(h, route)
    assert _Clock.t > unkey + A._POST_GRANT_POLL_WAIT_S
    assert len(io.sent) == sent, 'responder keyed inside the late caller poll'
    assert h._band_quiet_s() is not None and h._band_quiet_s() < 0
    feed(h, poll[head:], block=480)
    end = _Clock.t
    feed(h, np.zeros(round(.09 * M.FS)), block=480)
    ask(h, route)
    assert len(io.sent) == sent, 'responder skipped the poll turnaround'
    feed(h, np.zeros(round(.30 * M.FS)), block=480)
    assert len(io.sent) == sent + 1 and h.turn == A._TURN_ASKED, io.msgs
    assert io.at[-1] >= end + A._ANSWER_HELD_S - 1 / M.FS
    expected = M.synth_burst(h.caller, F.for_bw(F.SESSION_TURN_REQUEST_RESPONDER, bw))
    np.testing.assert_allclose(io.sent[-1], expected, atol=1e-12, rtol=1e-10)


def test_initial_turn_poll_reply_preserves_the_deferred_ask():
    h, io = queued_responder()
    h._initial_answer_turn = True
    # Staged TX completion advances the clock and clears generic ask debt.
    tx = io.tx

    def transmit(samples):
        tx(samples)
        _Clock.t += len(samples) / M.FS

    io.tx = transmit
    sent = len(io.sent)
    h._ask_owed = True
    poll = M.synth_tone_pairs(F.control_bursts(h.caller, h.bw, 1)[0])
    feed(h, np.r_[np.zeros(14880), .25 * poll, np.zeros(4800)], block=480)
    assert len(io.sent) == sent + 1 and h._ask_owed
    expected = M.synth_tone_pairs(F.idle_answer(h.called, h.bw)[1])
    np.testing.assert_allclose(io.sent[-1], expected, atol=1e-12, rtol=1e-10)

    deadline = h._ask_not_before
    assert deadline >= io.at[-1] + len(expected) / M.FS + A._RELEASE_ASK_GAP_S
    _Clock.t = deadline - 1 / M.FS
    h._ask_answerer_turn()
    assert len(io.sent) == sent + 1
    _Clock.t = deadline
    h._ask_answerer_turn()
    assert len(io.sent) == sent + 2 and h.turn == A._TURN_ASKED
    expected = M.synth_burst(h.caller, F.for_bw(F.SESSION_TURN_REQUEST_RESPONDER, h.bw))
    np.testing.assert_allclose(io.sent[-1], expected, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize('case', ['poll', 'wrong-call', 'frame-zero', 'partial'])
def test_initial_turn_outstanding_ask_recognizes_only_the_complete_caller_poll(case):
    h, io = queued_responder()
    h._initial_answer_turn = True
    _Clock.t = h._ask_not_before
    assert h._ask_answerer_turn()
    request = io.sent[-1]
    sent = len(io.sent)
    poll = M.synth_tone_pairs(F.control_bursts(
        'N0ZZZ' if case == 'wrong-call' else h.caller, h.bw,
        0 if case == 'frame-zero' else 1)[0])
    if case == 'partial':
        poll = poll[:-3 * M.HOP]
    feed(h, np.r_[np.zeros(4800), .25 * poll], block=480)
    end = _Clock.t
    assert len(io.sent) == sent
    feed(h, np.zeros(M.FS), block=480)
    assert len(io.sent) == sent + (case == 'poll'), io.msgs
    if case == 'poll':
        assert io.at[-1] - end >= A._ANSWER_HELD_S - 1 / M.FS
        assert len(io.sent[-1]) == len(request)
        np.testing.assert_allclose(io.sent[-1], request, atol=1e-12, rtol=1e-10)
