# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Where a CHAT OFF caller keys its close, at every bandwidth.

Two-station recordings, 2026-07-15 to 2026-10-20: behind the answer to its last
over when the host has hung up by then; behind the callee's 11-symbol answer when
the turn is already handed over; and in the turn it asks for with the 32-symbol
request when the callee holds it idle. Never across the callee's answer: the
callee misses that close and gives the link up a minute later.

The bursts are generated but for one recorded close. Nothing opens a device or
keys a radio.
"""
from pathlib import Path

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import CALLED, _Clock, _station, clock as clock
from .test_nonchat_close import holder
from .test_responder_control_stream import feed

BWS = ['500', '2300', '2750']


def tone(kind, bw, call=CALLED):
    return M.synth_burst(call, F.for_bw(kind, bw))


def keyed(io, burst):
    return len(io.sent[-1]) == len(burst) and np.allclose(io.sent[-1], burst, rtol=1e-7, atol=1e-9)


def released(bw):
    hs, io = _station(bw)
    timed(io)
    hs.turn = A._TURN_OURS
    assert hs._release_turn()
    assert keyed(io, tone(F.SESSION_TURN_RELEASE, bw))
    return hs, io


def timed(io):
    tx = io.tx
    def on_the_clock(samples):
        tx(samples)
        _Clock.t += len(samples) / M.FS
    io.tx = on_the_clock


@pytest.mark.parametrize('bw', BWS)
@pytest.mark.parametrize('block', [480, 960, 4096])
def test_a_close_behind_our_handover_waits_for_its_answer(bw, block):
    hs, io = released(bw)
    assert hs.disconnect_due_in() == 0
    hs.disconnect(acquire=True)
    assert len(io.sent) == 1 and hs.disconnect_due_in() > .9
    poll = M.synth_tone_pairs(F.control_bursts(hs.caller, bw, 1)[1])
    ends = _Clock.t + .08 + len(poll) / M.FS
    audio = np.r_[np.zeros(int(.08 * M.FS)), poll, np.zeros(M.FS // 2)]
    for at in range(0, len(audio), block):
        feed(hs, audio[at:at + block], block)
        hs.disconnect(acquire=True)
        if hs.state is A.VaraState.DISCONNECTED:
            break
    assert len(io.sent) == 2 and keyed(io, tone(F.SESSION_DISCONNECT_REQ_SHORT, bw)), io.msgs
    assert -.02 < io.at[-1] - ends < .3, io.msgs


def test_an_unanswered_handover_is_followed_by_the_ask():
    bw = '500'
    hs, io = released(bw)
    hs.disconnect(acquire=True)
    _Clock.t += A._CLOSE_ANSWER_WAIT_S - .01
    hs.disconnect(acquire=True)
    assert len(io.sent) == 1
    _Clock.t += .02
    hs.disconnect(acquire=True)
    assert len(io.sent) == 2 and keyed(io, tone(F.SESSION_TURN_REQUEST, bw, hs.caller)), io.msgs


@pytest.mark.parametrize('bw', ['2300', '2750'])
def test_a_wide_handover_nobody_answered_is_closed_without_an_ask(bw):
    """The silence can be an over of the peer's gone unread, and the peer takes an
    ask behind that for its receipt."""
    hs, io = released(bw)
    assert hs._handover_unheard
    start = _Clock.t
    hs.disconnect(acquire=True)
    while hs.state is A.VaraState.CONNECTED and _Clock.t < start + 20:
        assert len(io.sent) == 1, io.msgs
        _Clock.t += max(.05, hs.disconnect_due_in())
        hs.disconnect(acquire=True)
    assert hs.state is A.VaraState.DISCONNECTED and _Clock.t - start < A._CLOSE_WAIT_S + 2
    assert len(io.sent) == 2 and keyed(io, tone(F.SESSION_DISCONNECT_REQ, bw)), io.msgs


@pytest.mark.parametrize('bw', BWS)
@pytest.mark.parametrize('block', [960, 4096])
def test_a_close_in_the_callees_idle_turn_is_asked_for(bw, block):
    hs, io = released(bw)
    feed(hs, np.r_[np.zeros(4800), M.synth_tone_pairs(F.control_bursts(hs.caller, bw, 1)[1]), np.zeros(24000)])
    assert hs.state is A.VaraState.CONNECTED and hs._polled, io.msgs
    _Clock.t += .5
    sent = len(io.sent)
    hs.disconnect(acquire=True)
    assert len(io.sent) == sent + 1 and keyed(io, tone(F.SESSION_TURN_REQUEST, bw, hs.caller)), io.msgs
    feed(hs, np.r_[np.zeros(4800), M.synth_tone_pairs(F.turn_grant(CALLED, bw)), np.zeros(24000)], block)
    assert len(io.sent) == sent + 2 and keyed(io, tone(F.SESSION_DISCONNECT_REQ, bw)), io.msgs
    assert hs.state is A.VaraState.DISCONNECTED


@pytest.mark.parametrize('bw', BWS)
def test_a_host_that_hung_up_closes_behind_the_last_answer(bw):
    hs, io = _station(bw)
    timed(io)
    hs.turn = A._TURN_OURS
    hs._start_compression('OFF')
    hs._queue_host_payload(b'last')
    hs._tx_data_over()
    hs.close_when_drained = True
    answer = M.synth_tone_pairs(F.control_bursts(hs.caller, bw, 0)[1])
    feed(hs, np.r_[np.zeros(4800), answer, np.zeros(24000)])
    assert len(io.sent) == 2 and keyed(io, tone(F.SESSION_DISCONNECT_REQ, bw)), io.msgs
    assert hs.state is A.VaraState.DISCONNECTED and not hs.data_pending


@pytest.mark.parametrize('bw', BWS)
@pytest.mark.parametrize('block', [480, 960, 4096])
def test_the_callee_reads_the_short_close(bw, block):
    hs, io = holder(bw, False)
    feed(hs, np.r_[np.zeros(4800), tone(F.SESSION_DISCONNECT_REQ_SHORT, bw, hs.called), np.zeros(24000)], block)
    assert hs.state is A.VaraState.DISCONNECTED and not io.sent, io.msgs


@pytest.mark.parametrize('block', [480, 960, 4096])
def test_a_recorded_short_close_is_read(block):
    hs, io = holder('2750', False)
    hs.called = 'WI9YZA'
    close = wav.read(Path(__file__).with_name('fixtures') / 'caller-close-0925' / 'wi9yza-2750.flac', M.FS)
    feed(hs, np.r_[close, np.zeros(24000)], block)
    assert hs.state is A.VaraState.DISCONNECTED and not io.sent, io.msgs


@pytest.mark.parametrize('bw', BWS)
@pytest.mark.parametrize('case', ['other-call', 'one-wrong-tone'])
def test_only_a_whole_short_close_to_us_is_read(bw, case):
    hs, io = holder(bw, False)
    close = tone(F.SESSION_DISCONNECT_REQ_SHORT, bw, hs.called)
    other = tone(F.SESSION_DISCONNECT_REQ_SHORT, bw, 'W1AW')
    if case == 'other-call':
        close = other
    else:
        ours, theirs = (hs._burst_tones(call, F.for_bw(F.SESSION_DISCONNECT_REQ_SHORT, bw))
                        for call in (hs.called, 'W1AW'))
        k = next(k for k in range(8, 16) if ours[k] != theirs[k])
        close[k * M.HOP:(k + 1) * M.HOP] = other[k * M.HOP:(k + 1) * M.HOP]
    feed(hs, np.r_[np.zeros(4800), close, np.zeros(24000)])
    assert hs.state is A.VaraState.CONNECTED, io.msgs


@pytest.mark.parametrize('bw', BWS)
def test_an_idle_callee_grants_the_long_ask_and_reads_the_close(bw):
    hs, io = holder(bw, False)
    feed(hs, np.r_[np.zeros(4800), tone(F.SESSION_TURN_REQUEST, bw, hs.caller), np.zeros(24000)])
    assert len(io.sent) == 1 and hs.turn == A._TURN_PEER, io.msgs
    feed(hs, np.r_[np.zeros(4800), tone(F.SESSION_DISCONNECT_REQ, bw, hs.called), np.zeros(24000)])
    assert hs.state is A.VaraState.DISCONNECTED and len(io.sent) == 1, io.msgs
