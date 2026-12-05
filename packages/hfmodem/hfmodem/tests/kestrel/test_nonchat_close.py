# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An empty responder grants the caller's close request in either host mode.

XaraNext and xara-streisand grant BREAK in Idle/IdleSent, as does opennms.
The CHAT rule for simultaneous BREAKs does not apply to an empty idle holder.
The staged caller-B failure on 696a52bfb exercised this same receive path.
"""
import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import clock as clock, _Clock, _IO
from .test_responder_control_stream import feed


def holder(bw, chat):
    io = _IO()
    hs = A.VaraStationHandshake(['N0CALL'], io, bw=bw, chat=chat)
    hs.role, hs.called, hs.caller = 'responder', 'N0CALL', 'N1CALL'
    hs.state, hs.turn = A.VaraState.CONNECTED, A._TURN_OURS
    hs._poll_at = _Clock.t
    return hs, io


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('chat', [False, True])
@pytest.mark.parametrize('block', [480, 960, 4096])
def test_idle_holder_grants_close_then_receives_it(bw, chat, block):
    hs, io = holder(bw, chat)
    ask = M.synth_tone_pairs(F.control_bursts(hs.caller, bw, 0)[0])
    feed(hs, np.r_[np.zeros(4800), ask, np.zeros(24000)], block)
    assert hs.turn == A._TURN_PEER, io.msgs
    assert len(io.sent) == 1, io.msgs
    expected = M.synth_burst(hs.called, F.for_bw(F.SESSION_TURN_RELEASE_RESPONDER, bw))
    assert len(io.sent[0]) == len(expected)
    np.testing.assert_allclose(io.sent[0], expected, rtol=1e-7, atol=1e-9)
    close = M.synth_burst(hs.called, F.for_bw(F.SESSION_DISCONNECT_REQ, bw))
    feed(hs, np.r_[np.zeros(4800), close, np.zeros(24000)], block)
    assert hs.state is A.VaraState.DISCONNECTED, io.msgs
    assert len(io.sent) == 1, 'a received close must not be acknowledged'
    assert not io.host


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('case', ['other-call', 'wrong-frame', 'truncated', 'queued', 'not-held'])
def test_nonchat_idle_grant_still_requires_the_complete_owed_request(bw, case):
    hs, io = holder(bw, False)
    pairs = F.control_bursts('N2CALL' if case == 'other-call' else hs.caller,
                             bw, 1 if case == 'wrong-frame' else 0)[0]
    ask = M.synth_tone_pairs(pairs)
    if case == 'truncated':
        ask = ask[:-3 * M.HOP]
    elif case == 'queued':
        hs._txq.append(b'pending traffic')
    elif case == 'not-held':
        hs._poll_at = None
    feed(hs, np.r_[np.zeros(4800), ask, np.zeros(24000)])
    assert not io.sent and hs.state is A.VaraState.CONNECTED, io.msgs


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('backlog', [0, 2 * M.FS], ids=['fresh', 'delayed-callback'])
def test_nonchat_idle_grant_requires_fresh_receive_audio(bw, backlog):
    hs, io = holder(bw, False)
    keys = []
    io.key = keys.append
    hs._since_progress = 7
    ask = M.synth_tone_pairs(F.control_bursts(hs.caller, bw, 0)[0])
    audio = np.r_[np.zeros(4800), ask, np.zeros(24000)]
    for at in range(0, len(audio), 960):
        chunk = audio[at:at + 960]
        _Clock.t += len(chunk) / M.FS
        hs.on_rx_stream(chunk, backlog=backlog)
    assert hs.state is A.VaraState.CONNECTED and not io.host, io.msgs
    if backlog:
        assert not keys and not io.sent, io.msgs
        assert hs.turn == A._TURN_OURS and hs._since_progress == 7
        # A later fresh repeat still earns the grant that the stale copy did not.
        feed(hs, audio)
    assert hs.turn == A._TURN_PEER and len(io.sent) == 1, io.msgs
    assert True in keys
    expected = M.synth_burst(hs.called, F.for_bw(F.SESSION_TURN_RELEASE_RESPONDER, bw))
    assert len(io.sent[0]) == len(expected)
    np.testing.assert_allclose(io.sent[0], expected, rtol=1e-7, atol=1e-9)


def test_nonchat_caller_and_idle_responder_complete_the_close_exchange():
    responder, answered = holder('500', False)
    sent = _IO()
    caller = A.VaraStationHandshake(['N1CALL'], sent, bw='500')
    caller.role, caller.caller, caller.called = 'initiator', 'N1CALL', 'N0CALL'
    caller.state, caller.step = A.VaraState.CONNECTED, A._I_CONNECTED
    caller.turn, caller._released = A._TURN_PEER, True
    caller.disconnect(acquire=True)
    assert len(sent.sent) == 1 and caller.state is A.VaraState.CONNECTED
    feed(responder, np.r_[np.zeros(4800), sent.sent[0], np.zeros(24000)])
    assert len(answered.sent) == 1, answered.msgs
    feed(caller, np.r_[np.zeros(4800), answered.sent[0], np.zeros(24000)])
    assert caller.state is A.VaraState.DISCONNECTED and len(sent.sent) == 2, sent.msgs
    feed(responder, np.r_[np.zeros(4800), sent.sent[1], np.zeros(24000)])
    assert responder.state is A.VaraState.DISCONNECTED
    assert len(answered.sent) == 1, 'the grant is the only responder transmission'
