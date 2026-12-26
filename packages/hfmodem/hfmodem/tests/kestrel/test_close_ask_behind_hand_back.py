# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A caller closing behind the empty turn it just handed back, in either mode.

Kestrel answering Kestrel, OpenSlot air loop, 3 dB moderate fading, seeds
20261109 and 20261110 (2026-11-10). The caller's host wrote DISCONNECT 0.16 s
into its own f20, and its frame-0 ask followed the f20 with no gap, as a
caller's ask follows its release 0.016 s on (gate4 peer recording, 45.93 s). The
answerer named the f20 with the ask's head already in its buffer and dropped
it. The third ask was granted, but the caller had closed at once behind it and
the grant keyed across the close.

Every burst here is generated. Nothing opens a device or keys a radio.
"""
import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_answerer_traffic_handback import _answered
from .test_chat_caller_idle_close import CALLED, caller
from .test_idle_poll import clock as clock, _Clock as _Clock
from .test_responder_control_stream import feed


def _hand_back(hs, form):
    if form == 'f20':
        return M.synth_burst(hs.called, F.for_bw(F.SESSION_TURN_IDLE_SHORT, '500'))
    return M.synth_tone_pairs(A._idle_forms(hs.called, '500', 0)[0])


@pytest.mark.parametrize('form', ['f20', 'idle-pair'])
@pytest.mark.parametrize('block', [960, 4096])
@pytest.mark.parametrize('chat', [True, False])
def test_an_ask_keyed_straight_behind_the_hand_back_is_granted(form, block, chat):
    hs, io = _answered(1)
    hs._txq.clear()
    hs.chat = hs._chat_profile = chat
    ask = M.synth_tone_pairs(F.control_bursts(hs.caller, '500', 0)[0])
    sent = len(io.sent)
    feed(hs, np.r_[np.zeros(2400), _hand_back(hs, form), ask, np.zeros(9600)], block)
    assert len(io.sent) == sent + 1 and hs.turn == A._TURN_PEER, io.msgs[-4:]


def test_a_hand_back_keeps_no_audio_from_before_our_own_keying():
    hs, io = _answered(1)
    hs._txq.clear()
    feed(hs, np.r_[np.zeros(2400), _hand_back(hs, 'f20'), np.zeros(4096)], 8192)
    assert hs.turn == A._TURN_OURS, io.msgs[-4:]
    assert len(hs._ans_buf) <= hs._heard
    hs._key(True)
    hs._key(False)
    hs._keep_audio_behind_hand_back(np.zeros(8192), 0)
    assert len(hs._ans_buf) == 0


@pytest.mark.parametrize('then', ['granted', 'silent', 'refused-ask'])
def test_the_last_ask_is_answered_before_the_close_goes_unasked(then):
    hs, io = caller('500', turn=A._TURN_OURS)
    assert hs._release_turn(idle=True)
    # An over read since: none of the peer's is due.
    hs._peer_over = 1
    hs._received_data_phase()
    for ask in range(A._TURN_MAX_ASK):
        if ask:
            _Clock.t += A._CLOSE_ASK_REPEAT_S + .01
        hs.disconnect(acquire=True)
    assert hs._close_asks == A._TURN_MAX_ASK
    _Clock.t += .1
    hs.disconnect(acquire=True)
    assert hs.state is A.VaraState.CONNECTED, io.msgs[-3:]
    if then == 'granted':
        grant = M.synth_burst(CALLED, F.for_bw(F.SESSION_TURN_RELEASE_RESPONDER, '500'))
        feed(hs, np.r_[np.zeros(2400), grant, np.zeros(9600)])
    else:
        if then == 'refused-ask':
            # An ask the transport refused, off the peer's poll, is not one owed an answer.
            _Clock.t += A._CLOSE_ASK_REPEAT_S - .2
            io.tx_went_out = lambda: False
            hs._ask_to_close()
            io.tx_went_out = lambda: True
        _Clock.t += .2 if then == 'refused-ask' else A._CLOSE_ASK_REPEAT_S
        hs.disconnect(acquire=True)
    assert hs.state is A.VaraState.DISCONNECTED, io.msgs[-3:]
    assert np.array_equal(io.sent[-1], M.synth_burst(CALLED, F.for_bw(F.SESSION_DISCONNECT_REQ, '500')))


def test_an_ask_unanswered_before_the_peers_first_over_is_not_repeated():
    """The silence may be that over, unread, and a second ask would be taken as its receipt."""
    hs, io = caller('500', turn=A._TURN_OURS)
    assert hs._release_turn(idle=True)
    hs.disconnect(acquire=True)
    asked = len(io.sent)
    _Clock.t += A._CLOSE_ASK_REPEAT_S + .01
    hs.disconnect(acquire=True)
    assert len(io.sent) == asked and hs.state is A.VaraState.CONNECTED, io.msgs[-3:]
    _Clock.t += A._CLOSE_WAIT_S
    hs.disconnect(acquire=True)
    assert hs.state is A.VaraState.DISCONNECTED and len(io.sent) == asked + 1, io.msgs[-3:]
    assert np.array_equal(io.sent[-1], M.synth_burst(CALLED, F.for_bw(F.SESSION_DISCONNECT_REQ, '500')))


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('grant', ['release', 'held', 'idle'])
def test_a_grant_gives_the_peer_time_for_its_first_over(bw, grant):
    station, io = caller(bw, turn=A._TURN_OURS)
    station._close_owed_at = _Clock.t - 3
    if grant == 'release':
        assert station._release_turn(traffic=True)
    elif grant == 'held':
        assert station._grant_held_turn()
    else:
        station.role, station.turn = 'responder', A._TURN_PEER
        station._released_form = 'idle'
        station._caller_holds_control(0)
    assert station._granted_over_unread()
    assert station.disconnect_due_in() == pytest.approx(A._CLOSE_WAIT_S + A._CLOSE_PAIR_S)
    assert len(io.sent) == 1


def test_bw500_request_behind_our_final_over_opens_the_same_wait():
    station, io = caller('500', turn=A._TURN_OURS)
    station._start_compression('OFF')
    station.send(b'last')
    station._stream_owns_turn_request = True
    station._close_owed_at = _Clock.t - 3
    assert station._took_turn_request(raw=True), io.msgs
    assert station._granted_over_unread()
    assert station.disconnect_due_in() == pytest.approx(A._CLOSE_WAIT_S + A._CLOSE_PAIR_S)


@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('elapsed', [0, 2, 7])
def test_close_leaves_room_for_the_retry_and_query_after_a_nak(role, elapsed):
    hs, io = caller('500')
    hs.role = role
    hs._peer_delivery_open = True
    hs._grant_rx_window(greeting=False)
    assert hs._rx_query(phase=0)
    assert hs._rx_window.A.kind == 'nak' and hs._rx_window.A.sent
    sent = len(io.sent)
    _Clock.t += elapsed
    hs.disconnect(acquire=True)
    wait = A._CLOSE_WAIT_S + max(0, A._CLOSE_PAIR_S - elapsed)
    assert hs.disconnect_due_in() == pytest.approx(wait)
    _Clock.t += wait - .01
    hs.disconnect(acquire=True)
    assert len(io.sent) == sent and hs.state is A.VaraState.CONNECTED
    _Clock.t += .02
    hs.disconnect(acquire=True)
    assert len(io.sent) == sent + 1 and hs.state is A.VaraState.DISCONNECTED
