# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_frames as F, vara_mfsk as M
from hfmodem.kestrel.vara.vara_arq import VaraState, VaraStationHandshake
from hfmodem.tests.kestrel.test_session_retry import runtime
from hfmodem.tests.kestrel.test_vara_connect import _IO


def final_request(mode):
    owner, modem, audio, clock = runtime(mode=mode)
    owner.step()
    deadline = owner._attempt_end
    while owner._retry_at < deadline and clock.now < deadline:
        clock.now = owner._retry_at
        owner.step()
    return owner, modem, audio, clock, deadline


def receive(hs, burst):
    samples = np.pad(burst, (24000, 12000))
    for at in range(0, len(samples), 1024):
        hs.on_rx_stream(samples[at:at + 1024])
    hs.on_rx_audio(samples)
    hs.on_rx_stream(np.empty(0), flush=True)


@pytest.mark.parametrize('mode', [None, 'WINLINK', 'P2P'])
def test_failure_waits_out_the_final_request_reply_window(mode):
    owner, modem, audio, clock, deadline = final_request(mode)
    last_end = audio.edges[-1][1]
    reply_window = audio.edges[-2][1] - audio.edges[-3][1]
    next_keyings = []
    modem.observer.modem_disconnected = lambda: next_keyings.append(clock.now)
    clock.now = max(clock.now, deadline)
    owner.step()
    assert modem.station.state == VaraState.CONNECTING
    assert not next_keyings
    clock.now = owner._retry_at - .001
    owner.step()
    assert not next_keyings
    clock.now = owner._retry_at
    count = len(audio.bursts)
    owner.step()
    assert modem.station.state != VaraState.CONNECTING
    assert len(audio.bursts) == count
    assert len(next_keyings) == 1
    assert next_keyings[0] - last_end >= reply_window - 1e-9


@pytest.mark.parametrize('mode', [None, 'WINLINK', 'P2P'])
@pytest.mark.parametrize('buffered', [False, True])
def test_reply_to_final_request_connects_after_attempt_deadline(mode, buffered):
    owner, modem, audio, clock, deadline = final_request(mode)
    clock.now = max(clock.now, deadline)
    owner.step()
    assert modem.station.connect_request_pending
    clock.now = owner._retry_at if buffered else owner._retry_at - .1
    replies = []
    peer = VaraStationHandshake(['WI9YZA'], _IO(replies), bw='500')
    peer.listen(True)
    receive(peer, audio.bursts[-1])
    assert replies

    def next_reply(timeout, hs=None):
        if replies:
            samples = replies.pop(0)
            if buffered and hs.connect_request_pending:
                for at in range(0, len(samples), 1024):
                    hs.on_rx_stream(samples[at:at + 1024])
                assert hs.connect_request_pending
            else:
                receive(hs, samples)

    audio.next_rx_burst = next_reply
    owner.step()
    assert modem.station.connect_setup_pending
    receive(peer, audio.bursts[-1])
    while replies:
        owner.step()
    assert modem.connected
    assert peer.state == VaraState.CONNECTED
    assert modem.observer.closes == 0


@pytest.mark.parametrize('mode', [None, 'WINLINK', 'P2P'])
def test_refused_final_request_does_not_extend_the_attempt(mode):
    owner, modem, audio, clock = runtime(mode=mode)
    owner.step()
    deadline = owner._attempt_end
    while owner._retry_at < deadline - 8:
        clock.now = owner._retry_at
        owner.step()
    audio.refused = True
    clock.now = owner._retry_at
    owner.step()
    clock.now = deadline
    owner.step()
    assert modem.station.state != VaraState.CONNECTING
    assert modem.observer.closes == 1


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('block', [480, 1024])
def test_only_the_last_window_takes_an_answer_on_its_last_symbol(bw, block):
    answer = np.pad(M.synth_burst('W9SSJ', F.connect_response(bw)), (24000, 0))[:-M.HOP // 4]

    def station():
        sent = []
        hs = VaraStationHandshake(['W1AW'], _IO(sent), bw=bw)
        hs.originate('W9SSJ', 'W1AW')
        for at in range(0, len(answer), block):
            hs.on_rx_stream(answer[at:at + block])
        assert hs.connect_request_pending and len(sent) == 1
        return hs, sent

    hs, sent = station()
    hs.retry_connect()
    assert hs.answer_arriving and len(sent) == 1
    hs, sent = station()
    hs.on_rx_stream((), flush=True, final=True)
    assert hs.connect_setup_pending and len(sent) == 2


def test_a_repeated_call_waits_for_a_channel_that_stays_clear():
    owner, modem, audio, clock = runtime(mode=None)
    owner.step()
    calls = len(audio.bursts)
    due = owner._retry_at
    # Another station keys 2 s before the repeat is due, dips for 0.1 s as it
    # falls due, and stops 1.1 s later.
    lit = lambda t: due - 2 <= t < due - .05 or due + .05 <= t < due + 1.1
    audio.channel_active = lambda bw: lit(clock.now)
    clock.now = due - 3
    while clock.now < due + 1.1 + 1.4:
        owner.step()
        assert len(audio.bursts) == calls, clock.now - due
        clock.now += .05
    while clock.now < due + 1.1 + 1.6:
        owner.step()
        clock.now += .05
    assert len(audio.bursts) == calls + 1
