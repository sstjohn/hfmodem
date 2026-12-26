# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Overlapping host commands and lost handovers between two VARA stations."""
import numpy as np
import pytest

from hfmodem.kestrel.host.staged_runtime import StagedHostRuntime, Transmission, TransmissionToken
from .two_stations import DELAY, FS, _mix, exchange

WIDTHS = ['500', '2300', '2750']


def test_receiver_mutes_both_noise_and_peer_while_keyed():
    local = Transmission(TransmissionToken(1), np.zeros(3), DELAY + 2, DELAY + 5)
    peer = Transmission(TransmissionToken(2), np.arange(1., 7.), 1, 7)
    samples = np.ones(8)
    for at in (0, 4):
        _mix(samples[at:at + 4], DELAY + at, [(local, local.pcm)], [(peer, peer.pcm)])
    np.testing.assert_allclose(samples, [1, 2, 0, 0, 0, 6, 7, 1])


def contact(bw, case):
    rng = np.random.default_rng(1)
    ends = [StagedHostRuntime(mycall=call, bandwidth=bw, chat=case == 'grant')
            for call in ('W9SSJ', 'W1AW')]
    down, sent, trace, lost = {}, [b'', b''], [], []
    kind = [{}, {}]
    for i, end in enumerate(ends):
        end.transport.tx_metadata = kind[i].update

    def observe(i, ack):
        for at, event, _, _ in ack.callbacks:
            if event == 'modem_disconnected':
                down[i] = at

    def channel(i, tx, pcm):
        name = kind[i].get('packet_kind', '')
        trace.append((i, name, tx.start_sample, tx.end_sample))
        if not lost and i == 0 and (
            case == 'answer' and sent[1] and name == 'session-control'
            or case == 'release' and name == 'session-turn-release'
        ):
            lost.append(name)
            return np.zeros_like(pcm)
        return pcm

    closing = ready = None

    def commands(host, at, got):
        nonlocal closing, ready

        def send(i, n):
            data = rng.bytes(n)
            sent[i] += data
            host(i, at, 'send', data)

        if down:
            return len(down) == 2 or at > min(down.values()) + 6 * FS
        if not all(end.modem.connected for end in ends):
            return False
        if not any(sent):
            if case == 'release':
                send(0, 180)
            else:
                send(1, 180)
        elif case == 'release' and got[1] == sent[0] and not sent[1]:
            send(1, 25)
        elif case == 'grant' and got[0] == sent[1] and not sent[0]:
            send(0, 180)
        elif got[0] and got[0] == sent[1] and not closing and got[1] == sent[0]:
            if case == 'grant':
                ready = ready or at
                # Both hosts act during the caller's empty handover.
                if at < ready + FS:
                    return False
            if case == 'answer' and not sent[0]:
                send(0, 220)
            else:
                if case == 'grant':
                    send(1, 25)
                closing = at
                host(0, at, 'disconnect')
        return False

    got = exchange(ends, rng, commands, seconds=80, channel=channel, observe=observe)
    assert bool(lost) == (case in ('answer', 'release')), trace
    assert sum(map(len, sent)) == dict(grant=385, release=205, handover=180, answer=400)[case]
    assert got == sent[::-1], (list(map(len, got)), trace)
    assert closing and len(down) == 2 and abs(down[0] - down[1]) < 2 * FS, (down, trace)
    if case == 'release':
        assert sum(i == 0 and name == 'session-turn-release' for i, name, *_ in trace) == 2
    if case == 'handover':
        assert not any(i == 0 and name == 'session-turn-request' and start >= closing
                       for i, name, start, _ in trace)
        assert down[0] < closing + 4 * FS, trace


@pytest.mark.parametrize('bw', WIDTHS)
@pytest.mark.parametrize('case', ['handover', 'grant', 'release'])
def test_turn_at_close(bw, case):
    contact(bw, case)


def test_bw500_final_query_with_caller_traffic():
    contact('500', 'answer')
