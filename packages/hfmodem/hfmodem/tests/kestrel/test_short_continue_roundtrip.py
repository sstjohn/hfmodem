# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A Kestrel DATA sender must accept the short16 ACK its peer keys."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_data_over_gate import _connected


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('route', ['bracket', 'stream'])
def test_short_continue_retires_only_the_answered_over(monkeypatch, bw, role, route):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(A, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    sender, io = _connected(bw=bw, role=role)
    sender.turn = A._TURN_OURS
    sender.send(b'A' * 256)
    pending = sender._tx_pending
    assert pending is not None
    peer, peer_io = _connected(
        bw=bw, role='responder' if role == 'initiator' else 'initiator')
    assert peer._tx_continue_answer(A.OVER_CONTINUE_SHORT) == A.OVER_CONTINUE_SHORT
    audio = np.pad(peer_io.sent[-1], (4800, 4800))
    clock.now += (len(io.sent[-1]) + len(audio)) / M.FS
    if route == 'bracket':
        sender.on_rx_audio(audio)
    else:
        for start in range(0, len(audio), 480):
            sender.on_rx_stream(audio[start:start + 480])
    assert sender._tx_pending != pending, io.msgs
    assert sender.payload_ledger.confirmed == len(pending[0]) - 1
    assert sender.state == A.VaraState.CONNECTED
    # The stream and its later bracket describe one received transmission.
    confirmed, next_pending = sender.payload_ledger.confirmed, sender._tx_pending
    sender.on_rx_audio(audio)
    assert (sender.payload_ledger.confirmed, sender._tx_pending) == (confirmed, next_pending)


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('negative', ['own-role', 'wrong-call', 'nak', 'cut-tail',
                                    'wrong-tone', 'stale', 'before-data', 'final', 'peer-turn',
                                    'receive-window'])
def test_short_continue_rejects_unearned_delivery_credit(monkeypatch, bw, role, negative):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(A, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    sender, io = _connected(bw=bw, role=role)
    sender.turn = A._TURN_OURS
    sender.send(b'A' * (10 if negative == 'final' else 256))
    pending = sender._tx_pending
    seed = 289 if role == 'initiator' else 61
    if negative == 'own-role':
        seed = 61 if role == 'initiator' else 289
    kind = F.for_bw(replace(F.SESSION_OVER_RESPONSE_SHORT, seed_off=seed,
                           preadv=31 if negative == 'nak' else 1), bw)
    called = 'W1AW' if negative == 'wrong-call' else sender.called
    tones = F.handshake_tones(called, kind)
    if negative == 'wrong-tone':
        tones = list(tones)
        tones[8] = next(t for t in tones if t != tones[8])
    audio = M.synth_tones(tones)
    if negative == 'cut-tail':
        audio = audio[:-M.HOP]
    audio = np.pad(audio, (4800, 48000 if negative == 'stale' else 4800))
    clock.now += (len(io.sent[-1]) + len(audio)) / M.FS
    if negative == 'before-data':
        clock.now -= 1
    if negative == 'peer-turn':
        sender.turn = A._TURN_PEER
    if negative == 'receive-window':
        sender._held_answer = object()
    assert not sender._peer_short_continue(audio)
    assert sender._tx_pending == pending
    assert sender.payload_ledger.confirmed == 0


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('route', ['bracket', 'stream'])
@pytest.mark.parametrize('retry', [False, True], ids=['original', 'retry'])
@pytest.mark.parametrize('transport', ['drain', 'unkey', 'queued'])
@pytest.mark.parametrize('evidence', [False, True], ids=['fallback', 'audio-clock'])
def test_short_continue_uses_data_playback_end(
        monkeypatch, bw, role, route, retry, transport, evidence):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(A, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    sender, io = _connected(bw=bw, role=role)
    sender.turn = A._TURN_OURS
    transmit, key = io.tx, io.key
    ends = []

    def playback(samples):
        transmit(samples)
        # An explicit audio clock also knows time spent queued before playback.
        queue_delay = (1.25 if transport == 'queued' else .35) if evidence else 0
        ends.append(clock.now + queue_delay + len(samples) / M.FS)
        if transport != 'queued':
            clock.now = ends[-1] + (.2 if transport == 'drain' else 0)

    def unkey(on):
        key(on)
        if not on and transport == 'unkey':
            clock.now += .2

    io.tx, io.key = playback, unkey
    if evidence:
        io.tx_playback_end = lambda: ends[-1]
    sender.send(b'A' * 256)
    if retry:
        clock.now = max(clock.now, ends[-1]) + 1
        sender._retry_data_over(peer_asked=True)
        assert sender._tx_retries == 1
    pending, end = sender._tx_pending, ends[-1]
    assert pending is not None
    peer, peer_io = _connected(
        bw=bw, role='responder' if role == 'initiator' else 'initiator')
    peer._tx_continue_answer(A.OVER_CONTINUE_SHORT)
    audio = np.pad(peer_io.sent[-1], (4800, 4800))
    onset = -.9 if transport == 'queued' else .075
    # Start of the ACK itself, not its leading silence. Captured audio can
    # begin during drain/unkey and arrive in a callback after handling returns.
    start = end + onset - 4800 / M.FS
    if transport == 'queued':
        assert start > sender._unkeyed_at
    elif transport == 'drain':
        assert end + onset < sender._unkeyed_at
    else:
        assert end + onset < clock.now
    if route == 'bracket':
        clock.now = start + len(audio) / M.FS
        sender.on_rx_audio(audio)
    else:
        for offset in range(0, len(audio), 480):
            chunk = audio[offset:offset + 480]
            captured_at = start + (offset + len(chunk)) / M.FS
            clock.now = max(clock.now, captured_at)
            sender.on_rx_stream(chunk)
    if transport == 'queued':
        assert sender._tx_pending == pending, io.msgs
        assert sender.payload_ledger.confirmed == 0
    else:
        assert sender._tx_pending != pending, io.msgs
        assert sender.payload_ledger.confirmed == len(pending[0]) - 1
