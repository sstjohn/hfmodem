# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Answer requests on both session streams."""
import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_frames as F, vara_mfsk as M
from hfmodem.station.mail import VaraLoopback
from .receive_window_helpers import feed, full_body, station
from .test_idle_poll import clock, _Clock  # noqa: F401


def query_signal(h, symbols, phase):
    if h.role == 'responder':
        kinds = F.SESSION_ANSWER_QUERIES_SHORT if symbols == 16 else F.SESSION_INTERMEDIATE_ANSWER_QUERIES
    elif symbols == 16:
        kinds = F.SESSION_RESPONDER_IDLE_SHORT, F.SESSION_RESPONDER_OVER_IDLE_SHORT
    else:
        kinds = F.SESSION_RESPONDER_IDLE, F.SESSION_RESPONDER_OVER_IDLE
    return M.synth_burst(h.called, F.for_bw(kinds[phase], h.bw))


def receive(h, byte, level=4, *, hold=False):
    size = phy.body_size(h.bw, phy.level_key(h.bw, level))
    payload = byte * (size - 1)
    h._rx_read = (level, None)
    h._accept_data_over(np.zeros(0), [full_body(payload, h.caller, size)], hold,
                        (h._peer_run_500, h._peer_paired_500, h._peer_over_state))
    return payload


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('symbols', [16, 32])
@pytest.mark.parametrize('phase', [0, 1])
@pytest.mark.parametrize('losses', [1, 2])
def test_answer_to_a_repeated_query(monkeypatch, bw, role, symbols, phase, losses):
    h, io = station(bw, role)
    text = b''.join(receive(h, b'x') for _ in range(phase + 1))
    saved = h._rx_window.A
    assert saved.phase == phase and saved.sent
    seen = []
    query = h._rx_query

    def observe(**kw):
        seen.append(kw.get('phase'))
        return query(**kw)

    monkeypatch.setattr(h, '_rx_query', observe)
    signal = query_signal(h, symbols, phase)
    for _ in range(losses):
        before = len(io.sent)
        if losses == 1:
            _Clock.t += 1 + len(signal) / M.FS
            h.on_rx_audio(signal)
        else:
            feed(h, np.r_[np.zeros(M.FS), signal])
        assert len(io.sent) == before + 1 and h._rx_window.A is saved, io.msgs
        assert b''.join(io.host) == text
    assert seen == [phase] * losses


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('symbols', [16, 32])
@pytest.mark.parametrize('phase', [0, 1])
def test_next_phase_keeps_equal_text(bw, role, symbols, phase):
    h, io = station(bw, role)
    text = b''.join(receive(h, b'x') for _ in range(2 - phase))
    signal = query_signal(h, symbols, phase)
    _Clock.t += 12 + len(signal) / M.FS
    h.on_rx_audio(signal)
    assert h._rx_window.A.kind == 'nak' and h._rx_window.T is None, io.msgs
    text += receive(h, b'x')
    assert b''.join(io.host) == text


def test_loopback_counts_a_pair_once_and_a_resend_again():
    peer = VaraLoopback('W9SSJ', 'K7ABC', pair_after=1).peer
    keyed = []
    peer.transmit = keyed.append
    peer.send(b'x' * (89 * 3))
    peer._next_over()
    for phase in (0, 1, 0):
        if phase:
            peer._acknowledged()
            peer._next_over()
            assert peer.pairs == 1
        elif peer.pairs:
            peer._key_over()
        kind = (F.SESSION_RESPONDER_IDLE, F.SESSION_RESPONDER_OVER_IDLE)[phase]
        for _ in range(2):
            peer.idle()
            assert M.demod_tones(keyed[-1], 32) == F.handshake_tones(peer.mycall, kind)


@pytest.mark.parametrize('phase', [0, 1])
def test_held_query_keeps_its_phase_across_scans(monkeypatch, phase):
    h, _ = station('2300', 'initiator')
    receive(h, b'x', hold=True)
    signal = query_signal(h, 32, phase)
    _Clock.t += len(signal) / M.FS
    assert h._peer_responder_idle(signal)
    assert not h._a_gap()
    start = h._idle_end - len(signal) / M.FS
    h._query_start = start + 10
    assert h._peer_responder_idle(query_signal(h, 32, phase ^ 1))
    seen = []
    monkeypatch.setattr(h, '_rx_query', lambda **kw: seen.append((kw['phase'], kw['query_start'])))
    h._release_held_answer(1)
    assert seen == [(phase, start)]


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('delay_ms', [0, 10, 20, 30, 50, 75, 100, 125, 150, 175, 200])
def test_lost_answer_after_each_over(bw, role, delay_ms):
    h, io = station(bw, role)
    text = np.random.default_rng(1).integers(32, 127, 450, dtype=np.uint8).tobytes()
    size = phy.body_size(bw, phy.level_key(bw, 4))
    chunks = [text[i:i + size - 1] for i in range(0, len(text), size - 1)]
    n = 0
    while chunks:
        # Six singles, then pairs while two complete loads remain.
        count = 2 if n >= 6 and len(chunks) > 2 else 1
        group, chunks = chunks[:count], chunks[count:]
        bodies = [full_body(part, h.caller, size) for part in group]
        h._rx_read = (4, None)
        _Clock.t += phy.burst_samples(bw, 4, count) / M.FS
        h._accept_data_over(np.zeros(0), bodies, False,
                            (h._peer_run_500, h._peer_paired_500, h._peer_over_state))
        answer = h._rx_window.A
        assert answer.sent and answer.phase == n % 2
        assert answer.kind == ('continue' if chunks else 'final')
        before = len(io.sent)
        if role == 'initiator':
            signal = M.synth_tone_pairs(F.answer_query(h.called, bw, n % 2))
        else:
            signal = query_signal(h, 16 if bw == '500' else 32, n % 2)
        delay = delay_ms * M.FS // 1000
        lead = M.FS // 5 + 2 * delay
        end = _Clock.t + (lead + len(signal)) / M.FS
        feed(h, np.r_[np.zeros(lead), signal])
        assert len(io.sent) == before + 1 and h._rx_window.A is answer, io.msgs
        if bw == '500' and role == 'initiator':
            assert io.at[-1] + delay / M.FS >= end + .1
        assert b''.join(io.host) == text[:len(text) - sum(map(len, chunks))]
        n += 1
    assert n == (9 if bw == '500' else 6) and b''.join(io.host) == text
