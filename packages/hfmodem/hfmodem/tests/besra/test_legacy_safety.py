# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Classic-only boundaries; synthetic signals are not ARDOP-Burst fixtures.

Burst's wire format is unpublished. These regressions exercise unknown type
bytes and unrelated multicarrier signals, not compatibility with a Burst modem.
No finite noise corpus can prove rejection of every possible waveform: classic
bare controls have no payload CRC and a signal identical to one is inseparable.
"""
from copy import deepcopy

import numpy as np
import pytest

from hfmodem.besra.arq import session as S
from hfmodem.besra.frame import frame as F
from hfmodem.besra.frame.callsign import pack_callsign
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.phy import demodulator as D, modulator as M
from hfmodem.tests.besra.test_arq_session import Pair
from hfmodem.tests.besra.test_legacy_connect import setup


UNKNOWN = tuple(t for t in range(256) if t not in F.FRAMES)


def test_use600modes_cannot_advertise_an_unimplemented_arq_ladder():
    modem, host, events, samples = setup()
    try:
        for command in ('USE600MODES TRUE', 'use600modes true'):
            host._dispatch(command)
            assert events[-1] == 'FAULT USE600MODES TRUE unsupported: no 600-baud ARQ mode'
            assert host._cfg['USE600MODES'] == 'FALSE'
        host._dispatch('USE600MODES FALSE')
        assert events[-1] == 'USE600MODES now FALSE'
        host._dispatch('USE600MODES')
        assert events[-1] == 'USE600MODES FALSE'
        assert not samples and modem.state == ArdopState.DISC
    finally:
        modem.stop()


@pytest.mark.parametrize('command', ('ARQBW 2400MAX', 'ARQBW 2400FORCED',
                                    'CALLBW 2400MAX', 'BURST TRUE', 'OFDM TRUE'))
def test_unknown_host_capability_is_declined_without_changing_classic_request(command):
    modem, host, events, samples = setup()
    try:
        host._dispatch('BESRABURST FALSE')
        host._dispatch('ARQBW 2000MAX')
        before = dict(host._cfg)
        host._dispatch(command)
        assert events[-1].startswith('FAULT ')
        assert host._cfg == before
        host._dispatch('CONNECT K7ABC')
        (frame,) = D.decode(np.pad(samples[0], (2400, 4800)))
        assert (frame.type, frame.session_id, frame.ok) == (0x34, 0xFF, True)
        assert (frame.caller, frame.target) == ('W9SSJ', 'K7ABC')
    finally:
        modem.stop()


@pytest.mark.parametrize('bw,conreq,ack', ((200, 0x31, 0x39), (500, 0x32, 0x3A),
                                        (1000, 0x33, 0x3B), (2000, 0x34, 0x3C)))
@pytest.mark.parametrize('forced', (False, True))
def test_handshake_advertises_only_classic_types_and_payloads(bw, conreq, ack, forced):
    pair = Pair(bandwidth=bw)
    pair.caller.bandwidth_forced = forced
    pair.caller.connect('K7ABC')
    dest, ft, payload, sid = pair.relay.q.popleft()
    assert ft == conreq + (4 if forced else 0)
    assert payload == pack_callsign('W9SSJ') + pack_callsign('K7ABC')
    dest.on_receive(ft, payload, sid, True)
    for _ in range(2):  # responder's grant and caller's confirmation
        dest, ft, payload, sid = pair.relay.q.popleft()
        assert ft == ack
        assert payload == bytes([24, 24, 24])  # classic nominal leader, no capability bits
        (wire,) = D.decode(np.pad(M.render_frame(ft, payload=payload, session_id=sid),
                                 (2400, 4800)))
        assert wire.ok and wire.type == ack and wire.session_id == sid
        assert wire.conack_timing_ms == 240
        dest.on_receive(ft, payload, sid, True)
    pair.pump()
    assert pair.caller.connected and pair.responder.connected


def _state(session):
    return deepcopy({k: v for k, v in vars(session).items() if k not in ('_tx', '_obs')})


@pytest.mark.parametrize('phase', ('listen', 'request', 'confirm', 'data', 'turnover', 'closing'))
def test_every_unknown_type_leaves_both_sessions_and_queued_bytes_untouched(phase):
    pair = Pair()
    if phase != 'listen':
        pair.caller.connect('K7ABC')
    if phase == 'confirm':
        for _ in range(2):
            dest, ft, payload, sid = pair.relay.q.popleft()
            dest.on_receive(ft, payload, sid, True)
    elif phase in ('data', 'turnover', 'closing'):
        pair.pump()
    pair.responder.autobreak = False
    pair.caller.queue_data(b'bytes awaiting a genuine ACK')
    pair.responder.queue_data(b'queued reply')
    if phase == 'turnover':
        pair.responder.request_break()
        pair.responder.on_receive(S.IDLE, b'', pair.responder._session, True)
    elif phase == 'closing':
        pair.caller.disconnect()
    sessions = (pair.caller, pair.responder)
    before = [_state(s) for s in sessions]
    observers = [deepcopy(vars(o)) for o in (pair.obs_a, pair.obs_b)]
    log, queued = list(pair.relay.log), list(pair.relay.q)
    for ft in UNKNOWN:
        for s in sessions:
            for ok in (False, True, True):  # repeated unknowns cannot corroborate a control
                s.on_receive(ft, b'unknown capability / payload', s._session, ok, quality=100)
    assert [_state(s) for s in sessions] == before
    assert [vars(o) for o in (pair.obs_a, pair.obs_b)] == observers
    assert pair.relay.log == log and list(pair.relay.q) == queued


def _wideband(seed):
    rng = np.random.default_rng(seed)
    # Independent random QPSK carriers at 25 Hz spacing over a 2400 Hz band,
    # changing every 40 ms. This deliberately describes no claimed Burst format.
    spectrum = np.zeros((25, 241), dtype=complex)
    spectrum[:, 12:109] = np.exp(0.5j * np.pi * rng.integers(0, 4, (25, 97)))
    wave = np.fft.irfft(spectrum, n=480).ravel()
    wave *= np.hanning(wave.size)
    return wave * (12000 / np.max(np.abs(wave)))


@pytest.mark.parametrize('seed', (0, 17, 1215))
@pytest.mark.parametrize('unknown', (None, *UNKNOWN))
def test_unrelated_wideband_and_unknown_header_bursts_never_reach_arq(seed, unknown):
    pair = Pair()
    pair.connect()
    pair.caller.queue_data(b'pending payload')
    pair.responder.autobreak = False
    pair.responder.queue_data(b'pending reply')
    prefix = (np.empty(0) if unknown is None else
              M._leader_and_sync(unknown, pair.caller._session, 240))
    samples = np.pad(np.concatenate((prefix, _wideband(seed))), (2400, 4800))
    for session in (pair.caller, pair.responder):
        before = _state(session)
        rx = D.Demodulator(expect_session=lambda: session.expected_session)
        frames = rx.decode(samples)
        for f in frames:
            session.on_receive(f.type, f.payload, f.session_id, f.ok,
                               f.quality, f.header_only)
        assert frames == []
        assert _state(session) == before
    assert D.decode(samples) == []  # unconnected listener also invents no capability


def test_soft_matcher_cannot_turn_any_unknown_type_into_a_control():
    for ft in UNKNOWN:
        for sid in (0x00, 0xAC, 0xFF):
            col = np.zeros((4, 10))
            col[F.header_symbols(ft, sid), np.arange(10)] = 1
            assert D._nearest_control(col, 0xAC) is None


@pytest.mark.parametrize('expected', (None, 0xAC))
def test_an_unknown_header_does_not_hide_the_next_genuine_legacy_frame(expected):
    unknown = np.concatenate((M._leader_and_sync(0x78, 0xAC, 240), _wideband(1215)))
    payload = b'legacy still works'
    known = M.render_frame(0x40, payload=payload, session_id=0xAC)
    samples = np.pad(np.concatenate((unknown, np.zeros(4800), known)), (2400, 4800))
    frames = D.Demodulator(expect_session=lambda: expected).decode(samples)
    assert [(f.type, f.session_id, f.ok, f.payload) for f in frames] == [
        (0x40, 0xAC, True, payload)]


def test_soft_matcher_requires_the_received_session_for_crc_less_controls():
    # A weak type tone lowers total crispness, but the foreign session tone is
    # unambiguous. The old nearest-known search erased that session mismatch.
    for ft in (0x23, 0x29, 0x2C, 0xE0, 0xFF):
        symbols = F.header_symbols(ft, 0xA4)
        col = np.zeros((4, 10))
        col[symbols, np.arange(10)] = 1
        col[(symbols[0] + 1) % 4, 0] = 0.8
        assert D._nearest_control(col, 0xAC) is None


@pytest.mark.parametrize('ft', (0x23, 0x29, 0x2C, 0xE0, 0xFF))
def test_ambiguous_control_burst_cannot_spend_bytes_or_change_roles(ft):
    pair = Pair()
    pair.connect()
    pair.caller.queue_data(b'awaiting a real ACK')
    pair.responder.autobreak = False
    pair.responder.queue_data(b'unsent reply')
    # Keep the foreign session's tones intact, but make the first two type
    # symbols ambiguous enough to enter the soft-matching path. No payload CRC
    # exists for these controls to authorize changing their session.
    foreign = pair.caller._session ^ 0x08
    symbols = F.header_symbols(ft, foreign)
    samples = M._leader_and_sync(ft, foreign, 240).astype(float)
    for symbol in (0, 1):
        start = D._LEADER_LEN + symbol * D._SYM_50
        samples[start:start + D._SYM_50] += (
            0.6 * (-1) ** symbol * M.FSK_50BD[(symbols[symbol] + 1) % 4])
    samples = np.pad(samples, (2400, 4800))
    log = list(pair.relay.log)
    for session in (pair.caller, pair.responder):
        before = _state(session)
        rx = D.Demodulator(expect_session=lambda: session.expected_session)
        frames = rx.decode(samples)
        for f in frames:
            session.on_receive(f.type, f.payload, f.session_id, f.ok,
                               f.quality, f.header_only)
        assert frames == []
        assert _state(session) == before
    assert pair.relay.log == log


def test_soft_matcher_can_repair_parity_when_type_and_session_already_agree():
    symbols = F.header_symbols(0xFF, 0xAC)
    col = np.zeros((4, 10))
    col[symbols, np.arange(10)] = 1
    col[(symbols[9] + 1) % 4, 9] = 1.1
    got = D._nearest_control(col, 0xAC)
    assert got is not None and got[0] == 0xFF
