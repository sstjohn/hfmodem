# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A called station's turn request behind our link-setup, read whole in band noise."""
from pathlib import Path

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_setup_turn_idle import IO

CLIP = Path(__file__).with_name('fixtures') / 'link-turn-request-1223' / 'aj6lg.flac'
#: Where the recorded request ends, from the clip's first sample.
ENDS = 4.90 + A._span(F.SESSION_TURN_REQUEST_RESPONDER) / M.FS


def awaiting(caller='W9SSJ', called='AJ6LG'):
    io = IO()
    hs = A.VaraStationHandshake([caller], io, bw='500', high_speed=True)
    hs.originate(called, caller)
    hs.on_rx_tones(F.handshake_tones(called, F.connect_response('500', 4)),
                   F.connect_response('500'))
    assert hs.step == A._I_LINKSETUP_SENT
    io.sent.clear()
    return hs, io


def stream(hs, io, x, block):
    """Where the answer was keyed, in seconds from the first sample, or None."""
    for at in range(0, len(x), block):
        hs.on_rx_stream(x[at:at + block])
        if io.sent:
            return min(at + block, len(x)) / M.FS
    return None


def check_recorded_answer(hs, io, block):
    keyed = stream(hs, io, wav.read(CLIP, M.FS), block)
    assert hs.state == A.VaraState.CONNECTED, io.logs
    assert len(io.connections) == 1 and len(io.sent) == 1
    np.testing.assert_allclose(io.sent[0], M.synth_burst(
        'AJ6LG', F.for_bw(F.SESSION_TURN_RELEASE, '500')))
    assert M.HOP / M.FS <= keyed - ENDS <= 6 * M.HOP / M.FS + block / M.FS, keyed - ENDS


@pytest.mark.parametrize('block', [960, 4096])
def test_a_request_under_the_noise_brings_the_link_up(block):
    check_recorded_answer(*awaiting(), block)


@pytest.mark.parametrize('lead', range(1, 8))
def test_recorded_request_is_answered_on_the_shared_grid(monkeypatch, lead):
    hs, io = awaiting()
    read = hs._turn_request_at
    starts = []

    def request(samples, *args, **kwargs):
        start = hs._front_heard - len(samples)
        at = read(samples, *args, **kwargs)
        if at is not None:
            starts.append(start)
        return at

    monkeypatch.setattr(hs, '_turn_request_at', request)
    hs.on_rx_stream(np.zeros(lead))
    check_recorded_answer(hs, io, 960)
    assert starts and all(start % 8 == 0 for start in starts), starts


def test_the_same_request_is_not_ours_when_we_are_someone_else():
    hs, io = awaiting(caller='N3BVT')
    assert stream(hs, io, wav.read(CLIP, M.FS), 960) is None
    assert hs.state == A.VaraState.CONNECTING and not io.connections


def test_a_request_still_arriving_is_not_answered():
    hs, io = awaiting()
    x = wav.read(CLIP, M.FS)[:int((ENDS + .02) * M.FS)]
    assert stream(hs, io, x, 960) is None
    assert hs.state == A.VaraState.CONNECTING


def test_noise_behind_a_setup_does_not_bring_the_link_up():
    hs, io = awaiting()
    x = np.random.default_rng(1223).normal(0, .1, 30 * M.FS)
    assert stream(hs, io, x, 4096) is None
    assert hs.state == A.VaraState.CONNECTING


def steady_carriers(hs, call, kind):
    tones = hs._burst_tones(call, kind)
    rng = np.random.default_rng(1224)
    phase = 2 * np.pi * np.arange(A._span(kind)) / M.NFFT
    x = rng.normal(0, .005, len(phase))
    # Opposite phases reduce leakage into the bins between adjacent BW500 carriers.
    for k in np.unique(tones):
        x += rng.uniform(.028, .032) * np.cos(k * (phase + np.pi / 2))
    score = A._burst_match(x, [(t, t) for t in tones], hs._band)
    return x, score


def test_steady_carriers_do_not_bring_the_link_up():
    hs, io = awaiting()
    x, score = steady_carriers(hs, hs.caller, F.SESSION_TURN_REQUEST_RESPONDER)
    assert score > A._LINK_ASK_MATCH
    assert stream(hs, io, np.pad(x, (7000, 12000)), 960) is None
    assert hs.state == A.VaraState.CONNECTING and not io.connections


def test_a_late_ack_in_a_long_bracket_is_not_ours():
    hs, _ = awaiting()
    ack = M.synth_tone_pairs(F.control_bursts(hs.caller, hs.bw)[1])
    assert hs._ack_evidence(ack)
    noise = np.random.default_rng(1224).normal(0, .01, 3 * M.FS)
    assert not hs._ack_evidence(np.r_[noise, ack])


def test_setup_scans_reuse_shared_analysis_after_an_odd_block(monkeypatch):
    hs, io = awaiting()
    # Full-rate tails take 3.5%, 5.8% and 5.3% of the respective windows.
    limits = {'_turn_request_at': .07, '_link_setup_nacked': .12, '_peer_setup_poll': .11}
    whole = dict.fromkeys(limits, 0)
    full = dict.fromkeys(limits, 0)
    poll_windows = []
    active = None

    def scan(name):
        read = getattr(hs, name)

        def measured(*args, **kwargs):
            nonlocal active
            active = name
            try:
                return read(*args, **kwargs)
            finally:
                active = None

        monkeypatch.setattr(hs, name, measured)

    def count(owner, name, totals):
        transform = getattr(owner, name)

        def measured(x, *args, **kwargs):
            if active:
                totals[active] += len(x)
                if active == '_peer_setup_poll' and totals is whole:
                    poll_windows.append(len(x))
            return transform(x, *args, **kwargs)

        monkeypatch.setattr(owner, name, measured)

    for name in limits:
        scan(name)
    count(hs, '_cached_power', whole)
    count(hs, '_cached_control', whole)
    count(A, '_band_power', full)
    count(A, '_fullrate_top3_track', full)
    rng = np.random.default_rng(1224)
    hs.on_rx_stream(rng.normal(0, .1, 137))
    assert stream(hs, io, rng.normal(0, .1, 5 * M.FS), 960) is None
    for name, limit in limits.items():
        assert full[name] < limit * whole[name], (name, full, whole)
    assert max(poll_windows) <= A._POLL_MIN + A._GRANT_FRESH_S * M.FS + M.HOP
