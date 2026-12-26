# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Soft responder pairs retain real weak controls, not missing/contrary symbols."""
import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import _feed, _station, clock as clock
from .test_noisy_close_1023 import audio, CUT, CUT_START, PEER, KESTREL
from .test_responder_control_stream import station


@pytest.mark.skipif(not CUT.is_dir(), reason=f'recording not present ({CUT})')
@pytest.mark.parametrize('name,first,expected', [('noise09-answerer', 75.18, 10),
                                              ('noise055-answerer', 75.01, 11)])
def test_every_previously_read_peer_ack_retains_soft_complete_acceptance(name, first, expected):
    x = audio(name)
    hs, _ = station(called=KESTREL)
    hs.caller = PEER
    pairs = F.control_bursts(PEER, '500', 1)[0]
    family = A._control_family(PEER, KESTREL, '500')
    accepted = 0
    for k in range(11):
        t = first + 2.24*k - CUT_START
        clip = x[int((t-.3)*M.FS):int((t+1)*M.FS)]
        power = A._band_power(clip, hs._band)
        if A._soft_pairs(power, pairs, family, hs._band) is None:
            continue
        accepted += 1
        track = hs._cached_control(clip, band=hs._band)
        assert hs._complete_responder_pair(clip, pairs, track, power), (name, k)
    assert accepted == expected


@pytest.mark.parametrize('seed', range(32))
@pytest.mark.parametrize('rms', [.01, .05, .2])
def test_truncated_handover_with_noise_tail_cannot_take_turn(seed, rms):
    from .test_responder_control_stream import feed
    hs, io = station()
    hs._answer_owed = A._OWED_RELEASE
    pairs = F.caller_turn_grant(hs.called, '500')
    frame = M.synth_tone_pairs(pairs)
    tail = np.random.default_rng(seed).normal(0, rms, 3*M.HOP)
    feed(hs, np.concatenate([np.zeros(4800), frame[:-3*M.HOP], tail, np.zeros(24000)]))
    assert hs.turn == A._TURN_PEER and hs._answer_owed == A._OWED_RELEASE
    assert not io.sent


@pytest.mark.parametrize('called', ['K0AOD', 'W1AW', 'N1XYZ'])
@pytest.mark.parametrize('silent', [2, 4, 6])
def test_a_peer_grant_with_a_silent_head_is_not_read_on_its_weaker_carriers(called, silent):
    """opennms answering K0AOD at BW500, 178 bytes: its DATA over began 0.2 s
    into a scan that read the turn grant off the over's head and the silence
    before it, and our poll went out across the over."""
    hs, _ = station()
    hs.role, hs.called, hs.caller = 'initiator', called, 'KD9ABC'
    hs.turn = A._TURN_PEER
    grant = M.synth_tone_pairs(F.turn_grant(called, '500')).copy()
    grant[:silent*M.HOP] = 0
    assert not hs._peer_turn_grant(np.concatenate([np.zeros(2400), grant, np.zeros(9600)]))
    whole = M.synth_tone_pairs(F.turn_grant(called, '500'))
    assert hs._peer_turn_grant(np.concatenate([np.zeros(2400), whole, np.zeros(9600)]))


@pytest.mark.parametrize('level,seed', [(1, 116), (2, 116), (2, 890), (3, 979), (4, 979)])
def test_noisy_data_keeps_the_peer_turn_through_delivery(level, seed):
    hs, io = _station('500')
    hs.called = 'K7ABC'
    hs.turn, hs._released = A._TURN_PEER, True
    hs._rec500 = phy.level_key('500', level)
    hs._key(False)
    rng = np.random.default_rng(seed)
    payload = rng.bytes(phy.body_size('500', hs._rec500) - 1)
    over = A.OF.data_over_tx(payload + b'\x81', bw='500', level=hs._rec500)
    over += rng.normal(0, np.sqrt(np.mean(over**2)) * 10**(-12/20), len(over))
    _feed(hs, np.pad(over, M.FS // 2))
    assert hs.turn == A._TURN_PEER, io.msgs
    assert io.host == [payload], io.msgs
    assert len(io.sent) == 1


@pytest.mark.parametrize('cut', range(4))
def test_soft_ack_at_the_echo_boundary(cut):
    hs, _ = station()
    pairs = F.control_bursts(hs.caller, '500', 1)[0]
    ack = M.synth_tone_pairs(pairs)[cut*M.HOP:]
    # A third carrier masks one pair, leaving the weaker carriers to name the ACK.
    ack[-M.STRIDE:] += M.synth_tones([49])
    clip = np.pad(ack, (0, M.HOP))
    assert hs._complete_responder_pair(clip, pairs, hs._cached_control(clip, band=hs._band))
    assert hs._soft_pairs_said
    assert hs._responder_pair_at == -cut*M.HOP


@pytest.mark.parametrize('cut,weak', [(0, False), (1, False), (0, True)])
def test_active_row_before_ack_needs_all_eleven_strong_pairs(cut, weak):
    band = M.band_for('500')
    family = A._control_family('N0BBS', 'W9SSJ', '500')
    pairs = F.control_bursts('N0BBS', '500', 0)[0]
    hop = M.HOP // A._ACK_GRID
    power = np.ones((15 * hop, band[1] - band[0] + 1))
    power[hop, min(F.BW500_TONES.carriers) - band[0]] = 200
    for i, pair in enumerate(pairs):
        row = 2 * hop + round((i * M.HOP + M._WOFF) / A._ACK_GRID)
        power[row, np.asarray(pair) - band[0]] = 6 if weak and i == 6 else 100
    at = A._soft_pairs(power, pairs, family, band, cut=cut)
    assert (at is not None) == (not cut and not weak)
