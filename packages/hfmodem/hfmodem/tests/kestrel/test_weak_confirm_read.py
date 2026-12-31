# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The caller's confirm read whole behind our connected-ack when its tones are
not all exact.

Levels are the burst's power over noise in 3 kHz.
"""
import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M

from . import corpora
from .test_idle_poll import clock, _Clock  # noqa: F401
from .test_responder_control_stream import feed, station

CALLED, BW = "W9SSJ-15", "500"
BAND = M.band_for(BW)
KINDS = (*A._RESPONDER_CONFIRM_START_500, *A._RESPONDER_CONFIRM_LONG_500.values())
FAMILY = [np.asarray(F.handshake_tones(CALLED, F.for_bw(kind, BW))) for kind in KINDS]
LEAD = 14400


def heard(which, snr_db, seed, called=CALLED, lead=LEAD):
    rng = np.random.default_rng(seed)
    burst = M.synth_burst(called, F.for_bw(KINDS[which], BW))
    sigma = np.sqrt(np.mean(burst ** 2) / 10 ** (snr_db / 10) * (M.FS / 2) / 3000)
    x = np.concatenate((np.zeros(lead), burst, np.zeros(LEAD)))
    return x + rng.normal(0, sigma, len(x))


def read(x):
    return A._soft_family(A._band_power(x, BAND), FAMILY, BAND)


@pytest.mark.parametrize("which", (0, 6, 7))
def test_a_confirm_is_placed_two_decibels_under_its_exact_read(which):
    placed = [read(heard(which, -12.0, seed)) for seed in range(10)]
    assert sum(found is not None for found in placed) >= 8
    assert all(found[0] == which and abs(found[1] - LEAD) <= M.HOP // 4
               for found in placed if found is not None)


@pytest.mark.parametrize("snr_db", (-12.0, 0.0, 20.0))
def test_a_confirm_keyed_to_another_station_is_not_read(snr_db):
    for which in range(len(KINDS)):
        assert read(heard(which, snr_db, which, called="K1ABC")) is None


def test_noise_and_standing_carriers_hold_nothing():
    rng = np.random.default_rng(5)
    assert read(rng.normal(0, 0.1, 20 * M.FS)) is None
    n = np.arange(2 * M.FS)
    standing = sum(np.cos(2 * np.pi * k * n / M.NFFT) for k in set(FAMILY[0][:3].tolist()))
    assert read(standing + rng.normal(0, 0.05, len(n))) is None


def test_the_confirm_waits_for_the_audio_behind_it():
    x = heard(0, -6.0, 1)
    assert read(x[:LEAD + A._span(KINDS[0])]) is None
    assert read(x) is not None


def test_a_confirm_at_the_head_of_the_audio_is_read_when_none_is_asked_before_it():
    x = heard(0, -12.0, 2, lead=3360)
    assert read(x) is None
    assert A._soft_family(A._band_power(x, BAND), FAMILY, BAND, lead=0) == (0, pytest.approx(3360, abs=M.HOP // 4))


def test_nothing_in_the_shared_recordings_stands_as_a_confirm():
    fixtures = sorted(corpora.REGRESS_FIXTURES.glob("pos_p*.wav"))
    if not fixtures:
        pytest.skip("shared regression corpus not present")
    for path in fixtures:
        x = corpora.wav_mono(path)[:30 * M.FS]
        assert read(x / (np.abs(x).max() or 1.0)) is None, path.name


def awaiting():
    hs, io = station(CALLED)
    hs._acked_at = (hs.progress, _Clock.t)
    return hs, io


@pytest.mark.parametrize("lead", (3360, LEAD))
def test_a_weak_confirm_behind_our_connected_ack_is_answered(lead):
    hs, io = awaiting()
    feed(hs, np.r_[heard(0, -12.0, 3, lead=lead), np.zeros(M.FS // 2)])
    assert len(io.sent) == 1, io.msgs
    assert np.array_equal(io.sent[0], M.synth_tone_pairs(F.control_bursts(hs.caller, BW, 0)[1]))
    assert hs._acked_at is None


def test_the_whole_read_is_kept_to_the_wait_behind_our_connected_ack():
    hs, io = station(CALLED)
    feed(hs, np.r_[heard(0, -12.0, 3), np.zeros(M.FS // 2)])
    assert not io.sent, io.msgs
