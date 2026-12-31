# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Eight-symbol answers read whole when their pairs are not all exact.

Levels are the burst's power over noise in 3 kHz.
"""
import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M

from . import corpora

CALLED, BW = "KB8AY", "500"
BAND = M.band_for(BW)
FAMILY = A._answer_family(CALLED, BW)
CONTINUE = F.over_continue(CALLED, BW)[0]
LEAD = 9600


def heard(pairs, snr_db, seed):
    rng = np.random.default_rng(seed)
    burst = M.synth_tone_pairs(pairs)
    sigma = np.sqrt(np.mean(burst ** 2) / 10 ** (snr_db / 10) * (M.FS / 2) / 3000)
    x = np.concatenate((np.zeros(LEAD), burst, np.zeros(LEAD)))
    return x + rng.normal(0, sigma, len(x))


def read(x, pairs=CONTINUE):
    return A._soft_octet(A._band_power(x, BAND), pairs, FAMILY, BAND)


def test_a_continue_is_placed_three_decibels_under_its_exact_read():
    placed = [read(heard(CONTINUE, -8.0, seed)) for seed in range(12)]
    assert sum(at is not None for at in placed) >= 10
    assert all(abs(at - LEAD) <= M.HOP // 4 for at in placed if at is not None)


@pytest.mark.parametrize("snr_db", (-9.0, 0.0, 20.0))
def test_no_other_answer_of_the_link_is_read_as_the_continue(snr_db):
    mine = tuple(map(tuple, CONTINUE))
    for seed, form in enumerate(f for f in FAMILY if f != mine):
        assert read(heard(form, snr_db, seed)) is None


def test_noise_and_standing_carriers_hold_nothing():
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 0.1, 20 * M.FS)
    assert all(read(noise, form) is None for form in FAMILY)
    n = np.arange(2 * M.FS)
    for a, b in set(CONTINUE):
        standing = sum(np.cos(2 * np.pi * k * n / M.NFFT) for k in (a, b))
        assert read(standing + rng.normal(0, 0.05, len(n))) is None


def test_the_answer_waits_for_the_audio_either_side_of_it():
    x = heard(CONTINUE, 6.0, 1)
    end = LEAD + (F.OVER_CONTINUE_NSYM - 1) * M.HOP + M.STRIDE
    assert read(x[:end]) is None
    assert read(x) is not None


def test_nothing_in_the_shared_recordings_stands_as_an_answer():
    fixtures = sorted(corpora.REGRESS_FIXTURES.glob("pos_p*.wav"))
    if not fixtures:
        pytest.skip("shared regression corpus not present")
    for path in fixtures:
        x = corpora.wav_mono(path)[:60 * M.FS]
        power = A._band_power(x / (np.abs(x).max() or 1.0), BAND)
        for form in FAMILY[:8]:
            assert A._soft_octet(power, form, FAMILY, BAND) is None, (path.name, form)


def test_a_strong_frame_with_a_pair_missing_is_left_to_the_exact_readers():
    burst = M.synth_tone_pairs(CONTINUE)
    burst[4 * M.HOP:4 * M.HOP + M.STRIDE] -= M.synth_tone_pairs((CONTINUE[4],))
    x = np.concatenate((np.zeros(LEAD), burst, np.zeros(LEAD)))
    assert read(x + np.random.default_rng(2).normal(0, 0.002, len(x))) is None
