# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy.signal import hilbert, resample_poly

from hfmodem.shrike import p4rx


@pytest.mark.parametrize("fs", [47996, 48000, 44100])
def test_audio_to_baseband_matches_plain_resample_poly(fs):
    x = np.random.default_rng(fs).standard_normal(fs // 4)
    g = np.gcd(p4rx.SAMPLE_RATE, fs)
    z = hilbert(x) * np.exp(-2j * np.pi * p4rx.CENTRE_HZ * np.arange(x.size) / fs)
    want = resample_poly(z, p4rx.SAMPLE_RATE // g, fs // g)
    assert np.array_equal(p4rx.audio_to_baseband(x, fs, centre_hz=p4rx.CENTRE_HZ), want)


def test_taps_are_designed_once_per_ratio():
    p4rx._resample_taps.cache_clear()
    x = np.zeros(4800)
    p4rx.audio_to_baseband(x, 47996, centre_hz=p4rx.CENTRE_HZ)
    p4rx.audio_to_baseband(x, 47996, centre_hz=p4rx.CENTRE_HZ)
    info = p4rx._resample_taps.cache_info()
    assert (info.misses, info.hits) == (1, 1)
