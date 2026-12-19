# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Filter spectra share invariant taps; signal transforms retain full extents."""
import numpy as np
import pytest
from scipy.signal import fftconvolve

from hfmodem.shrike import p4rx


@pytest.mark.parametrize('n', [1, 2, 17, 280, 14883, 26784, 44640, 120001])
def test_shared_spectrum_matches_original_convolution(n):
    random = np.random.default_rng(n)
    z = random.normal(size=n) + 1j*random.normal(size=n)
    expected = fftconvolve(z, p4rx.RRC_TAPS[::-1]) / np.dot(p4rx.RRC_TAPS, p4rx.RRC_TAPS)
    actual = p4rx.matched_filter(z)
    assert actual.shape == (n+128,)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_spectra_share_only_exact_taps_and_fft_length():
    p4rx._filter_spectrum.cache_clear()
    random = np.random.default_rng(1220)
    z = random.normal(size=1000)+1j*random.normal(size=1000)
    taps = p4rx.RRC_TAPS.copy()
    for signal in (z, z.copy(), z*np.exp(.1j*np.arange(len(z))), z+1):
        result = p4rx._convolve(signal, taps)
        np.testing.assert_allclose(result, fftconvolve(signal, taps[::-1]), rtol=1e-12, atol=1e-12)
    assert p4rx._filter_spectrum.cache_info().misses == 1
    assert p4rx._filter_spectrum.cache_info().hits == 3
    taps[-1] += .01
    p4rx._convolve(z, taps)
    assert p4rx._filter_spectrum.cache_info().misses == 2
    for size in (2000, 4000, 8000, 16000, 32000):
        p4rx._convolve(np.resize(z,size),taps)
    assert p4rx._filter_spectrum.cache_info().currsize == 4
    kernel = p4rx._filter_spectrum(taps.tobytes(), 32768)
    assert not kernel.flags.writeable


def test_large_signals_do_not_retain_spectra(monkeypatch):
    monkeypatch.setattr(p4rx, '_FILTER_CACHED', 1024)
    p4rx._filter_spectrum.cache_clear()
    z = np.arange(1000, dtype=complex)
    actual = p4rx.matched_filter(z)
    expected = fftconvolve(z, p4rx.RRC_TAPS[::-1])/np.dot(p4rx.RRC_TAPS,p4rx.RRC_TAPS)
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
    assert p4rx._filter_spectrum.cache_info().currsize == 0
