# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Batching CS alignments preserves scalar bits, including numerical fallbacks."""
import numpy as np
import pytest

from hfmodem.shrike import p3_native, p3acquire, placement, rx, rxfront
from hfmodem.tests.native import dsp


@pytest.mark.parametrize('cs', range(6))
@pytest.mark.parametrize('symbols', [16, 19, None])
@pytest.mark.parametrize('backend', ['python', 'native'])
@pytest.mark.parametrize('hz,scale', [(0, 1.), (-50, 1.), (-50, 1e-6)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_control_rows_keep_scalar_bits_for_whole_and_cut_words(cs, symbols, backend, hz, scale, dtype):
    if backend == 'native':
        dsp()
    audio = np.r_[np.zeros(1920), placement.control_signal(cs), np.zeros(4800)]
    audio = p3acquire.compensate(audio, -hz) * scale
    if symbols is not None:
        audio[1920 + symbols * rxfront.SPS:] = 0
    audio = audio.astype(dtype)
    starts = np.arange(0, audio.size - 21 * rxfront.SPS, rxfront.SPS // 16)
    delay = rxfront.MATCHED_DELAY_N
    idx = np.unique((starts[:, None] + np.arange(21) * rxfront.SPS + delay).ravel())
    bank = rxfront._dense_baseband(p3_native.sampled(
        audio, rxfront.HDR_TONES, idx, backend=backend))
    expected = np.stack([rx.cs_bits(bank, int(st), delay) for st in starts])
    np.testing.assert_array_equal(rx.cs_bit_rows(bank, starts, delay), expected)
    coherent = np.array([rxfront._cs_coherence(bank, delay, int(st), cs)
                         for st in starts])
    np.testing.assert_allclose(rxfront._cs_coherences(bank, delay, starts.tolist(), cs),
                               coherent, atol=2e-15, rtol=2e-15)
    assert rx.cs_bit_rows(bank, np.array([], dtype=int), delay).shape == (0, 20)


@pytest.mark.parametrize('partial_reference', [False, True])
def test_only_uncertain_control_rows_use_the_python_reference(partial_reference):
    # Disjoint alignments: native and reference deliberately disagree at the
    # decision boundary in row 0 and far from it in row 1. Only row 0 may fall
    # back, exactly as the scalar reader does.
    starts = np.array([0, 21 * rxfront.SPS])
    n = 42 * rxfront.SPS
    values = {c: np.zeros(n, complex) for c in rxfront.HDR_TONES}
    reference = {c: v.copy() for c, v in values.items()}
    for c in rxfront.HDR_TONES:
        for start in starts:
            idx = start + np.arange(21) * rxfront.SPS
            values[c][idx] = reference[c][idx] = 1e-3
    c = rxfront.HDR_TONES[-1]
    idx = np.arange(21) * rxfront.SPS
    reference[c][idx] *= (-1.) ** np.arange(21) * (1 - 1e-12)
    values[c][idx] *= (-1.) ** np.arange(21) * (1 + 1e-12)
    reference[c][starts[1] + idx] *= (-1.) ** np.arange(21) * 2
    requested = []

    def reference_at(indices):
        requested.append(indices.copy())
        return {c: rxfront._SampledTone(indices, z[indices], n)
                for c, z in reference.items()}

    bank = p3_native._SampledBank(values, lambda: reference,
                                  reference_at if partial_reference else None)
    expected = np.stack([rx.cs_bits(bank, int(st), 0) for st in starts])
    np.testing.assert_array_equal(expected, np.zeros((2, 20), np.uint8))
    assert np.all(rx.cs_bits(reference, int(starts[1]), 0) == 1)
    np.testing.assert_array_equal(rx.cs_bit_rows(bank, starts, 0), expected)
    if partial_reference:
        assert len(requested) == 1
        np.testing.assert_array_equal(requested[0], idx)
