# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json

import numpy as np
import pytest

from hfmodem.tests.float_reference import (
    RTOL, SEED, assert_fingerprint, assert_fingerprint_values,
    assert_references, fingerprint,
)


def test_projection_stream_matches_scalar_splitmix64():
    state, mask = SEED, (1 << 64) - 1
    sums = [0.] * 32
    samples = [1., -2., 3., .25]
    for value in samples:
        state = (state + 0x9E3779B97F4A7C15) & mask
        word = state
        word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & mask
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & mask
        word ^= word >> 31
        for bit in range(32):
            sums[bit] += value if word & (1 << bit) else -value
    assert fingerprint(samples)['projections'] == sums


def test_roundtrip_trace_tolerates_rounding_and_rejects_changed_block():
    samples = np.arange(1000, dtype=float) / 1000
    reference = json.loads(json.dumps(fingerprint(samples)))
    assert_fingerprint(samples * (1 + 1e-15), reference)
    assert_references({'wave': fingerprint(samples * (1 + 1e-15)), 'bits': [0, 1]},
                      {'wave': reference, 'bits': [0, 1]})
    samples[480:528] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(samples, reference)


def test_norm_peak_length_and_finite_values_are_checked():
    reference = fingerprint([0., 1.])
    assert RTOL == 1e-9
    for field in ('l2', 'peak'):
        changed = dict(reference, **{field: reference[field] + 1e-5})
        with pytest.raises(AssertionError):
            assert_fingerprint_values(reference, changed)
    with pytest.raises(AssertionError):
        assert_fingerprint([0., 1., 0.], reference)
    with pytest.raises(AssertionError):
        fingerprint([float('nan')])
    assert_fingerprint([], fingerprint([]))


@pytest.mark.parametrize('actual,expected', [(True, 1), (1, True), (1., 1), (1, 1.)])
def test_trace_comparison_preserves_discrete_scalar_types(actual, expected):
    with pytest.raises(AssertionError):
        assert_references({'value': actual}, {'value': expected})
