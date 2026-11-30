# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Portable signal references: 32 signed projections, L2 norm, peak and length.

SplitMix64 starts at SEED. Each sample consumes one word; bits 0..31 select
+1 (set) or -1 (clear) for the corresponding projection. Only integer operations
choose signs, identically to the native test helper; no RNG or libm is involved.
JSON's float encoder writes round-trip decimal literals.
"""
import json
import math
import os

import numpy as np

SEED = 0x6A09E667F3BCC909
# WHY: Measured cross-platform spread is <=5.5e-15 of L2 on the two CPUs sampled (Apple M-series, x86-64);
# 1e-9 leaves room for machines not yet seen (non-FMA, other BLAS/numpy builds) and stays ~1e4 below the smallest real change (1.1e-5).
RTOL = 1e-9


class Fingerprint(dict):
    """A JSON-serializable reference with tolerant equality in replay traces."""
    def __eq__(self, other):
        try:
            assert_fingerprint_values(self, other)
        except (AssertionError, KeyError, TypeError, ValueError):
            return False
        return True

    def __ne__(self, other):
        return not self == other


def fingerprint(samples):
    x = np.asarray(samples, dtype=np.float64).ravel()
    assert np.isfinite(x).all(), 'non-finite signal'
    # Unsigned array arithmetic is explicitly modulo 2**64.
    z = np.arange(1, x.size + 1, dtype=np.uint64)
    z *= np.uint64(0x9E3779B97F4A7C15)
    z += np.uint64(SEED)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    projections = [float(np.sum(x * (2 * ((z >> np.uint64(k)) & np.uint64(1)).astype(np.int8) - 1)))
                   for k in range(32)]
    return Fingerprint(length=int(x.size), projections=projections,
                       l2=float(np.sqrt(np.sum(x * x))),
                       peak=float(np.max(np.abs(x), initial=0)))


def assert_fingerprint_values(actual, reference, *, rtol=RTOL):
    """Check two fingerprints, scaling every numeric bound by current L2."""
    assert set(actual) == set(reference) == {'length', 'projections', 'l2', 'peak'}
    assert actual['length'] == reference['length'], 'sample count changed'
    assert len(actual['projections']) == len(reference['projections']) == 32
    assert math.isfinite(rtol) and 0 <= rtol < 1
    bound = rtol * actual['l2']
    if log := os.environ.get('HFMODEM_FLOAT_CALIBRATION'):
        # Calibration: the worst component deviation, in units of L2, whether or not it passes.
        pairs = list(zip(actual['projections'], reference['projections'])) + [
            (actual['l2'], reference['l2']), (actual['peak'], reference['peak'])]
        worst = max(abs(a - b) for a, b in pairs) / actual['l2'] if actual['l2'] else 0.0
        with open(log, 'a') as f:
            f.write(json.dumps(dict(test=os.environ.get('PYTEST_CURRENT_TEST', '?'), worst=worst)) + '\n')
    for name in ('projections', 'l2', 'peak'):
        a = actual[name] if name == 'projections' else [actual[name]]
        b = reference[name] if name == 'projections' else [reference[name]]
        for i, (got, want) in enumerate(zip(a, b)):
            assert math.isfinite(got) and math.isfinite(want), f'{name}/{i}: non-finite reference'
            assert abs(got - want) <= bound, f'{name}/{i}: {got!r} != {want!r} within {bound!r}'


def assert_fingerprint(samples, reference, *, rtol=RTOL):
    assert_fingerprint_values(fingerprint(samples), reference, rtol=rtol)


def assert_references(actual, expected):
    """Compare nested traces, with tolerance only at signal fingerprint nodes."""
    if isinstance(expected, dict):
        if set(expected) == {'length', 'projections', 'l2', 'peak'}:
            assert_fingerprint_values(actual, expected)
            return
        assert isinstance(actual, dict) and set(actual) == set(expected)
        for key in expected:
            assert_references(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected)
        for got, want in zip(actual, expected):
            assert_references(got, want)
    else:
        # JSON hashes distinguished true from 1 and 1 from 1.0. Preserve those
        # discrete types while allowing string/integer enums' JSON values.
        if isinstance(expected, bool):
            assert isinstance(actual, bool)
        elif isinstance(expected, int):
            assert isinstance(actual, int) and not isinstance(actual, bool)
        elif isinstance(expected, str):
            assert isinstance(actual, str)
        elif expected is None:
            assert actual is None
        elif isinstance(expected, float):
            assert isinstance(actual, float)
        assert actual == expected, (actual, expected)
