# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest

from hfmodem.shrike import comb


@pytest.mark.parametrize('kind', ['real', 'complex taps', 'complex'])
@pytest.mark.parametrize('n, stride, taps', [(1000, 16, 7), (1001, 16, 7), (97, 16, 7), (96, 16, 7), (50, 50, 1)])
def test_a_comb_correlates_as_its_direct_sum(n, stride, taps, kind):
    rng = np.random.default_rng(n)
    x, t = rng.standard_normal(n), rng.standard_normal(taps)
    if kind != 'real':
        t = t + 1j * rng.standard_normal(taps)
    if kind == 'complex':
        x = x + 1j * rng.standard_normal(n)
    valid = max(0, n - (taps - 1) * stride)
    direct = np.array([sum(t[k] * x[i + k * stride] for k in range(taps)) for i in range(valid)])
    got = comb.correlate(x, t, stride)
    assert got.shape == (valid,)
    np.testing.assert_allclose(got, direct, atol=1e-10)


def test_combs_share_one_input():
    x = np.random.default_rng(4).standard_normal(500)
    a, b = np.ones(3), np.array([1., -1.])
    first, second = comb.correlations(x, (a, b), 20)
    np.testing.assert_array_equal(first, comb.correlate(x, a, 20))
    np.testing.assert_array_equal(second, comb.correlate(x, b, 20))
