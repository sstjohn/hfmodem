# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station admission separates native kernels from the offline P4 cache."""
import warnings

import numpy as np
import pytest

from hfmodem.core import native_capabilities
from hfmodem.shrike import p4c2generated, p4longdecode, p4longnative

SIZES = (4140, 8280, 12420, 16560, 20700)


@pytest.fixture
def cold_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))

    def forbidden(*args, **kwargs):
        pytest.fail('station admission attempted offline C2 construction')

    for name in ('compile_c', 'run_generator', 'generate'):
        monkeypatch.setattr(p4c2generated, name, forbidden)
    p4longnative._tables.cache_clear()
    p4longdecode._order.cache_clear()
    try:
        yield tmp_path
    finally:
        p4longnative._tables.cache_clear()
        p4longdecode._order.cache_clear()


def test_cold_cache_admits_real_native_kernels_once(cold_cache, monkeypatch):
    # Recheck the loader as well as the probe: a previously warmed backend must
    # not mask the same eager-table failure during first import.
    backend = p4longnative._load()
    assert backend is not None
    monkeypatch.setattr(p4longnative, 'backend', backend)
    p4longnative._tables.cache_clear()
    p4longdecode._order.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = native_capabilities.require_station()
    assert result['station_ready'] is True
    assert all(kernel['available'] for kernel in result['kernels'].values())
    assert result['p4_speed_ladder'] == {
        'cached': dict.fromkeys(SIZES, False), 'cold_sizes': list(SIZES), 'max_speedlevel': 5}
    assert len(caught) == 1
    message = str(caught[0].message)
    assert 'tops out at SL5' in message
    assert 'python -m hfmodem.shrike.p4c2generated' in message
    assert all(str(size) in message for size in SIZES)
    assert not list(cold_cache.iterdir())


@pytest.mark.parametrize('warm_sizes,max_level', [(SIZES, 10), (SIZES[:1], 6)])
def test_cache_report_and_warning_follow_available_sizes(
        cold_cache, monkeypatch, warm_sizes, max_level):
    checked = []

    def cached(size):
        checked.append(size)
        return size in warm_sizes

    monkeypatch.setattr(p4c2generated, 'cached', cached)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = native_capabilities.require_station()
    cold = [size for size in SIZES if size not in warm_sizes]
    assert result['station_ready'] is True
    assert result['p4_speed_ladder'] == {
        'cached': {size: size in warm_sizes for size in SIZES},
        'cold_sizes': cold, 'max_speedlevel': max_level}
    assert checked == list(SIZES)
    assert len(caught) == bool(cold)
    if cold:
        assert f'tops out at SL{max_level}' in str(caught[0].message)
        assert all(str(size) in str(caught[0].message) for size in cold)
    assert not list(cold_cache.iterdir())


def test_report_is_quiet_and_missing_kernels_still_block(cold_cache, monkeypatch):
    kernels = {'p4long': {'available': False, 'detail': 'DLL load failed'}}
    monkeypatch.setattr(native_capabilities, 'probe', lambda: kernels)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = native_capabilities.report()
        with pytest.raises(RuntimeError, match='all native kernels: p4long: DLL load failed'):
            native_capabilities.require_station()
    assert not result['station_ready']
    assert result['p4_speed_ladder']['cold_sizes'] == list(SIZES)
    assert not caught


def test_cold_cache_native_job_only_loads_member_orders(cold_cache):
    backend = p4longnative._load()
    assert backend is not None
    members = [p4longdecode.LongMember(
        g, np.random.default_rng(sl).normal(size=g.serialized_size))
        for sl in range(2, 6) for g in [p4longdecode.geometry(sl)]]
    expected = p4longdecode.LongSearch(members, iterations=1, policy='exhaustive')
    p4longdecode._python_advance(expected, None)
    actual = p4longdecode.LongSearch(members, iterations=1, policy='exhaustive')
    backend(actual, None)
    assert actual.outcomes == expected.outcomes
    assert (actual.tier, actual.done) == (expected.tier, expected.done)
    np.testing.assert_allclose(actual.priors, expected.priors, atol=2e-10, rtol=2e-10)
    orders = actual._native.arrays['orders']
    assert not np.any(orders[4:])
    assert not orders.flags.writeable
    for member in members:
        g = member.geometry
        np.testing.assert_array_equal(orders[g.speedlevel - 2, :g.systematic], g.order)
    with pytest.raises(ValueError, match='4140 is not cached'):
        p4longnative._tables((6,))
    assert not list(cold_cache.iterdir())
