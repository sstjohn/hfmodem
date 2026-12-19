# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native log-MAP recurrence agrees with Python and fails back without state."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from hfmodem.shrike import p4componentnative, p4decode


def _fields(n=352):
    return np.random.default_rng(1216 + n).normal(size=(3, n))


def test_missing_library_uses_python(tmp_path, monkeypatch):
    missing = p4componentnative._load(tmp_path / 'absent.dylib')
    assert missing is None
    monkeypatch.setattr(p4componentnative, 'backend', missing)
    expected = p4decode.component_decode(*_fields())
    calls = []
    reference = p4decode._python_metrics

    def counted(*args):
        calls.append(1)
        return reference(*args)

    monkeypatch.setattr(p4decode, '_python_metrics', counted)
    actual = p4decode.component_decode(*_fields())
    assert calls == [1]
    np.testing.assert_array_equal(actual.posterior, expected.posterior)


def test_old_library_without_component_symbol_falls_back(tmp_path, monkeypatch):
    path = tmp_path / 'old.dylib'
    path.touch()
    monkeypatch.setattr(p4componentnative.ct, 'CDLL', lambda path: object())
    assert p4componentnative._load(path) is None


def test_failed_native_call_overwrites_partial_results(monkeypatch):
    monkeypatch.setattr(p4componentnative, 'backend', None)
    expected = p4decode.component_decode(*_fields())

    def fail(edges, metrics, interval):
        metrics[1:] = np.nan
        raise RuntimeError('injected failure')

    monkeypatch.setattr(p4componentnative, 'backend', fail)
    actual = p4decode.component_decode(*_fields())
    assert p4componentnative.backend is None
    np.testing.assert_array_equal(actual.posterior, expected.posterior)


@pytest.mark.parametrize('n', [1, 7, 280, 352, 704, 1056])
@pytest.mark.parametrize('interval', [1, 32])
def test_native_metrics_match_python(n, interval):
    native = p4componentnative.backend
    if native is None:
        pytest.skip('optional component library not built')
    edges = np.random.default_rng(n).normal(size=(n, 2, 8, 2))
    expected = np.empty((n + 1, 2, 8))
    expected[0] = -np.log(8.)
    actual = expected.copy()
    p4decode._python_metrics(edges, expected, interval)
    native(edges, actual, interval)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


def test_native_rejects_invalid_abi_buffers():
    native = p4componentnative.backend
    if native is None:
        pytest.skip('optional component library not built')
    assert native.entry(2, 0, None, 0, None, 0, 0) == -1
    assert native.entry(1, 1, None, 32, None, 32, 32) == -2
    memory = np.zeros(64)
    assert native.entry(1, 1, memory.ctypes.data, 32, memory.ctypes.data, 32, 32) == -2
    with pytest.raises(ValueError, match='buffers'):
        native(np.zeros((1, 2, 8, 2), dtype=np.float32), np.zeros((2, 2, 8)), 32)


def test_component_calls_are_independent_across_threads(monkeypatch):
    native = p4componentnative.backend
    if native is None:
        pytest.skip('optional component library not built')
    monkeypatch.setattr(p4componentnative, 'backend', None)
    expected = [p4decode.component_decode(*_fields(n)) for n in (280, 352)]
    monkeypatch.setattr(p4componentnative, 'backend', native)
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = list(pool.map(lambda n: p4decode.component_decode(*_fields(n)), (280, 352)))
    assert p4componentnative.backend is native
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a.posterior < 0, b.posterior < 0)
        np.testing.assert_allclose(a.posterior, b.posterior, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('n', [1, 7, 280, 352, 704, 1056])
@pytest.mark.parametrize('boundaries', [(None, None), (0, 0), (3, 6)])
@pytest.mark.parametrize('parity_output', [False, True])
def test_fused_component_matches_python(n, boundaries, parity_output):
    native = p4componentnative.backend
    if native is None or native.decode_entry is None:
        pytest.skip('optional fused component library not built')
    fields = _fields(n)
    initial, end = boundaries
    kwargs = dict(initial_state=initial, end_state=end, parity_output=parity_output)
    try:
        expected = p4decode._component_decode(*fields, **kwargs, native_metrics=False)
    except ValueError as error:
        assert native.decode(*fields, parity_output, initial, end) is None
        with pytest.raises(ValueError, match=str(error)):
            p4decode.component_decode(*fields, **kwargs)
    else:
        actual = native.decode(*fields, parity_output, initial, end)
        assert actual is not None
        for result, reference in zip(actual, (expected.posterior, expected.extrinsic,
                                             expected.parity_extrinsic)):
            if reference is not None:
                np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)
            else:
                assert result is None
        np.testing.assert_array_equal(actual[0] < 0, expected.posterior < 0)


def test_recurrence_only_library_remains_usable(monkeypatch):
    native = p4componentnative.backend
    if native is None:
        pytest.skip('optional component library not built')
    class OldLibrary:
        p4component_metrics_v1 = native.entry
    old = p4componentnative.NativeBackend(OldLibrary())
    old.self_test()
    assert old.decode_entry is None
    monkeypatch.setattr(p4componentnative, 'backend', old)
    actual = p4decode.component_decode(*_fields())
    expected = p4decode._component_decode(*_fields(), native_metrics=False)
    np.testing.assert_allclose(actual.posterior, expected.posterior, atol=1e-12, rtol=1e-12)
    assert p4componentnative.backend is old


def test_fused_failure_discards_output_and_uses_python(monkeypatch):
    expected = p4decode._component_decode(*_fields(), native_metrics=False)
    class Failed:
        def decode(self, *args):
            raise RuntimeError('injected fused failure')
    monkeypatch.setattr(p4componentnative, 'backend', Failed())
    actual = p4decode.component_decode(*_fields())
    np.testing.assert_array_equal(actual.posterior, expected.posterior)
    assert p4componentnative.backend is None


def test_fused_rejects_invalid_abi_and_aliased_buffers():
    native = p4componentnative.backend
    if native is None or native.decode_entry is None:
        pytest.skip('optional fused component library not built')
    entry = native.decode_entry
    assert entry(2, 0, None, None, None, -1, -1, 0, None, 0) == -1
    assert entry(1, 1, None, None, None, -1, -1, 0, None, 2) == -2
    memory = np.zeros(4)
    ptr = memory.ctypes.data
    assert entry(1, 1, ptr, ptr, ptr, -1, -1, 0, ptr, 2) == -2
    assert entry(1, 1, ptr, ptr, ptr, 8, -1, 0, ptr+16, 2) == -2
    assert entry(1, 1, ptr, ptr, ptr, -1, -1, 2, ptr+16, 2) == -2
    assert entry(1, 1 << 63, ptr, ptr, ptr, -1, -1, 0, ptr+16, 2) == -2


@pytest.mark.parametrize('magnitude', [1e7, 1e300])
@pytest.mark.parametrize('parity_output', [False, True])
def test_extreme_components_preserve_normalization_and_strided_inputs(magnitude, parity_output):
    native = p4componentnative.backend
    if native is None or native.decode_entry is None:
        pytest.skip('optional fused component library not built')
    fields = _fields(70)[:, ::2] * magnitude
    expected = p4decode._component_decode(*fields, native_metrics=False, parity_output=parity_output)
    actual = p4decode.component_decode(*fields, parity_output=parity_output)
    assert p4componentnative.backend is native
    np.testing.assert_array_equal(actual.posterior < 0, expected.posterior < 0)
    for name in ('posterior', 'extrinsic', 'parity_extrinsic'):
        if getattr(expected, name) is not None:
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('n', [2, 3, 15, 16, 17, 31, 32, 33, 65])
def test_vector_component_tails_and_zero_ties(n):
    native = p4componentnative.backend
    if native is None or native.decode_entry is None:
        pytest.skip('optional fused component library not built')
    fields = np.resize(np.array([0., -0., 1e-14, -1e-14, 700., -700.]), (3, n))
    expected = p4decode._component_decode(*fields, native_metrics=False)
    actual = p4decode.component_decode(*fields)
    np.testing.assert_allclose(actual.posterior, expected.posterior, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual.extrinsic, expected.extrinsic, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(actual.posterior < 0, expected.posterior < 0)


def test_native_float_arrays_do_not_repeat_python_finite_scans(monkeypatch):
    native = p4componentnative.backend
    if native is None or native.decode_entry is None:
        pytest.skip('optional fused component library not built')
    fields = _fields()
    expected = p4decode._component_decode(*fields, native_metrics=False)

    def forbidden(*args):
        raise AssertionError('repeated Python finite scan')

    monkeypatch.setattr(p4decode, '_llrs', forbidden)
    actual = p4decode.component_decode(*fields)
    np.testing.assert_array_equal(actual.posterior < 0, expected.posterior < 0)
    np.testing.assert_allclose(actual.posterior, expected.posterior, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('field', [0, 1, 2])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_native_input_rejection_preserves_python_validation(field, value):
    fields = _fields()
    fields[field, 17] = value
    with pytest.raises(ValueError, match='finite one-dimensional vector'):
        p4decode.component_decode(*fields)


@pytest.mark.parametrize('parity_output', [False, True])
def test_shared_likelihood_corrections_cover_signs_zero_and_extremes(parity_output):
    values = np.array([0., -0., 1e-14, -1e-14, .5, -.5, 32., -32., 1e6, -1e6])
    systematic = np.tile(values, 4)
    parity = np.roll(systematic, 3)
    prior = np.roll(systematic, 1) * .25
    expected = p4decode._component_decode(systematic, parity, prior,
                                        parity_output=parity_output, native_metrics=False)
    actual = p4decode.component_decode(systematic, parity, prior, parity_output=parity_output)
    np.testing.assert_array_equal(actual.posterior < 0, expected.posterior < 0)
    for name in ('posterior', 'extrinsic', 'parity_extrinsic'):
        if getattr(expected, name) is not None:
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name),
                                       rtol=1e-12, atol=1e-12)
