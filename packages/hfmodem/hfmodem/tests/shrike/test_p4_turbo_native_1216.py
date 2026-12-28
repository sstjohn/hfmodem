# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Whole-stream arithmetic and iteration-boundary admission."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import p4componentnative as native, p4decode
from hfmodem.tests.native import p4long


def fields(n=352):
    random = np.random.default_rng(n)
    return (*random.normal(size=(3, n)), random.permutation(n))


def backend():
    p4long()
    result = native.backend
    assert result is not None and result.turbo_entry is not None
    return result


def same(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a.bits, b.bits)
        np.testing.assert_allclose(a.posterior, b.posterior, rtol=1e-12, atol=1e-12)
        assert [(d.iteration, d.hard_changes) for d in a.diagnostics] == [
            (d.iteration, d.hard_changes) for d in b.diagnostics]
        np.testing.assert_allclose([(d.mean_abs_posterior, d.max_abs_extrinsic) for d in a.diagnostics],
                                  [(d.mean_abs_posterior, d.max_abs_extrinsic) for d in b.diagnostics],
                                  rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('n', [1, 7, 37, 280, 352, 704, 1056, 1408])
def test_native_stream_matches_every_reference_iteration(n):
    backend()
    args = fields(n)
    with patch.object(native, 'backend', None):
        expected = list(p4decode.turbo_iterations(*args))
    actual = []
    p4decode.drive(p4decode.turbo_iterations(*args), lambda: True,
                   lambda result: actual.append(result) is None)
    same(actual, expected)


def test_deadline_boundary_pause_and_resume_without_repeating_crc():
    implementation = backend()
    args = fields()
    stream = p4decode.turbo_iterations(*args)
    actual, calls = [], []
    now = [0]
    deadline = 2

    def admit():
        calls.append(('admit', now[0]))
        return now[0] < deadline

    def consume(result):
        calls.append(('crc', result.diagnostics[-1].iteration))
        now[0] += 1
        actual.append(result)
        return True

    with patch.object(implementation, 'turbo_entry', wraps=implementation.turbo_entry) as entry:
        p4decode.drive(stream, admit, consume)
        assert entry.call_count == 1
        assert stream.completed == 2
        assert calls == [('admit', 0), ('crc', 1), ('admit', 1), ('crc', 2), ('admit', 2)]
        deadline = 10
        p4decode.drive(stream, admit, consume)
        assert entry.call_count == 2
    same(actual, list(p4decode._turbo_iterations(*args)))
    with pytest.raises(StopIteration):
        next(stream)


def test_acceptance_stops_native_before_next_iteration():
    backend()
    stream = p4decode.turbo_iterations(*fields())
    actual = []
    p4decode.drive(stream, lambda: True, lambda result: actual.append(result) or False)
    assert stream.completed == len(actual) == 1
    remaining = list(stream)
    same(actual + remaining, list(p4decode._turbo_iterations(*fields())))


def test_callback_exception_propagates_without_disabling_backend():
    implementation = backend()
    def consume(result):
        raise ValueError('CRC callback error')
    with pytest.raises(ValueError, match='CRC callback error'):
        p4decode.drive(p4decode.turbo_iterations(*fields()), lambda: True, consume)
    assert native.backend is implementation and implementation.turbo_entry is not None


def test_failed_native_request_falls_back_without_repeating_admission(monkeypatch):
    implementation = backend()
    args = fields()
    expected = list(p4decode._turbo_iterations(*args))
    monkeypatch.setattr(implementation, 'turbo_entry', lambda *args: -3)
    admissions, actual = [], []
    p4decode.drive(p4decode.turbo_iterations(*args), lambda: admissions.append(1) is None,
                   lambda result: actual.append(result) is None)
    same(actual, expected)
    assert len(admissions) == 9
    assert implementation.turbo_entry is None


def test_old_library_and_unadmitted_invalid_input(monkeypatch):
    implementation = backend()
    monkeypatch.setattr(implementation, 'turbo_entry', None)
    actual = []
    p4decode.drive(p4decode.turbo_iterations(*fields()), lambda: True,
                   lambda result: actual.append(result) is None)
    same(actual, list(p4decode._turbo_iterations(*fields())))
    p4decode.drive(p4decode.turbo_iterations([], [], [], []), lambda: False,
                   lambda result: pytest.fail('unadmitted'))


def test_concurrent_streams_own_disjoint_workspaces():
    backend()
    def run(n):
        actual = []
        p4decode.drive(p4decode.turbo_iterations(*fields(n)), lambda: True,
                       lambda result: actual.append(result) is None)
        same(actual, list(p4decode._turbo_iterations(*fields(n))))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, (352, 704, 352, 1056)))


def test_turbo_abi_rejects_invalid_buffers_and_permutation():
    implementation = backend()
    sys, c1, c2, order = fields(7)
    order = order.astype(np.uintp)
    prior = np.zeros(7)
    callbacks = []
    callback = native._ITERATION(lambda *args: callbacks.append(args) or 0)
    args = [1, 7, sys.ctypes.data, c1.ctypes.data, c2.ctypes.data,
            order.ctypes.data, prior.ctypes.data, 8, 0, callback]
    for index, value, code in ((0, 9, -1), (1, 0, -2), (2, None, -2),
                               (6, sys.ctypes.data, -2), (8, 2, -2)):
        request = args.copy()
        request[index] = value
        assert implementation.turbo_entry(*request) == code
    order[:] = 0
    assert implementation.turbo_entry(*args) == -2
    order[:] = np.arange(7)
    sys[0] = np.nan
    assert implementation.turbo_entry(*args) == -4
    assert callbacks == []


def test_component_trace_keeps_each_intermediate_float_and_hard_bit():
    implementation = backend()
    args = fields(37)
    sys, c1, c2, order = args
    prior = np.zeros(37)
    first = None
    count = 0

    def trace(phase, posterior, extrinsic):
        nonlocal first, count
        inputs = (sys, c1, prior) if phase == 2 else (sys[order], c2, first[order])
        expected = p4decode._component_decode(*inputs, native_metrics=False)
        np.testing.assert_array_equal(posterior < 0, expected.posterior < 0)
        np.testing.assert_allclose(posterior, expected.posterior, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(extrinsic, expected.extrinsic, rtol=1e-12, atol=1e-12)
        if phase == 2:
            first = extrinsic.copy()
        count += 1
        return True

    def boundary(posterior, exchange):
        if posterior is not None:
            prior[:] = exchange
        return True

    implementation.turbo(args[:3], order, prior, 8, boundary, trace=trace)
    assert count == 16


def test_turbo_wrapper_validates_lengths_before_ffi(monkeypatch):
    implementation = backend()
    calls = []
    monkeypatch.setattr(implementation, 'turbo_entry', lambda *args: calls.append(args) or -2)
    args = fields(7)
    for fields_, order, prior in ((args[:3], args[3], np.zeros(6)),
                                  ((args[0][:-1], *args[1:3]), args[3], np.zeros(7)),
                                  (args[:3], np.arange(7, dtype=float), np.zeros(7))):
        with pytest.raises(ValueError, match='buffers'):
            implementation.turbo(fields_, order, prior, 8, lambda *args: True)
    assert calls == []


def test_failed_request_after_completed_prefix_resumes_without_duplicate_callbacks(monkeypatch):
    implementation = backend()
    entry = implementation.turbo_entry
    args = fields(37)
    expected = list(p4decode._turbo_iterations(*args))
    actual, admissions = [], []

    def fail(*request):
        prefix = list(request)
        prefix[7] = 2
        assert entry(*prefix) == 0
        assert request[-1](0, None, None)
        return -3

    monkeypatch.setattr(implementation, 'turbo_entry', fail)
    p4decode.drive(p4decode.turbo_iterations(*args), lambda: admissions.append(1) is None,
                   lambda result: actual.append(result) is None)
    same(actual, expected)
    assert len(admissions) == 9


def test_disabled_entry_after_admission_falls_back_without_losing_stream(monkeypatch):
    implementation = backend()
    args = fields(37)
    expected = list(p4decode._turbo_iterations(*args))
    actual, admissions = [], []

    def admit():
        admissions.append(1)
        monkeypatch.setattr(implementation, 'turbo_entry', None)
        return True

    p4decode.drive(p4decode.turbo_iterations(*args), admit,
                   lambda result: actual.append(result) is None)
    same(actual, expected)
    assert len(admissions) == 9
