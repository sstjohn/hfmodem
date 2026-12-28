# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Scoped waves preserve canonical callbacks, cancellation and every snapshot."""
import ctypes as ct
import threading
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import p4componentnative as native, p4decode
from hfmodem.tests.native import p4long
from hfmodem.tests.shrike.test_p4_turbo_native_1216 import fields, same


def backend():
    p4long()
    assert native.backend is not None and native.backend.scope_entry is not None
    return native.backend


@pytest.mark.parametrize('threads', [1, 2, 4])
def test_six_scoped_streams_keep_all_iterations_and_caller_callbacks(threads):
    implementation = backend()
    args = [fields(n) for n in (1, 7, 37, 280, 704, 1408)]
    expected = [list(p4decode._turbo_iterations(*a)) for a in args]
    streams = [p4decode.turbo_iterations(*a) for a in args]
    outputs = [[] for _ in args]
    owner = threading.get_ident()
    events = []

    def admit(index):
        assert threading.get_ident() == owner
        events.append(('optional', index))
        return True

    def run():
        for index, stream in enumerate(streams):
            def consume(result):
                assert threading.get_ident() == owner
                events.append(('consume', index, len(outputs[index]) + 1))
                outputs[index].append(result)
                return True
            p4decode.drive(stream, lambda: threading.get_ident() == owner, consume)
        return 'finished'

    assert implementation.scoped(streams, run, threads=threads, admit=admit) == (True, 'finished')
    for actual, reference in zip(outputs, expected):
        same(actual, reference)
    assert [e for e in events if e[0] == 'consume'] == [
        ('consume', index, iteration) for index in range(6) for iteration in range(1, 9)]
    assert not any(hasattr(stream, '_batch') for stream in streams)


def test_pause_discards_only_unconsumed_prefetch_and_resumes_exactly():
    implementation = backend()
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (352, 704)]
    outputs = [[], []]
    now = [0]
    optional = []

    def run():
        for index, stream in enumerate(streams):
            def consume(result):
                outputs[index].append(result)
                now[0] += 1
                return True
            p4decode.drive(stream, lambda: now[0] < 2, consume)

    implementation.scoped(streams, run, threads=2,
                          admit=lambda index: optional.append((index, now[0])) is None)
    assert [stream.completed for stream in streams] == [2, 0]
    assert optional == [(1, 0), (1, 1)]
    np.testing.assert_array_equal(streams[1].prior, np.zeros(704))
    for index, stream in enumerate(streams):
        p4decode.drive(stream, lambda: True, lambda result: outputs[index].append(result) is None)
        same(outputs[index], list(p4decode._turbo_iterations(*fields((352, 704)[index]))))


def test_rejected_admission_starts_no_wave(monkeypatch):
    implementation = backend()
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (37, 280)]
    monkeypatch.setattr(implementation, 'next_entry', lambda *args: pytest.fail('unadmitted wave'))
    def run():
        for stream in streams:
            p4decode.drive(stream, lambda: False, lambda result: pytest.fail('unadmitted result'))
    implementation.scoped(streams, run, admit=lambda index: pytest.fail('unadmitted optional work'))
    assert [stream.completed for stream in streams] == [0, 0]


def test_callback_exception_closes_scope_before_propagating():
    implementation = backend()
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (37, 280)]
    def consume(result):
        raise ValueError('caller CRC failed')
    with pytest.raises(ValueError, match='caller CRC failed'):
        implementation.scoped(streams, lambda: p4decode.drive(streams[0], lambda: True, consume))
    assert not any(hasattr(stream, '_batch') for stream in streams)
    assert implementation.scope_entry is not None
    implementation.scoped(streams, lambda: None)


def test_optional_callback_exception_joins_wave_without_consumption():
    implementation = backend()
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (37, 280)]
    def admit(index):
        raise ValueError('optional deadline failed')
    with pytest.raises(ValueError, match='optional deadline failed'):
        implementation.scoped(streams, lambda: p4decode.drive(streams[0], lambda: True,
            lambda result: pytest.fail('result after callback error')), admit=admit)
    assert [stream.completed for stream in streams] == [0, 0]
    assert not any(hasattr(stream, '_batch') for stream in streams)


def test_scoped_strided_fields_are_copied_before_ffi():
    implementation = backend()
    args = fields(74)
    args = tuple(a[::2] for a in args[:3]) + (np.arange(37)[::-1],)
    streams = [p4decode.turbo_iterations(*args) for _ in range(2)]
    outputs = [[], []]
    def run():
        for stream, output in zip(streams, outputs):
            p4decode.drive(stream, lambda: True, lambda result: output.append(result) is None)
    implementation.scoped(streams, run)
    expected = list(p4decode._turbo_iterations(*args))
    for output in outputs:
        same(output, expected)


def test_old_library_and_failed_scope_keep_individual_streams(monkeypatch):
    implementation = backend()
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (37, 280)]
    calls = []
    monkeypatch.setattr(implementation, 'scope_entry', lambda *args: -3)
    assert p4decode.scoped_streams(streams, lambda: calls.append(True) or 'fallback') == 'fallback'
    assert calls == [True] and implementation.scope_entry is None
    assert p4decode.scoped_streams(streams, lambda: 'old library') == 'old library'


@pytest.mark.parametrize('threads', [0, -1, 17, True, 1.5])
def test_invalid_thread_count_never_enters_ffi(threads):
    implementation = backend()
    with pytest.raises(ValueError, match='threads'):
        implementation.scoped([p4decode.turbo_iterations(*fields(37))], lambda: None, threads=threads)


def test_scoped_abi_rejects_requests_before_callback():
    implementation = backend()
    sys, c1, c2, order = fields(7)
    order = order.astype(np.uintp)
    prior = np.zeros(7)
    request = native._TurboRequest(7, sys.ctypes.data, c1.ctypes.data, c2.ctypes.data,
                                  order.ctypes.data, prior.ctypes.data, 8)
    callback = native._SCOPE(lambda pointer: pytest.fail('invalid request entered body'))
    for abi, count, threads, expected in ((9, 1, 2, -1), (1, 0, 2, -2), (1, 1, 0, -2)):
        assert implementation.scope_entry(abi, ct.pointer(request), count, threads, callback) == expected
    overflow = ct.cast(ct.c_void_p(ct.c_size_t(-8).value), ct.POINTER(native._TurboRequest))
    assert implementation.scope_entry(1, overflow, 1, 2, callback) == -2
    order[:] = 0
    assert implementation.scope_entry(1, ct.pointer(request), 1, 2, callback) == -2
    order[:] = np.arange(7)
    sys[0] = np.nan
    assert implementation.scope_entry(1, ct.pointer(request), 1, 2, callback) == -4


@pytest.mark.parametrize('threads', [2, 4])
def test_deadline_candidates_use_scoped_native_work_and_keep_every_decision(monkeypatch, threads):
    from hfmodem.shrike import p4shortlevels as levels
    implementation = backend()
    random = np.random.default_rng(1216)
    ranked = [(width, random.normal(size=1056 * width)) for width in (2, 3)]
    original = levels._frame
    bits, results = [], []
    def frame(values, *args):
        bits.append(values.copy())
        return original(values, *args)
    monkeypatch.setattr(levels, '_frame', frame)
    monkeypatch.setattr(levels, '_candidate_pool', lambda: pytest.fail('global pool with a deadline'))
    for count in (1, threads):
        monkeypatch.setattr(p4decode, '_STREAM_THREADS', count)
        events = []
        decoder = levels.ShortDecode(ranked, costs={2: [], 3: []}, events=events, at=0,
                                     status_ok=lambda *args, **kwargs: True, now=lambda: 0.)
        with patch.object(implementation, 'scope_entry', wraps=implementation.scope_entry) as entry:
            assert decoder.decode(deadline=100.) is None
            assert entry.call_count == (count > 1)
        assert decoder.done
        results.append((bits[:], [{k: v for k, v in e.items() if k not in ('budget_ms', 'elapsed_ms')}
                                  for e in events]))
        bits.clear()
    assert results[0][1] == results[1][1]
    assert len(results[0][0]) == len(results[1][0]) == 16
    for a, b in zip(results[0][0], results[1][0]):
        np.testing.assert_array_equal(a, b)


def test_short_deadline_avoids_scope_creation_and_preserves_budget_event(monkeypatch):
    from hfmodem.shrike import p4shortlevels as levels
    implementation = backend()
    monkeypatch.setattr(implementation, 'scope_entry', lambda *args: pytest.fail('unaffordable scope'))
    random = np.random.default_rng(1216)
    ranked = [(width, random.normal(size=1056 * width)) for width in (2, 3)]
    events = []
    decoder = levels.ShortDecode(ranked, costs={2: [], 3: []}, events=events, at=0,
                                 status_ok=lambda *args, **kwargs: True, now=lambda: 0.)
    assert decoder.decode(deadline=.000001) is None
    assert decoder.deferred and not decoder.done
    assert len(events) == 1 and events[0]['reason'] == 'budget'
    assert not decoder.prepared


def test_optional_wave_budget_includes_each_job_on_its_worker(monkeypatch):
    from hfmodem.shrike import p4shortlevels as levels
    monkeypatch.setattr(p4decode, '_STREAM_THREADS', 2)
    assert levels._prefetch_budget([1] * 6, {1: [.001]}, 1) == pytest.approx(.0036)
    monkeypatch.setattr(p4decode, '_STREAM_THREADS', 4)
    assert levels._prefetch_budget([1] * 6, {1: [.001]}, 1) == pytest.approx(.0024)
    assert levels._prefetch_budget([1] * 6, {1: [.001]}, 2) == pytest.approx(.0012)


def test_recursive_optional_admission_never_reenters_native_state():
    implementation = backend()
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (37, 280)]
    def admit(index):
        p4decode.drive(streams[0], lambda: True, lambda result: True)
        return True
    with pytest.raises(ValueError, match='recursive P4 scoped iteration'):
        implementation.scoped(streams, lambda: p4decode.drive(streams[0], lambda: True,
            lambda result: pytest.fail('recursive result')), admit=admit)
    assert not any(hasattr(stream, '_batch') for stream in streams)


def test_credible_qam_streams_keep_deadline_order_and_ambiguity_checks(monkeypatch):
    from hfmodem.shrike import p4shortlevels as levels
    implementation = backend()
    ranked = [(width, np.ones(1056 * width)) for width in (2, 3)]
    results = []
    for count in (1, 4):
        monkeypatch.setattr(p4decode, '_STREAM_THREADS', count)
        events = []
        decoder = levels.QamShortDecode(ranked, costs={2: [], 3: []}, events=events, at=0,
                                        status_ok=lambda *args, **kwargs: True, now=lambda: 0.)
        with patch.object(implementation, 'scope_entry', wraps=implementation.scope_entry) as entry:
            assert decoder.decode(deadline=100.) is None
            assert entry.call_count == (count > 1)
        assert decoder.done
        assert len(events) == 16
        results.append([{k: v for k, v in e.items() if k not in ('budget_ms', 'elapsed_ms')}
                        for e in events])
    assert results[0] == results[1]


def test_cached_results_retain_the_complete_wave_cost():
    implementation = backend()
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (37, 704)]
    seconds = [[], []]
    def run():
        for index, stream in enumerate(streams):
            p4decode.drive(stream, lambda: True,
                           lambda result: seconds[index].append(stream.last_seconds) is None)
    implementation.scoped(streams, run, threads=2)
    assert len(seconds[0]) == len(seconds[1]) == 8
    assert seconds[0] == seconds[1]
    assert all(value > 0 for value in seconds[0])


def test_single_native_thread_never_enters_the_legacy_pool(monkeypatch):
    from hfmodem.shrike import p4shortlevels as levels
    backend()
    monkeypatch.setattr(p4decode, '_STREAM_THREADS', 1)
    monkeypatch.setattr(levels, '_WORKERS', 4)
    monkeypatch.setattr(levels, '_candidate_pool', lambda: pytest.fail('hidden legacy workers'))
    streams = [p4decode.turbo_iterations(*fields(n)) for n in (37, 280)]
    assert levels._parallel_iterations(streams) is streams
