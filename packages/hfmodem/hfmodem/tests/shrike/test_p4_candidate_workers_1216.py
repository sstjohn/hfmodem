# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Candidate work preserves canonical CRC, iteration and admission behavior."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from hfmodem.shrike import p4shortlevels as levels
from hfmodem.shrike import p4componentnative


def test_field_cache_keys_width_and_exact_wire(monkeypatch):
    calls = []
    monkeypatch.setattr(levels.p4frame, 'decode_field',
                        lambda wire, **kwargs: calls.append((wire, kwargs)))
    bits = np.zeros(1056, dtype=np.uint8)
    cache = {}
    assert levels._frame(bits, 1, cache) is None
    bits[-1] = 1
    assert levels._frame(bits, 1, cache) is None
    assert len(calls) == 1
    bits[0] = 1
    assert levels._frame(bits, 1, cache) is None
    assert levels._frame(bits, 2, cache) is None
    assert len(calls) == 3


def test_failed_crc_reuse_keeps_all_iterations_and_stays_local(monkeypatch):
    calls = []
    monkeypatch.setattr(levels.p4frame, 'decode_field',
                        lambda wire, **kwargs: calls.append((wire, kwargs)))
    monkeypatch.setattr(levels.p4decode, 'turbo_iterations',
        lambda *args, **kwargs: iter(SimpleNamespace(bits=np.zeros(352, dtype=np.uint8))
                                    for _ in range(8)))
    for _ in range(2):
        events = []
        decoder = levels.ShortDecode([(1, np.ones(1056))], costs={1: []}, events=events,
                                     at=0, status_ok=lambda *args, **kwargs: True)
        assert decoder.decode() is None
        assert decoder.done
        assert [event['iterations'] for event in events] == list(range(1, 9))
        assert all(event['reason'] == 'CRC' for event in events)
    assert len(calls) == 2


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_parallel_streams_are_consumed_in_canonical_order(monkeypatch, workers):
    monkeypatch.setattr(levels, '_WORKERS', workers)
    monkeypatch.setattr(p4componentnative, 'backend', object())
    released = threading.Event()
    finished = []

    def decoder(index):
        if index == 0 and workers > 1:
            assert released.wait(5)
        if index == 1:
            released.set()
        for iteration in range(8):
            yield index, iteration
        finished.append(index)

    actual = levels._parallel_iterations([decoder(index) for index in range(3)])
    assert [list(decoder) for decoder in actual] == [
        [(index, iteration) for iteration in range(8)] for index in range(3)]
    assert sorted(finished) == [0, 1, 2]
    if workers > 1:
        assert finished.index(1) < finished.index(0)


def test_parallel_error_retains_prefix_and_joins_every_candidate(monkeypatch):
    monkeypatch.setattr(levels, '_WORKERS', 2)
    monkeypatch.setattr(p4componentnative, 'backend', object())
    finished = []

    def bad():
        yield 'prefix'
        raise RuntimeError('injected candidate failure')

    def good():
        yield 'other'
        finished.append(True)

    actual = levels._parallel_iterations([bad(), good()])
    assert finished == [True]
    assert next(actual[0]) == 'prefix'
    with pytest.raises(RuntimeError, match='injected candidate failure'):
        next(actual[0])
    assert list(actual[1]) == ['other']


@pytest.mark.parametrize('workers', [2, 4])
def test_real_candidates_keep_every_bit_crc_and_event_order(monkeypatch, workers):
    random = np.random.default_rng(1216)
    ranked = [(width, random.normal(size=1056 * width)) for width in (2, 3)]
    original = levels._frame
    bits = []

    def frame(values, *args):
        bits.append(values.copy())
        return original(values, *args)

    monkeypatch.setattr(levels, '_frame', frame)
    results = []
    for count in (1, workers):
        monkeypatch.setattr(levels, '_WORKERS', count)
        events = []
        costs = {2: [], 3: []}
        decoder = levels.ShortDecode(ranked, costs=costs, events=events, at=0,
                                     status_ok=lambda *args, **kwargs: True, now=lambda: 0.)
        assert decoder.decode() is None
        assert decoder.done
        canonical = [{k: v for k, v in event.items() if k not in ('budget_ms', 'elapsed_ms')}
                     for event in events]
        results.append((bits[:], canonical))
        bits.clear()
        if count > 1 and p4componentnative.backend is not None:
            assert all(value > 0 for values in costs.values() for value in values)
    assert results[0][1] == results[1][1]
    assert len(results[0][0]) == len(results[1][0]) == 16
    for actual, expected in zip(results[1][0], results[0][0]):
        np.testing.assert_array_equal(actual, expected)


def test_finite_deadline_never_starts_speculative_candidates(monkeypatch):
    def forbidden():
        raise AssertionError('deadline-bearing work entered the pool')

    monkeypatch.setattr(levels, '_candidate_pool', forbidden)
    monkeypatch.setattr(levels, '_WORKERS', 4)
    random = np.random.default_rng(1216)
    ranked = [(width, random.normal(size=1056 * width)) for width in (2, 3)]
    decoder = levels.ShortDecode(ranked, costs={2: [], 3: []}, events=[], at=0,
                                 status_ok=lambda *args, **kwargs: True, now=lambda: 0.)
    assert decoder.decode(deadline=100.) is None
    assert decoder.done
