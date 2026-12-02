# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Exact interval accounting and deterministic reconciliation work bounds."""
from copy import deepcopy
import random
import threading
from types import SimpleNamespace

import pytest

from hfmodem.tests.station.recording_support import module


class CountedSample(int):
    comparisons = 0

    def __lt__(self, other):
        type(self).comparisons += 1
        return int.__lt__(self, other)

    def __le__(self, other):
        type(self).comparisons += 1
        return int.__le__(self, other)

    def __gt__(self, other):
        type(self).comparisons += 1
        return int.__gt__(self, other)

    def __ge__(self, other):
        type(self).comparisons += 1
        return int.__ge__(self, other)


@pytest.fixture
def reconciliation():
    def make(spans, gaps=(), losses=(), *, start=0, stop=None, consumed=10000,
             origin=0, edge=0, end=None, selection=None, closing=False):
        recording = module()
        session = recording.RecordingSession.__new__(recording.RecordingSession)
        session._input_lock = threading.RLock()
        session._closing = closing
        writer = SimpleNamespace(coverage={
            'segment': {'spans': [{'absolute': list(span)} for span in spans]},
        })
        lane = SimpleNamespace(clock='card', rate=8, consumed=consumed,
                               origin=origin, writer=writer, gaps=[])
        for a, b in gaps:
            recording._gap(lane.gaps, a, b)
        session.lanes = {'rx': lane}
        ref = {'requested': [start, stop]}
        if selection is not None:
            ref['selection'] = list(selection)
        contact = {'refs': {'rx': ref}, 'writers': {}, 'losses': {'rx': []},
                   'row': {'positions': {'card': edge}, 'end_positions': {}}}
        if end is not None:
            contact['row']['end_positions']['card'] = end
        for a, b in losses:
            recording._gap(contact['losses']['rx'], a, b)
        return session, contact, ref
    return make


@pytest.mark.parametrize('layout', ['disjoint', 'overlapping', 'contact_losses'])
def test_reconcile_work_grows_linearly_per_block(reconciliation, layout, record_property):
    def work(size):
        spans = [(CountedSample(4 * i), CountedSample(4 * i + 2)) for i in range(size)]
        gaps = [(CountedSample(4 * i + 2), CountedSample(4 * i + 4)) for i in range(size)]
        expected = [0, 4 * size - 2]
        if layout == 'overlapping':
            spans = [(CountedSample(i), CountedSample(8 * size - i)) for i in range(size)]
            expected = [0, 8 * size]
        losses = []
        if layout == 'contact_losses':
            gaps, losses = gaps[::2], gaps[1::2]
        session, contact, ref = reconciliation(spans, gaps, losses, consumed=8 * size)
        CountedSample.comparisons = 0
        session._reconcile(contact)
        comparisons = CountedSample.comparisons
        assert ref['actual'] == expected
        assert len(ref['gaps']) == size
        return comparisons

    small, large = work(100), work(1600)
    record_property('comparisons_100', small)
    record_property('comparisons_1600', large)
    assert large <= 20 * small, (small, large)
    assert large <= 40 * 1600, large


def _reference_reconcile(self, contact):
    _gap = module()._gap
    for name, ref in contact['refs'].items():
        lane = self.lanes[name]
        start, stop = ref['requested']
        limit = lane.consumed if stop is None else stop
        edge = contact['row']['positions'][lane.clock]
        with self._input_lock:
            if lane.origin is not None:
                _gap(lane.gaps, edge, lane.origin)
            elif stop is not None and self._closing:
                _gap(lane.gaps, edge, stop)
            gaps = [list(g) for g in lane.gaps]
        for first, last in contact['losses'].get(name, ()):
            _gap(gaps, first, last)
        ref['gaps'] = [[max(a, start), min(b, limit)] for a, b in gaps if a < limit and b > start]
        writer = contact['writers'].get(name, lane.writer)
        spans = [span['absolute'] for coverage in (writer.coverage.values() if writer else ())
                 for span in coverage['spans']
                 if span['absolute'][0] < limit and span['absolute'][1] > start]
        if 'selection' in ref:
            first, last = ref['selection']
            spans = [[max(a, first), min(b, last)] for a, b in spans if a < last and b > first]
        available = []
        for first, last in spans:
            for a, b in gaps:
                if b <= first or a >= last:
                    continue
                if a > first:
                    available.append([first, a])
                first = max(first, b)
            if first < last:
                available.append([first, last])
        spans = available
        if spans:
            ref['actual'] = [max(start, min(a for a, _ in spans)),
                             min(limit, max(b for _, b in spans))]
        else:
            origin = max(start, lane.origin if lane.origin is not None else edge)
            if 'selection' in ref:
                origin = ref['selection'][0]
            anchor = min(origin, limit) if stop is not None else origin
            ref['actual'] = [anchor, anchor]
        ref['missing_pre_roll'] = ref['actual'][0] - start
        if stop is not None:
            end = contact['row']['end_positions'].get(lane.clock, limit - 5 * lane.rate)
            last = ref['actual'][1] if spans else end
            ref['missing_post_roll'] = max(0, stop - max(end, last))


@pytest.mark.parametrize('seed', range(20))
def test_reconcile_matches_original_random_intervals(reconciliation, seed):
    rng = random.Random(seed)
    for case in range(100):
        scale = (160, 5000)[case % 2]

        def intervals():
            return [(a := rng.randrange(-40, scale), a + rng.randrange(0, 60))
                    for _ in range(rng.randrange(40))]

        session, contact, ref = reconciliation(
            intervals(), intervals(), intervals(),
            start=rng.randrange(-20, scale), stop=rng.choice([None, rng.randrange(scale)]),
            consumed=rng.randrange(scale), origin=rng.choice([None, rng.randrange(scale)]),
            edge=rng.randrange(scale), end=rng.choice([None, rng.randrange(scale)]),
            selection=rng.choice([None, sorted([rng.randrange(scale), rng.randrange(scale)])]),
            closing=rng.choice([False, True]))
        writer = session.lanes['rx'].writer
        spans = writer.coverage['segment']['spans']
        cut = rng.randrange(len(spans) + 1)
        writer.coverage = {'first': {'spans': spans[:cut]}, 'second': {'spans': spans[cut:]}}
        if case % 3 == 0:
            contact['writers']['rx'] = writer
            session.lanes['rx'].writer = None
        elif case % 7 == 0:
            session.lanes['rx'].writer = None
        expected = deepcopy(ref)
        original_gaps = deepcopy(session.lanes['rx'].gaps)
        _reference_reconcile(session, {**contact, 'refs': {'rx': expected}})
        expected_gaps = session.lanes['rx'].gaps
        session.lanes['rx'].gaps = original_gaps
        coverage = deepcopy(writer.coverage)
        session._reconcile(contact)
        assert ref == expected, (seed, case)
        assert session.lanes['rx'].gaps == expected_gaps, (seed, case)
        assert writer.coverage == coverage


@pytest.mark.parametrize('spans,gaps,actual', [
    ([(0, 100)], [(0, 100)], [0, 0]),
    ([(0, 100)], [(0, 20), (80, 100)], [20, 80]),
    ([(0, 100), (10, 20), (5, 10)], [(15, 90)], [0, 100]),
    ([(90, 100), (0, 10)], [(10, 90)], [0, 100]),
    ([(0, 10), (30, 40)], [(5, 35)], [0, 40]),
    ([(10, 20), (30, 40)], [(0, 30)], [30, 40]),
    ([(0, 10), (20, 30)], [(10, 20)], [0, 30]),
    ([], [], [0, 0]),
])
def test_reconcile_interval_boundaries(reconciliation, spans, gaps, actual):
    session, contact, ref = reconciliation(spans, gaps)
    session._reconcile(contact)
    assert ref['actual'] == actual


def test_out_of_order_overlapping_losses_are_coalesced(reconciliation):
    session, contact, ref = reconciliation(
        [(0, 100)], [(70, 80), (10, 20), (15, 30), (20, 20)],
        [(25, 50), (5, 15), (75, 90), (50, 50)])
    session._reconcile(contact)
    assert session.lanes['rx'].gaps == [[10, 30], [70, 80]]
    assert ref['gaps'] == [[5, 50], [70, 90]]
    assert ref['actual'] == [0, 100]


def test_reconcile_revisits_changed_history(reconciliation):
    session, contact, ref = reconciliation([(0, 20), (30, 40)], consumed=40)
    lane = session.lanes['rx']
    for change in ('initial', 'extend', 'loss', 'failure', 'selection', 'close', 'truncate'):
        if change == 'extend':
            lane.writer.coverage['segment']['spans'][-1]['absolute'][1] = 60
            lane.consumed = 60
        elif change == 'loss':
            module()._gap(contact['losses']['rx'], 0, 35)
        elif change == 'failure':
            module()._gap(lane.gaps, 40, 60)
        elif change == 'selection':
            ref['selection'] = [36, 39]
        elif change == 'close':
            ref['requested'][1] = 80
            contact['row']['end_positions']['card'] = 45
            session._closing = True
        elif change == 'truncate':
            lane.writer.coverage.clear()
        expected = deepcopy(ref)
        _reference_reconcile(session, {**contact, 'refs': {'rx': expected}})
        session._reconcile(contact)
        assert ref == expected, change
