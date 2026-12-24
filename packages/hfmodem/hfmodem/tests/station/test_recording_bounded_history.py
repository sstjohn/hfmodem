# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import threading
from copy import deepcopy

import numpy as np

from hfmodem.core import recording
from hfmodem.tests.station.recording_support import drained, flush, pcm


class WatchedHistory(list):
    def __init__(self, values, lock):
        super().__init__(values)
        self.lock = lock
        self.visited = 0

    def __deepcopy__(self, memo):
        return [deepcopy(value, memo) for value in self]

    def __iter__(self):
        assert threading.get_ident() not in self.lock.threads
        for value in super().__iter__():
            self.visited += 1
            yield value


def test_block_work_does_not_visit_short_or_long_history(sessions, monkeypatch):
    work = []
    for size in (10, 100000):
        rec, _ = sessions('off', attached_children=False)
        lane = rec.stream('rx', rate=48000, clock='card')
        lane._gaps = WatchedHistory(([4 * i, 4 * i + 1] for i in range(size)), rec._input_lock)
        rec.index['segments'] = WatchedHistory(({'samples': i} for i in range(size)), rec._input_lock)
        rec.contacts.update({str(i): {'done': True} for i in range(size)})
        copied = []
        monkeypatch.setattr(recording, 'deepcopy', lambda value: (copied.append(1), deepcopy(value))[1])
        lane.position = lane.consumed = 4 * size
        lane.push(lane.position, np.zeros(128, np.float32))
        with rec._state_lock:
            rec._consume(lane, 4 * size, np.zeros(128, np.float32))
            rec._save()
        rec._make_room({lane: 128})
        rec._flush_writers()
        work.append((lane._gaps.visited, rec.index['segments'].visited, len(copied)))
        rec.contacts.clear()
        rec.index['segments'] = []
    assert work == [(0, 0, 0), (0, 0, 0)]


def test_checkpoints_and_reconciliation_copy_history_outside_admission_lock(sessions):
    rec, _ = sessions('everything', attached_children=False)
    lane = rec.stream('rx', rate=8, clock='card', queue_s=100)
    lane.push(0, pcm(0, 8))
    rec.begin('c1', {'card': 4})
    lane.push(8, pcm(8, 16))
    rec.end('c1', {'card': 12})
    lane.push(16, pcm(16, 64))
    flush(rec)
    with rec._state_lock:
        lane._gaps = WatchedHistory(lane.gaps, rec._input_lock)
        expected = lane.row['expected'] = WatchedHistory(lane.row['expected'], rec._input_lock)
        rec._save()
        rec._take_snapshot()
    flush(rec)
    assert expected.visited


def test_future_history_does_not_reconcile_a_finished_selection(sessions, monkeypatch):
    rec, _ = sessions('everything', attached_children=False)
    lane = rec.stream('rx', rate=8, clock='card', queue_s=100)
    lane.push(0, pcm(0, 80))
    rec.begin('c1', {'card': 40})
    rec.end('c1', {'card': 40})
    lane.push(80, pcm(80, 88))
    flush(rec)
    contact = rec.contacts['c1']
    assert contact['done']
    lane.push(100, pcm(100, 108))
    drained(rec, rec.directory)
    calls = []
    reconcile = rec._reconcile
    monkeypatch.setattr(rec, '_reconcile', lambda c: (calls.append(c), reconcile(c))[1])
    for first in range(110, 200, 10):
        lane.push(first, pcm(first, first + 8))
        flush(rec)
    assert not calls
    # A late storage failure inside the selection still changes availability.
    with rec._state_lock:
        rec._failure(lane, OSError('synthetic write failure'), 4, 8)
        rec._save()
    flush(rec)
    assert calls and [4, 8] in contact['refs']['rx']['gaps']


def test_failed_writes_read_only_the_last_coverage_record(sessions):
    from types import SimpleNamespace

    visits = []
    class Coverage(dict):
        visited = 0
        def values(self):
            history = self
            class View:
                def __iter__(self):
                    for value in dict.values(history):
                        history.visited += 1
                        yield value
                def __reversed__(self):
                    for value in reversed(dict.values(history)):
                        history.visited += 1
                        yield value
            return View()

    def fail(*args):
        raise OSError('synthetic segment failure')

    for size in (10, 100000):
        rec, _ = sessions('off', attached_children=False)
        lane = rec.stream('rx', rate=48000, clock='card')
        history = Coverage({i: {'actual': [4 * i, 4 * i + 2]} for i in range(size)})
        writer = SimpleNamespace(coverage=history, set_position=fail)
        rec._write(lane, writer, np.zeros(8, '<i2'), 4 * size)
        visits.append(history.visited)
    assert visits == [1, 1]


def test_snapshot_requests_do_not_destroy_the_prepared_history(sessions):
    rec, _ = sessions('off', attached_children=False)
    rec.contacts['metadata'] = {'done': True, 'decision': True}
    destroyed = []
    class Snapshot(dict):
        def __del__(self):
            destroyed.append(threading.get_ident())
    rec._prepared_snapshot = (rec._snapshot_generation, Snapshot(rec.index))
    for _ in range(100):
        rec._save()
    assert not destroyed
    rec._flush_index()
    assert destroyed == [threading.get_ident()]
    rec.contacts.clear()
