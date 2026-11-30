# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A barrier shows written PCM and the index without waiting on storage, and never splits a run."""
import json
import threading
import time
from pathlib import Path

import numpy as np

from hfmodem.core import wav
from hfmodem.tests.station.recording_support import TIMEOUT, bounded, drained, flush, index, pcm, shown as barrier

FS, BLOCK = 1000, 100
HEADER = 44


def _pcm_on_disk(path):
    return np.frombuffer(path.read_bytes()[HEADER:], '<i2')


def test_a_stalled_flac_job_never_holds_a_barrier(sessions, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    store = wav.store
    def stalled(path, **kwargs):
        entered.set()
        release.wait(TIMEOUT)
        return store(path, **kwargs)
    monkeypatch.setattr(wav, 'store', stalled)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    try:
        for first in range(0, FS + 3 * BLOCK, BLOCK):
            lane.push(first, pcm(first, first + BLOCK))
            if first + BLOCK == FS:
                # A pass that straddled sample FS would seal the first segment early and move the second's name.
                barrier(rec)
        assert entered.wait(TIMEOUT)
        done = threading.Event()
        asked = time.monotonic()
        rec.after_pending(done.set)
        assert done.wait(TIMEOUT)
        assert time.monotonic() - asked < .5
        [growing] = root.rglob(f'*-s{FS:020d}.wav')
        np.testing.assert_array_equal(_pcm_on_disk(growing), np.arange(FS, FS + 3 * BLOCK))
        assert index(root)['lanes']['rx']['position'] == FS + 3 * BLOCK
        assert growing.name in json.loads(lane.family.with_suffix('.json').read_text())['segments']
    finally:
        release.set()
    bounded(rec.close)


def test_barriers_never_split_a_pass_of_pcm_and_each_sees_its_pcm_written(sessions, monkeypatch):
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    entered, release = threading.Event(), threading.Event()
    consume, runs = rec._consume, []
    def held(lane, first, block):
        if not entered.is_set():
            entered.set()
            release.wait(TIMEOUT)
        runs.append((first, len(block)))
        return consume(lane, first, block)
    monkeypatch.setattr(rec, '_consume', held)
    seen = []
    def answered(stop):
        def check():
            [growing] = root.rglob('*.wav')
            seen.append((stop, len(_pcm_on_disk(growing)), index(root)['lanes']['rx']['position']))
        return check
    lane.push(0, pcm(0, BLOCK))
    rec.after_pending(answered(BLOCK))
    try:
        assert entered.wait(TIMEOUT)
        # The drainer is held inside the first block: everything below waits for one pass.
        for first in range(BLOCK, 10 * BLOCK, BLOCK):
            lane.push(first, pcm(first, first + BLOCK))
            rec.after_pending(answered(first + BLOCK))
    finally:
        release.set()
    flush(rec)
    assert runs == [(0, BLOCK), (BLOCK, 9 * BLOCK)]
    assert [stop for stop, _, _ in seen] == list(range(BLOCK, 11 * BLOCK, BLOCK))
    for stop, written, shown in seen:
        assert written >= stop and shown >= stop
    bounded(rec.close)
    assert lane.dropped == 0


def test_a_contact_that_finishes_at_close_publishes_its_stored_segments(sessions):
    """Closing finishes a contact still short of its post-roll; its published lane
    coverage must show the segments as stored, as the segment list does."""
    rec, root = sessions('contacts')
    lane = rec.stream('rx', rate=FS, clock='card')
    for first in range(0, 3 * FS, BLOCK):
        lane.push(first, pcm(first, first + BLOCK))
    rec.begin('K9ZZT-1', {'card': FS})
    rec.end('K9ZZT-1', {'card': 2 * FS})
    flush(rec)
    bounded(rec.close)
    final = index(root)
    stored = {row['source']: row['state'] for row in final['segments']}
    coverage = final['contacts']['K9ZZT-1']['lanes']['rx']['coverage']
    assert coverage and [row['state'] for row in coverage] == [stored[row['source']] for row in coverage]
    assert set(stored.values()) == {'finalized'}


def test_a_contact_that_finishes_at_close_publishes_segments_stored_past_the_queue_bound(sessions, monkeypatch):
    """More segments wait at close than storage queues at once; the ones left
    over are stored before the contact publishes, so its coverage agrees too."""
    entered, release = threading.Event(), threading.Event()
    store = wav.store
    def stalled(path, **kwargs):
        entered.set()
        release.wait(TIMEOUT)
        return store(path, **kwargs)
    monkeypatch.setattr(wav, 'store', stalled)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', BLOCK * 48000 // FS)
    rec, root = sessions('contacts')
    lane = rec.stream('rx', rate=FS, clock='card')
    try:
        rec.begin('K9ZZT-1', {'card': FS})
        for first in range(0, 3 * FS, BLOCK):
            lane.push(first, pcm(first, first + BLOCK))
            barrier(rec)
        rec.end('K9ZZT-1', {'card': 2 * FS})
        assert entered.wait(TIMEOUT)
        barrier(rec)
    finally:
        release.set()
    bounded(rec.close)
    final = index(root)
    stored = {row['source']: row['state'] for row in final['segments']}
    coverage = final['contacts']['K9ZZT-1']['lanes']['rx']['coverage']
    assert len(coverage) > 8
    assert [row['state'] for row in coverage] == [stored[row['source']] for row in coverage]
    assert set(stored.values()) == {'finalized'}


def test_segments_past_the_queue_bound_are_stored_once_storage_catches_up_before_close(sessions, monkeypatch):
    """A long session outruns slow storage; once storage catches up, every sealed
    segment is stored without waiting for close, so a crash loses none of them.
    Storage never queues more than its bound while it does, and stores in seal order."""
    entered, release = threading.Event(), threading.Event()
    store, order = wav.store, []
    def stalled(path, **kwargs):
        order.append(Path(path).stem)
        entered.set()
        release.wait(TIMEOUT)
        return store(path, **kwargs)
    monkeypatch.setattr(wav, 'store', stalled)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', BLOCK * 48000 // FS)
    rec, root = sessions('everything')
    queued, enqueue = [], rec._enqueue
    def counted(fn, **kwargs):
        enqueue(fn, **kwargs)
        queued.append(rec._queued_descriptors)
    rec._enqueue = counted
    lane = rec.stream('rx', rate=FS, clock='card')
    try:
        for first in range(0, 3 * FS, BLOCK):
            lane.push(first, pcm(first, first + BLOCK))
            barrier(rec)
        assert entered.wait(TIMEOUT)
    finally:
        release.set()
    states = drained(rec, root)
    assert len(states) > 8
    assert set(states) == {'finalized'}
    assert max(queued) == 8
    assert order == [Path(row['source']).stem for row in index(root)['segments']]


def test_a_contact_that_finishes_at_close_while_storage_lags_publishes_its_stored_segments(sessions, monkeypatch):
    """Storage is still behind when close begins; the segments it had not yet
    reached are stored, in seal order, before the closing contact freezes its coverage."""
    entered, first_released, second, release = (threading.Event() for _ in range(4))
    store, order = wav.store, []
    def held(path, **kwargs):
        order.append(Path(path).stem)
        if len(order) == 1:
            entered.set()
            first_released.wait()  # The test releases this hold in finally.
        elif len(order) == 2:
            second.set()
            release.wait()  # A slow host must not release the storage hold.
        return store(path, **kwargs)
    monkeypatch.setattr(wav, 'store', held)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', BLOCK * 48000 // FS)
    rec, root = sessions('contacts')
    lane = rec.stream('rx', rate=FS, clock='card')
    errors = []
    def close():
        try:
            rec.close()
        except BaseException as exc:
            errors.append(exc)
    closing = threading.Thread(target=close, daemon=True)
    try:
        rec.begin('K9ZZT-1', {'card': FS})
        # Half a segment stays open for close to seal behind the deferred ones.
        for first in range(0, 3 * FS + BLOCK // 2, BLOCK // 2):
            lane.push(first, pcm(first, first + BLOCK // 2))
            barrier(rec)
            if first + BLOCK // 2 == BLOCK:
                # Every later seal queues behind the held first store, not beside it.
                assert entered.wait(TIMEOUT)
        rec.end('K9ZZT-1', {'card': 2 * FS})
        barrier(rec)
        assert entered.wait(TIMEOUT)
        # The seals queued behind the first store admit up to the bound; the second holds the rest deferred.
        first_released.set()
        assert second.wait(TIMEOUT)
        with rec._state_lock:
            assert rec._deferred
        closing.start()
        deadline = time.monotonic() + TIMEOUT
        while not rec._closing and time.monotonic() < deadline:
            time.sleep(.01)
        assert rec._closing, 'close did not begin while storage was held'
    finally:
        first_released.set()
        release.set()
    closing.join(TIMEOUT)
    assert not closing.is_alive() and not errors, errors
    final = index(root)
    stored = {row['source']: row['state'] for row in final['segments']}
    coverage = final['contacts']['K9ZZT-1']['lanes']['rx']['coverage']
    assert len(coverage) > 8
    assert [row['state'] for row in coverage] == [stored[row['source']] for row in coverage]
    assert set(stored.values()) == {'finalized'}
    assert order == [Path(row['source']).stem for row in final['segments']]
