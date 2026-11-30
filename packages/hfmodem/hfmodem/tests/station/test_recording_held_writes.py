# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A segment write held on a slow disk never holds storage, publication or a new lane."""
from copy import deepcopy
import errno
import io
import json
from pathlib import Path
import threading
import time
import wave

import pytest

from hfmodem.core import capture_identity as ci, wav
from hfmodem.tests.station.recording_support import TIMEOUT, bounded, flush, pcm

FS, BLOCK = 1000, 100
PROMPT = 1  # far under a held write, which lasts until the test lets it go


class _Disk:
    """The drainer's next segment write or open of one kind waits for `release`, then fails with `fail`."""

    def __init__(self, monkeypatch):
        self.kind = self.fail = None
        self.holding = False
        self.entered, self.release = threading.Event(), threading.Event()
        disk, opener = self, Path.open

        class File(io.FileIO):
            def write(self, data):
                disk._hold(Path(self.name).suffix + ' write')
                return super().write(data)

        def open_(path, mode='r', buffering=-1, *args, **kwargs):
            if 'x' in mode and path.suffix in ('.wav', '.extents'):
                disk._hold(path.suffix + ' open')
                raw = File(path, 'xb')
                return raw if buffering == 0 else io.BufferedWriter(raw)
            return opener(path, mode, buffering, *args, **kwargs)
        monkeypatch.setattr(Path, 'open', open_)

    def arm(self, kind, fail=None):
        self.kind, self.fail = kind, fail

    def _hold(self, kind):
        if kind != self.kind or threading.current_thread().name != 'recording-pcm':
            return
        self.kind, self.holding = None, True
        self.entered.set()
        self.release.wait(TIMEOUT)
        self.holding = False
        if self.fail is not None:
            raise self.fail


def _feed(rec, lane, start, stop):
    lane.push(start, pcm(start, stop))
    flush(rec)


# Each site: the write held, the PCM fed before arming it, and the block whose pass reaches it.
SITES = {
    'pass flush': ('.wav write', (0, BLOCK), (BLOCK, 2 * BLOCK)),
    'journal': ('.extents write', (0, BLOCK), (BLOCK, 2 * BLOCK)),
    # The block fills its segment exactly, so the seal flushing it runs mid-pass.
    'segment boundary': ('.wav write', (0, FS // 2), (FS // 2, FS)),
    'segment open': ('.wav open', None, (0, BLOCK)),
    # The same seal, held at its journal write.
    'seal journal': ('.extents write', (0, FS // 2), (FS // 2, FS)),
}


def _held(sessions, monkeypatch, site):
    kind, prime, block = SITES[site]
    disk = _Disk(monkeypatch)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    if prime:
        _feed(rec, lane, *prime)
    disk.arm(kind)
    lane.push(block[0], pcm(*block))
    assert disk.entered.wait(TIMEOUT)
    return disk, rec, root, lane, block[1]


def _proceeds(start):
    done = threading.Event()
    start(done.set)
    return done.wait(PROMPT)


@pytest.mark.parametrize('site', SITES)
def test_storage_and_publication_never_wait_on_a_held_write(sessions, monkeypatch, site):
    disk, rec, root, lane, end = _held(sessions, monkeypatch, site)
    try:
        assert _proceeds(lambda done: rec._enqueue(lambda: (rec._save(), done()))), 'storage waited on the write'
        assert _proceeds(rec._visible.put), 'publication waited on the write'
        assert disk.holding
    finally:
        disk.release.set()
    flush(rec)
    bounded(rec.close)
    assert lane.gaps == []
    assert sum(d['samples'] for d in json.loads((root / 'recording.json').read_text())['segments']) == end


@pytest.mark.parametrize('site', SITES)
def test_a_new_lane_never_waits_on_a_held_write(sessions, monkeypatch, site):
    disk, rec, root, lane, end = _held(sessions, monkeypatch, site)
    try:
        bounded(lambda: rec.stream('tx', rate=FS, clock='dac'), timeout=PROMPT)
        assert disk.holding
    finally:
        disk.release.set()
    flush(rec)
    bounded(rec.close)
    assert set(json.loads((root / 'recording.json').read_text())['lanes']) == {'rx', 'tx'}


def test_a_write_failing_while_snapshots_go_on_seals_its_segment_partial_and_trimmed(sessions, monkeypatch):
    disk = _Disk(monkeypatch)
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, lane, 0, BLOCK)
    disk.arm('.wav write', OSError(errno.EIO, 'synthetic write failure'))
    lane.push(BLOCK, pcm(BLOCK, 2 * BLOCK))
    assert disk.entered.wait(TIMEOUT)
    snapshots = []
    def snapshot():
        with rec._state_lock:
            snapshots.append(deepcopy(rec.index['lanes']['rx']['expected']))
    try:
        bounded(snapshot, timeout=PROMPT)
        assert disk.holding
    finally:
        disk.release.set()
    # Ahead of the write, the index may claim what is on its way to the file, whole.
    [[claimed]] = snapshots
    assert claimed['actual'] == [0, 2 * BLOCK] and [s['absolute'] for s in claimed['spans']] == [[0, 2 * BLOCK]]
    flush(rec)
    bounded(rec.close)
    [segment] = root.rglob(f'*-s{0:020d}.wav')
    with wave.open(str(segment)) as audio:
        assert audio.getnframes() == BLOCK
    [descriptor] = [d for d in json.loads((root / 'recording.json').read_text())['segments']
                    if d['source'].endswith(segment.name)]
    assert descriptor['state'] == 'partial' and descriptor['samples'] == BLOCK
    assert descriptor['actual'] == [0, BLOCK] and [s['absolute'] for s in descriptor['spans']] == [[0, BLOCK]]
    assert any(first <= 0 and 2 * BLOCK <= last for first, last in lane.gaps), lane.gaps


def test_storage_takes_a_handed_off_segment_only_once_its_descriptor_is_recorded(sessions, monkeypatch):
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything', report=lambda message: None)
    looking, seen = threading.Event(), []
    sealed, hand_off = rec._sealed, rec._hand_off

    def watched_sealed(path):
        looking.set()
        with rec._state_lock:
            seen.append(len(rec._seals[path]))
        sealed(path)

    def watched_hand_off(*args):
        looking.clear()
        hand_off(*args)
        # Storage is already reaching for the hand-off while the drainer goes on to record it.
        looking.wait(PROMPT)
    monkeypatch.setattr(rec, '_sealed', watched_sealed)
    monkeypatch.setattr(rec, '_hand_off', watched_hand_off)
    lane = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, lane, 0, 500)
    _feed(rec, lane, 500, 1000)   # sealed by a boundary mid-pass
    _feed(rec, lane, 1000, 1300)
    _feed(rec, lane, 1400, 1700)  # sealed by a hole
    _feed(rec, lane, 1700, 2500)  # sealed to make room, at the pass's start
    bounded(rec.close)            # sealed at close
    # Each handed-off segment carried its descriptor and contact when storage took it.
    assert seen == [5] * 4, seen


def test_a_lane_listed_during_a_contacts_pre_roll_leaves_the_contact_whole(sessions, monkeypatch):
    disk = _Disk(monkeypatch)
    reports = []
    rec, root = sessions('contacts', report=reports.append)
    rx = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, rx, 0, FS // 2)
    disk.arm('.wav open')
    rec.begin('c1', {'card': FS // 2})
    assert disk.entered.wait(TIMEOUT)
    try:
        bounded(lambda: rec.stream('tx', rate=FS, clock='dac'), timeout=PROMPT)
        assert disk.holding
    finally:
        disk.release.set()
    flush(rec)
    rec.end('c1', {'card': FS // 2})
    _feed(rec, rx, FS // 2, FS)
    bounded(rec.close)
    assert reports == []
    contact = json.loads((root / 'recording.json').read_text())['contacts']['c1']
    assert set(contact['lanes']) == {'rx'} and contact['lanes']['rx']['actual'][0] == 0


def test_a_lane_is_refused_once_close_has_begun(sessions, monkeypatch):
    disk = _Disk(monkeypatch)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, lane, 0, BLOCK)
    disk.arm('.wav write')
    lane.push(BLOCK, pcm(BLOCK, 2 * BLOCK))
    assert disk.entered.wait(TIMEOUT)
    closing = threading.Thread(target=rec.close, daemon=True)
    try:
        closing.start()
        deadline = time.monotonic() + TIMEOUT
        while not rec._closing:
            assert time.monotonic() < deadline, 'close did not begin'
            time.sleep(.001)
        refused, before = [], sorted(root.iterdir())
        def stream():
            try:
                rec.stream('tx', rate=FS, clock='dac')
            except ValueError as exc:
                refused.append(exc)
        bounded(stream, timeout=PROMPT)
        assert refused and disk.holding
        assert sorted(root.iterdir()) == before
    finally:
        disk.release.set()
    closing.join(TIMEOUT)
    assert not closing.is_alive()
    assert set(json.loads((root / 'recording.json').read_text())['lanes']) == {'rx'}


def test_a_lane_whose_close_begins_while_it_makes_its_files_is_refused_and_leaves_none(sessions, monkeypatch):
    rec, root = sessions('everything')
    before = sorted(root.rglob('*'))
    writer, made, closing = rec._writer, [], threading.Thread(target=rec.close, daemon=True)
    def racing(lane, path, contact=None):
        assert list(lane.family.parent.glob('*.lane'))
        made.append(lane)
        closing.start()
        deadline = time.monotonic() + TIMEOUT
        while not rec._closing:
            assert time.monotonic() < deadline, 'close did not begin'
            time.sleep(.001)
        return writer(lane, path, contact)
    monkeypatch.setattr(rec, '_writer', racing)
    with pytest.raises(ValueError, match='Recording session is closing'):
        rec.stream('rx', rate=FS, clock='card')
    closing.join(TIMEOUT)
    assert not closing.is_alive()
    [lane] = made
    assert 'rx' not in rec.lanes and 'rx' not in json.loads((root / 'recording.json').read_text())['lanes']
    assert not lane.family.parent.exists()
    assert sorted(root.rglob('*')) == sorted({*before, root / 'recording.json'})


@pytest.mark.parametrize('owned', [False, True], ids=['unowned', 'owned'])
def test_of_two_lanes_named_alike_one_is_listed_whole_and_the_other_makes_nothing(sessions, monkeypatch, owned):
    reports = []
    rec, root = sessions('everything', report=reports.append)
    owner = None
    if owned:
        # Both calls share one owner, so both would make the same origin marker.
        capture = ci.allocate({'capture': root / 'owned'}, {'modem': 'capture'})
        owner = ci.Recording.reserve(capture.claim('modem'), 'receive.wav', clock_id='card', continuous=True)
    outcomes = []
    def stream():
        try:
            outcomes.append(rec.stream('rx', rate=FS, clock='card', ownership=owner))
        except ValueError as exc:
            outcomes.append(exc)
    writer, raced = rec._writer, []
    def racing(lane, path, contact=None):
        if not raced:
            raced.append(True)  # the other stream starts while this one makes its files
            stream()
        return writer(lane, path, contact)
    monkeypatch.setattr(rec, '_writer', racing)
    stream()
    [lane] = [o for o in outcomes if not isinstance(o, Exception)]
    [refused] = [o for o in outcomes if isinstance(o, Exception)]
    assert str(refused) == 'Duplicate recording lane rx'
    assert rec.lanes['rx'] is lane and not lane.disabled and reports == []
    assert list(lane.family.parent.glob(lane.family.stem + '-o*.lane'))
    assert len(list(root.rglob('*.lane'))) == 1
    # Unowned, the lane's own directory; owned, the capture's.
    assert len([p for p in root.iterdir() if p.is_dir()]) == 1
