# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A killed session's unindexed segments read from their family as the samples on disk, left as found."""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading

import pytest

from hfhost import recordings
from hfmodem.core import wav
from hfmodem.tests.station.recording_support import TIMEOUT, bounded, flush, index, module, pcm, readable

SESSION = '''
import struct, sys, threading, time
from hfmodem.core import capture_identity as ci, wav
from hfmodem.core.recording import RecordingSession
from hfmodem.tests.station.recording_support import TIMEOUT, drained, flush, pcm
wav.SEGMENT_SAMPLES = 48000
root, when, policy = wav.Path(sys.argv[1]), *sys.argv[2:]
rec = RecordingSession('contacts' if policy == 'contacts' else 'everything', root, report=lambda message: None)
owner = None
if policy == 'owned':
    capture = ci.allocate({'capture': root / 'owned'}, {'modem': 'capture'})
    owner = ci.Recording.reserve(capture.claim('modem'), 'receive.wav', clock_id='card', continuous=True)
lane = rec.stream('rx', rate=1000, clock='card', ownership=owner)
if policy == 'contacts':
    rec.begin('c1', {'card': 0})
    rec.begin('c2', {'card': 0})
for first in range(0, 1000, 100):
    lane.push(first, pcm(first, first + 100))
flush(rec)
if when == 'unpublished':
    # From here nothing reaches readers: no index, no family sidecar, and no seal.
    for inbox in (rec._visible.put, rec._enqueue):
        held = threading.Event()
        inbox(lambda held=held: held.set() or threading.Event().wait())
        assert held.wait(TIMEOUT)
for first in range(1000, 1700, 100):
    lane.push(first, pcm(first, first + 100))
if when == 'published':
    flush(rec)
    drained(rec, root)
def journaled(journal):
    # A journal the writer has created but not yet given its header names nothing yet.
    try:
        return sum(run[1] for run in wav.extents(journal).runs)
    except struct.error:
        return 0
deadline = time.monotonic() + TIMEOUT
# Every pushed sample is in each open segment once its journal names it.
while not (journals := list(root.rglob('*-s%020d*.extents' % 1000))) or any(
        journaled(j) < 700 for j in journals):
    assert time.monotonic() < deadline, 'journal never reached the pushed samples'
    time.sleep(.01)
print('ready', flush=True)
sys.stdin.read()
'''


def _killed(tmp_path, when='published', policy='everything'):
    if os.name == 'nt':
        pytest.skip('the session is killed with SIGKILL')
    root = tmp_path / 'capture'
    child = subprocess.Popen([sys.executable, '-c', SESSION, str(root), when, policy],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert readable(child.stdout.fileno(), 60) and child.stdout.readline() == 'ready\n'
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait(TIMEOUT)
    return root


def _family(root, contact=None):
    facts = index(root)
    lanes = facts['lanes'] if contact is None else facts['contacts'][contact]['lanes']
    return root / lanes['rx']['source']


def _hashes(root):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file()}


def _bounds(family):
    return [bounds for bounds, _ in recordings.intervals(family)]


def _reads_whole(root, family):
    before = _hashes(root)
    assert _bounds(family) == [(0, 1000), (1000, 1700)]
    status = recordings.status(family)
    assert (status['available_samples'], status['expected_samples']) == (1700, 1700)
    assert status['segments'][-1]['state'] == 'unsealed' and status['state'] == 'pending'
    assert recordings.available(family)
    assert len(wav.read(family)) == 1700
    assert _hashes(root) == before
    assert not list(root.rglob('*.crashed.wav'))


@pytest.mark.parametrize('when', ['published', 'unpublished'])
def test_a_killed_sessions_open_segment_reads_from_its_family(tmp_path, when):
    root = _killed(tmp_path, when)
    family = _family(root)
    [open_segment] = root.rglob(f'*-s{1000:020d}.wav')
    assert open_segment.read_bytes()[40:44] == bytes(4)
    listed = {Path(entry['source']).name for entry in index(root)['lanes']['rx']['expected']}
    listed |= set(json.loads(family.with_suffix('.json').read_text())['segments'])
    assert (open_segment.name in listed) == (when == 'published')
    _reads_whole(root, family)


def test_each_killed_contacts_open_segment_reads_from_its_family(tmp_path):
    root = _killed(tmp_path, policy='contacts')
    for contact in ('c1', 'c2'):
        _reads_whole(root, _family(root, contact))


def test_a_killed_owned_lanes_staged_segment_reads_from_its_family(tmp_path):
    root = _killed(tmp_path, policy='owned')
    family = _family(root)
    assert family.name == 'receive.wav'
    _reads_whole(root, family)


def test_a_segment_killed_before_its_first_samples_adds_nothing(tmp_path):
    root = _killed(tmp_path)
    [open_segment] = root.rglob(f'*-s{1000:020d}.wav')
    # As a kill just after the segment opened leaves it: the header, no samples, and a journal of no runs.
    with open_segment.open('r+b') as audio:
        audio.truncate(44)
    with wav.journal_path(open_segment).open('r+b') as journal:
        journal.truncate(wav._JOURNAL.size)
    family = _family(root)
    assert _bounds(family) == [(0, 1000)]
    status = recordings.status(family)
    assert (status['state'], status['available_samples'], status['expected_samples']) == ('available', 1000, 1000)


def test_a_segment_both_staged_and_published_reads_once_by_its_published_name(tmp_path):
    root = _killed(tmp_path)
    [open_segment] = root.rglob(f'*-s{1000:020d}.wav')
    # A kill between publication's link and its unlink.
    os.link(open_segment, open_segment.with_name(f'.{open_segment.stem}.pending.wav'))
    spans = recordings.intervals(_family(root))
    assert [(bounds, path.name) for bounds, path in spans][1:] == [((1000, 1700), open_segment.name)]


def test_a_stored_segment_the_index_never_listed_reads_as_its_flac(tmp_path):
    root = _killed(tmp_path)
    facts = index(root)
    [stored] = [row for row in facts['segments'] if row['actual'] == [0, 1000]]
    assert stored['source'].endswith('.flac')
    facts['segments'].remove(stored)
    (root / 'recording.json').write_text(json.dumps(facts))
    rows = recordings._policy(_family(root))[3]
    assert [(row['actual'], row['state'], Path(row['source']).suffix) for row in rows] == [
        ([0, 1000], 'unindexed', '.flac'), ([1000, 1700], 'unsealed', '.wav')]


def test_a_kept_crashed_copy_is_not_a_segment(tmp_path):
    root = _killed(tmp_path)
    [open_segment] = root.rglob(f'*-s{1000:020d}.wav')
    shutil.copyfile(open_segment, open_segment.with_name(open_segment.stem + '.crashed.wav'))
    assert _bounds(_family(root)) == [(0, 1000), (1000, 1700)]


def test_a_lock_that_cannot_be_probed_counts_as_live(tmp_path, monkeypatch):
    fcntl = pytest.importorskip('fcntl')
    root = _killed(tmp_path)
    def unsupported(*args):
        raise OSError(errno.ENOTSUP, 'Operation not supported')
    monkeypatch.setattr(fcntl, 'flock', unsupported)
    assert _bounds(_family(root)) == [(0, 1000)]


def test_a_capture_older_than_its_lock_reads_as_dead(tmp_path):
    root = _killed(tmp_path)
    (root / 'recording.lock').unlink()
    assert _bounds(_family(root)) == [(0, 1000), (1000, 1700)]


def _live(sessions, monkeypatch):
    rec, root = sessions('everything', report=lambda message: None)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    lane = rec.stream('rx', rate=1000, clock='card')
    return rec, root, lane, root / lane.row['source']


def test_a_live_sessions_open_segment_stays_out_of_its_family(sessions, monkeypatch):
    rec, root, lane, family = _live(sessions, monkeypatch)
    end = 1500
    for first in range(0, end, 100):
        lane.push(first, pcm(first, first + 100))
    flush(rec)
    if not lane.writer._occupied:
        # The passes filled their last segment exactly; one more block opens the segment under test.
        lane.push(end, pcm(end, end + 100))
        end += 100
        flush(rec)
    # Where segments roll over depends on how drainer passes batched the pushes
    # (make_room); the family holds every sealed one and stops where the open one starts.
    open_from = end - lane.writer._occupied
    bounds = _bounds(family)
    assert 0 < open_from < end and bounds and bounds[0][0] == 0 and bounds[-1][1] == open_from
    assert all(left[1] == right[0] for left, right in zip(bounds, bounds[1:]))
    assert all(b - a <= 1000 for a, b in bounds)
    bounded(rec.close)


def test_a_reader_during_a_segment_open_costs_the_writer_nothing(sessions, monkeypatch):
    rec, root, lane, family = _live(sessions, monkeypatch)
    hold, probed = wav._hold, []
    def opening(file):
        # The writer has created this journal and not yet locked it: the window a journal probe would hit.
        if file.name.endswith('.extents'):
            probed.append(recordings._policy(family)[3])
        return hold(file)
    monkeypatch.setattr(wav, '_hold', opening)
    for first in range(0, 2500, 100):
        lane.push(first, pcm(first, first + 100))
        flush(rec)
    bounded(rec.close)
    assert len(probed) == 3 and not any(row['state'] == 'unsealed' for rows in probed for row in rows)
    rows = recordings._policy(family)[3]
    assert [(row['actual'], row['state'] == 'partial') for row in rows] == [
        ([0, 1000], False), ([1000, 2000], False), ([2000, 2500], False)]
    assert lane.gaps == []


def test_a_sealed_session_reads_as_before(sessions, monkeypatch):
    rec, root, lane, family = _live(sessions, monkeypatch)
    for first in range(0, 1500, 100):
        lane.push(first, pcm(first, first + 100))
    flush(rec)
    bounded(rec.close)
    rows = recordings._policy(family)[3]
    # make_room seals a segment early when one drainer pass would overflow it, so where
    # segments roll over depends on how the passes batched the pushes; none exceeds capacity.
    bounds = [row['actual'] for row in rows]
    assert bounds[0][0] == 0 and bounds[-1][1] == 1500
    assert len(bounds) >= 2 and all(b - a <= 1000 for a, b in bounds)
    assert all(left[1] == right[0] for left, right in zip(bounds, bounds[1:]))
    assert {'unsealed', 'unindexed'}.isdisjoint(row['state'] for row in rows)
    assert recordings.status(family)['available_samples'] == 1500


def test_a_readers_probe_never_fails_a_session_opening(tmp_path, monkeypatch):
    fcntl = pytest.importorskip('fcntl')
    root = tmp_path / 'run'
    root.mkdir()
    reader = (root / 'recording.lock').open('a+b')
    fcntl.flock(reader, fcntl.LOCK_SH)
    hold, refused = wav._hold, []
    def opening(file):
        try:
            return hold(file)
        except BlockingIOError:
            # The reader lets go as its probe would, an instant later.
            refused.append(file.name)
            fcntl.flock(reader, fcntl.LOCK_UN)
            raise
    monkeypatch.setattr(wav, '_hold', opening)
    rec = module().RecordingSession('everything', root, report=lambda message: None)
    try:
        assert refused and all(name.endswith('recording.lock') for name in refused)
        assert recordings._session_holds(root)
    finally:
        bounded(rec.close)
        reader.close()
    assert not recordings._session_holds(root)


def _reports():
    reports = []
    return reports, reports.append


def _records(rec, name='rx'):
    lane = rec.stream(name, rate=1000, clock='card')
    lane.push(0, pcm(0, 100))
    flush(rec)
    bounded(rec.close)
    assert lane.gaps == [] and lane.position == 100


def test_a_second_session_on_a_held_directory_reports_it_and_still_records(sessions):
    first, root = sessions('everything', report=lambda message: None)
    reports, report = _reports()
    _records(module().RecordingSession('everything', root, report=report))
    assert any('held by another live session' in message for message in reports)
    assert recordings._session_holds(root)


def test_a_closed_session_frees_its_directory_for_the_next(tmp_path):
    root = tmp_path / 'run'
    reports, report = _reports()
    for name in ('first', 'second'):
        rec = module().RecordingSession('everything', root, report=report)
        assert recordings._session_holds(root)
        # The second session recovers the first one's lane, so it records under another name.
        _records(rec, name)
        assert not recordings._session_holds(root)
    assert not any('lock' in message for message in reports)


@pytest.mark.parametrize('error', [errno.EACCES, errno.ENOSPC])
def test_a_directory_that_cannot_be_made_is_reported_as_before(tmp_path, monkeypatch, error):
    root = tmp_path / 'run'
    mkdir = Path.mkdir
    def refused(self, *args, **kwargs):
        if self == root:
            raise OSError(error, os.strerror(error), str(self))
        return mkdir(self, *args, **kwargs)
    monkeypatch.setattr(Path, 'mkdir', refused)
    reports, report = _reports()
    rec = module().RecordingSession('everything', root, report=report)
    flush(rec)
    bounded(rec.close)
    assert any(message.startswith('Recording index') for message in reports)


@pytest.mark.parametrize('error', [errno.EACCES, errno.ENOSPC])
def test_a_lock_that_cannot_be_created_is_reported_and_the_session_records(tmp_path, monkeypatch, error):
    opener = Path.open
    def refused(self, *args, **kwargs):
        if self.name == 'recording.lock':
            raise OSError(error, os.strerror(error), str(self))
        return opener(self, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', refused)
    reports, report = _reports()
    _records(module().RecordingSession('everything', tmp_path / 'run', report=report))
    assert any('Recording lock' in message and 'recording unlocked' in message for message in reports)


@pytest.mark.parametrize('error', [errno.ENOTSUP, errno.ENOSYS, errno.EINVAL, errno.ENOLCK])
def test_a_session_on_a_volume_without_locks_reports_it_and_records(tmp_path, monkeypatch, error):
    hold = wav._hold
    def unsupported(file):
        if file.name.endswith('recording.lock'):
            raise OSError(error, os.strerror(error))
        return hold(file)
    monkeypatch.setattr(wav, '_hold', unsupported)
    reports, report = _reports()
    _records(module().RecordingSession('everything', tmp_path / 'run', report=report))
    assert any('recording unlocked' in message for message in reports)


def test_an_off_session_takes_no_lock_until_its_directory_exists(tmp_path):
    root = tmp_path / 'off'
    rec = module().RecordingSession('off', root, report=lambda message: None)
    assert not root.exists()
    lane = rec.stream('rx', rate=1000, clock='card')
    lane.push(1000, pcm(1000, 1008))
    rec.begin('c1', {'card': 1000}, provisional=True, peer='')
    rec.end('c1', {'card': 1008})
    published = threading.Event()
    rec.after_pending(published.set)
    assert published.wait(TIMEOUT) and (root / 'recording.json').is_file()
    assert recordings._session_holds(root)
    bounded(rec.close)
    assert not recordings._session_holds(root)
