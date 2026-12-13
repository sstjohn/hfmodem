# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A dead session's journal bounds what readers serve, and only `recover`, under its lock, repairs it."""
import errno
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import zlib

import pytest

from hfhost import recordings
from hfmodem.core import wav
from hfmodem.tests.station.recording_support import TIMEOUT, bounded, flush, index, module, pcm, readable
from hfmodem.tests.station.test_recording_abandoned import _family, _hashes, _killed

HEADER = 44
OPEN = f'*-s{1000:020d}.wav'


def _open_segment(root):
    [segment] = root.rglob(OPEN)
    return segment


def _tail(root):
    return recordings.status(_family(root))['segments'][-1]


def test_samples_past_a_dead_writers_journal_are_not_served(tmp_path):
    root = _killed(tmp_path)
    with _open_segment(root).open('ab') as audio:
        audio.write(bytes(2 * 50))
    tail = _tail(root)
    assert (tail['actual'], tail['state']) == ([1000, 1700], 'partial')
    assert len(wav.read(_family(root))) == 1700


def test_a_run_that_fails_its_crc_ends_what_is_served(tmp_path):
    root = _killed(tmp_path)
    segment = _open_segment(root)
    journal = wav.journal_path(segment)
    data = bytes(2 * 50)
    with segment.open('ab') as audio:
        at = audio.tell()
        audio.write(data)
    with journal.open('ab') as runs:
        runs.write(wav._EXTENT.pack(1700, 50, at, zlib.crc32(data) ^ 1))
    tail = _tail(root)
    assert (tail['actual'], tail['state']) == ([1000, 1700], 'partial')


def test_a_dead_segment_with_no_intact_run_stays_listed_as_partial(tmp_path):
    root = _killed(tmp_path)
    with _open_segment(root).open('r+b') as audio:
        first = audio.read(HEADER + 1)[-1]
        audio.seek(HEADER)
        audio.write(bytes([first ^ 1]))
    tail = _tail(root)
    assert (tail['actual'], tail['samples'], tail['state']) == ([1000, 1000], 0, 'partial')
    assert recordings.status(_family(root))['state'] == 'pending'
    assert len(wav.read(_family(root))) == 1000


def test_a_journal_naming_samples_the_file_never_got_is_partial(tmp_path):
    root = _killed(tmp_path)
    segment = _open_segment(root)
    with wav.journal_path(segment).open('ab') as runs:
        runs.write(wav._EXTENT.pack(1700, 50, segment.stat().st_size, 0))
    tail = _tail(root)
    assert (tail['actual'], tail['state']) == ([1000, 1700], 'partial')


def test_a_whole_journal_serves_the_whole_file(tmp_path):
    root = _killed(tmp_path)
    assert _tail(root)['state'] == 'unsealed'


def test_a_dead_segment_is_crc_read_once(tmp_path, monkeypatch):
    root = _killed(tmp_path)
    recordings._verified.cache_clear()
    read, calls = recordings.extents, []
    monkeypatch.setattr(recordings, 'extents', lambda *args: calls.append(args) or read(*args))
    recordings.status(_family(root))
    assert len(calls) == 1
    recordings.status(_family(root))
    assert len(calls) == 1
    assert recordings._verified.cache_info().maxsize == 256


def test_a_live_writers_segment_is_served_whole(sessions):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=1000, clock='card')
    for first in range(1000, 1300, 100):
        lane.push(first, pcm(first, first + 100))
    flush(rec)
    [segment] = root.rglob('*.wav')
    # Samples flushed ahead of their journal record, as a drainer pass leaves them.
    with segment.open('ab') as audio:
        audio.write(bytes(2 * 50))
    with recordings.open_segment(segment) as stream:
        assert recordings.stream_info(stream) == (1000, 350) and not stream.partial
    bounded(rec.close)


def _unheld_journal(rec):
    """A live session whose open segment's journal is not yet locked: the window after `open('xb')`."""
    fcntl = pytest.importorskip('fcntl')
    [writer] = [lane.writer for lane in rec.lanes.values()]
    fcntl.flock(writer._journal, fcntl.LOCK_UN)
    return writer


@pytest.mark.parametrize('policy', ['off', 'everything'])
def test_recovery_beside_a_live_session_neither_probes_nor_repairs_its_journals(sessions, policy):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=1000, clock='card')
    for first in range(1000, 1300, 100):
        lane.push(first, pcm(first, first + 100))
    flush(rec)
    _unheld_journal(rec)
    [segment] = root.rglob('*.wav')
    inode = segment.stat().st_ino
    sessions(policy, directory=root, report=lambda message: None)
    assert segment.stat().st_ino == inode and not list(root.rglob('*.crashed.wav'))
    for first in range(1300, 1500, 100):
        lane.push(first, pcm(first, first + 100))
    flush(rec)
    assert lane.gaps == [] and rec.lanes['rx'].writer.error is None


def _recover(root, *args):
    return subprocess.run([sys.executable, '-m', 'hfmodem.core.recording', 'recover', str(root), *args],
                          capture_output=True, text=True, timeout=60)


def test_recover_refuses_a_directory_without_an_index(tmp_path):
    (tmp_path / 'run').mkdir()
    with pytest.raises(ValueError, match='recording.json'):
        module().recover(tmp_path / 'run')
    assert module().main(['recover', str(tmp_path / 'run')]) == 1


def test_recover_refuses_a_live_session(sessions):
    rec, root = sessions('everything', report=lambda message: None)
    flush(rec)
    before = _hashes(root)
    with pytest.raises(ValueError, match='live session'):
        module().recover(root)
    assert _hashes(root) == before


def _lockless_writer(tmp_path, *, runs=True):
    """A dead session's directory as a writer from before recording.lock would leave it while still writing.

    Without `runs`, as it is just after a rollover: a header, and a journal naming nothing yet.
    """
    root = _killed(tmp_path)
    (root / 'recording.lock').unlink()
    segment = _open_segment(root)
    if not runs:
        with segment.open('r+b') as audio:
            audio.truncate(HEADER)
        with wav.journal_path(segment).open('r+b') as journal:
            journal.truncate(wav._JOURNAL.size)
    journal = wav.journal_path(segment).open('rb')
    wav._hold(journal)
    return root, segment, journal


def test_a_load_leaves_a_lockless_writers_held_segment_alone(tmp_path):
    root, segment, journal = _lockless_writer(tmp_path)
    with journal:
        found = segment.read_bytes()
        module().load_recording_index(root, report=lambda message: None)
        assert segment.read_bytes() == found and not list(root.rglob('*.crashed.wav'))


def _left_live(root, segment, reopen):
    """A session reopening `root` beside the segment's live writer leaves it as found through its close."""
    found, inode, reports = segment.read_bytes(), segment.stat().st_ino, []
    rec = reopen(reports.append)
    try:
        flush(rec)
        [opened] = [d for d in index(root)['segments'] if d['source'].endswith(segment.name)]
    finally:
        bounded(rec.close)
    assert segment.exists() and segment.stat().st_ino == inode and segment.read_bytes() == found
    assert not segment.with_suffix('.flac').exists() and not list(root.rglob('*.crashed.wav'))
    assert not [message for message in reports if segment.stem in message]
    [closed] = [d for d in index(root)['segments'] if d['source'].endswith(segment.name)]
    assert [(row['state'], row.get('live')) for row in (opened, closed)] == [('unsealed', True)] * 2
    tail = recordings.status(root / index(root)['lanes']['rx']['source'])['segments'][-1]
    assert tail['state'] == 'unsealed' and tail['available']


@pytest.mark.parametrize('runs', [True, False], ids=['journaled', 'just-rolled-over'])
def test_a_reopen_leaves_a_lockless_writers_held_segment_alone(tmp_path, runs):
    root, segment, journal = _lockless_writer(tmp_path, runs=runs)
    with journal:
        _left_live(root, segment, lambda report: module().RecordingSession('everything', root, report=report))


def test_a_lock_left_by_a_reopen_still_leaves_a_lockless_writers_segment_alone(tmp_path):
    root, segment, journal = _lockless_writer(tmp_path)
    reopen = lambda report: module().RecordingSession('everything', root, report=report)
    with journal:
        _left_live(root, segment, reopen)
        assert (root / 'recording.lock').exists()
        _left_live(root, segment, reopen)
        found = segment.read_bytes()
        with pytest.raises(ValueError, match='journal'):
            module().recover(root)
        assert segment.read_bytes() == found and not list(root.rglob('*.crashed.wav'))


def test_a_session_refused_the_lock_leaves_the_live_sessions_segment_alone(sessions):
    live, root = sessions('everything', report=lambda message: None)
    lane = live.stream('rx', rate=1000, clock='card')
    for first in range(1000, 1300, 100):
        lane.push(first, pcm(first, first + 100))
    flush(live)
    [segment] = root.rglob('*.wav')
    _left_live(root, segment, lambda report: module().RecordingSession('everything', root, report=report))


def test_recover_outlasts_a_readers_probe(tmp_path):
    fcntl = pytest.importorskip('fcntl')
    root = _killed(tmp_path)
    reader = (root / 'recording.lock').open('rb')
    fcntl.flock(reader, fcntl.LOCK_SH)
    timer = threading.Timer(.05, reader.close)
    timer.start()
    try:
        module().recover(root, report=lambda message: None)
    finally:
        timer.join()
    assert 'recovered' in index(root)['exit']


def test_recover_says_when_the_volume_cannot_lock(tmp_path, monkeypatch):
    root = _killed(tmp_path)
    def unsupported(file):
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
    monkeypatch.setattr(wav, '_hold', unsupported)
    with pytest.raises(ValueError, match='cannot lock'):
        module().recover(root)


def test_recover_refuses_a_lockless_directory_whose_journal_is_held(tmp_path):
    root = _killed(tmp_path)
    (root / 'recording.lock').unlink()
    with _open_segment(root).with_suffix('.extents').open('rb') as journal:
        wav._hold(journal)
        with pytest.raises(ValueError, match='journal'):
            module().recover(root)
    assert not (root / 'recording.crashed.json').exists()


def test_recover_holds_the_lock_throughout(tmp_path, monkeypatch):
    root = _killed(tmp_path)
    recording, seen = module(), []
    load = recording.load_recording_index
    def loading(*args, **kwargs):
        seen.append(recordings._session_holds(root))
        with pytest.raises(ValueError, match='live session'):
            recording.recover(root)
        return load(*args, **kwargs)
    monkeypatch.setattr(recording, 'load_recording_index', loading)
    recording.recover(root, report=lambda message: None)
    assert seen == [True] and not recordings._session_holds(root)


def test_recover_repairs_a_killed_session_and_keeps_its_index_as_found(tmp_path):
    root = _killed(tmp_path)
    found = (root / 'recording.json').read_bytes()
    segment = _open_segment(root)
    result = _recover(root)
    assert result.returncode == 0, result.stderr
    assert 'header rewritten' in result.stdout
    assert (root / 'recording.crashed.json').read_bytes() == found
    assert segment.with_name(segment.stem + '.crashed.wav').is_file() and wav.sealed(segment)
    recovered = index(root)
    assert recovered['exit']['recovered']['reports'] == result.stdout.splitlines()
    [tail] = [d for d in recovered['segments'] if d['source'].endswith(segment.name)]
    assert (tail['samples'], tail['actual'], tail['state']) == (700, [1000, 1700], 'pending')
    status = recordings.status(_family(root))
    assert (status['available_samples'], status['expected_samples']) == (1700, 1700)
    assert len(wav.read(_family(root))) == 1700


def test_recover_keeps_an_exit_already_present(tmp_path):
    root = _killed(tmp_path)
    facts = index(root)
    facts['exit'] = {'signal': 'SIGTERM'}
    (root / 'recording.json').write_text(json.dumps(facts))
    module().recover(root, report=lambda message: None)
    assert index(root)['exit']['signal'] == 'SIGTERM' and 'recovered' in index(root)['exit']


def test_recover_publishes_storing_segments_in_an_arm_capture_root(tmp_path):
    root = tmp_path / 'arm'
    (root / 'witness').mkdir(parents=True)
    facts = {'lanes': {}, 'contacts': {}, 'segments': [],
             'exit': {'why': 'interpreter exit'}}
    for name, samples in (('rx', 300), ('submitted-tx', 200)):
        stem = 'stream-l' + name.encode().hex()
        source = root / (stem + '.wav')
        writer = wav.SegmentedWriter(source, rate=1000, sample_clock=True,
                                     started=1797106800, closed=lambda path: None)
        writer.set_position(0)
        writer.writeframes(bytes(2 * samples))
        writer.close()
        [segment] = writer.paths
        assert wav.journal_path(segment).is_file()
        lane = {'source': source.name, 'rate': 1000, 'closed': True}
        facts['lanes'][name] = lane
        (root / f'{stem}-o{0:020d}.lane').write_text(json.dumps(lane))
        facts['segments'].append({'source': segment.name, 'lane': name, 'state': 'storing',
                                  'rate': 1000, 'samples': samples, 'actual': [0, samples],
                                  'spans': [{'absolute': [0, samples], 'offset': 0}]})
    (root / 'recording.json').write_text(json.dumps(facts))

    recovered = module().recover(root, report=lambda message: None)

    assert index(root) == recovered
    assert recovered['exit']['why'] == 'interpreter exit'
    assert len(recovered['segments']) == 2
    for descriptor in recovered['segments']:
        samples = {'rx': 300, 'submitted-tx': 200}[descriptor['lane']]
        assert descriptor['state'] == 'pending'
        assert 'candidate_state' not in descriptor
        assert descriptor['samples'] == samples
        assert descriptor['actual'] == [0, samples]
        assert descriptor['spans'] == [{'absolute': descriptor['actual'], 'offset': 0}]
        assert wav.sealed(root / descriptor['source'])


UNSEALED = '''
import sys
from hfmodem.core import wav
from hfmodem.core.recording import RecordingSession
from hfmodem.tests.station.recording_support import flush, pcm
root = wav.Path(sys.argv[1])
rec = RecordingSession('everything', root, report=lambda message: None)
rx = rec.stream('rx', rate=1000, clock='card')
tx = rec.stream('submitted-tx', rate=1000, clock='dac')
rx.push(0, pcm(0, 1700))
tx.push(0, pcm(0, 1200))
flush(rec)
print('ready', flush=True)
sys.stdin.read()
'''


def _a40d(tmp_path):
    """As the external capture left it: a recorder from before journals, killed before its first seal
    with one drainer pass of samples in each file that no index snapshot covers."""
    if os.name == 'nt':
        pytest.skip('the session is killed with SIGKILL')
    root = tmp_path / 'capture-a40d027795cb481fa4e6f1c3ee1d4bb1'
    child = subprocess.Popen([sys.executable, '-c', UNSEALED, str(root)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert readable(child.stdout.fileno(), 60) and child.stdout.readline() == 'ready\n'
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait(TIMEOUT)
    (root / 'recording.lock').unlink()
    for journal in root.rglob('*.extents'):
        journal.unlink()
    for segment in root.rglob('*.wav'):
        with segment.open('ab') as audio:
            audio.write(bytes(2 * 100))
        size = segment.stat().st_size
        with segment.open('r+b') as audio:
            audio.seek(4)
            audio.write(struct.pack('<I', size - 8))
            audio.seek(40)
            audio.write(struct.pack('<I', size - HEADER))
    facts = index(root)
    assert facts['segments'] == [] and not any(lane.get('closed') for lane in facts['lanes'].values())
    return root


def test_recover_publishes_an_a40d_capture_as_one_inferred_segment_per_lane(tmp_path):
    root = _a40d(tmp_path)
    result = _recover(root)
    assert result.returncode == 0, result.stderr
    recovered = index(root)
    lanes = {d['lane']: d for d in recovered['segments']}
    assert sorted(lanes) == ['rx', 'submitted-tx']
    for name, samples in (('rx', 1800), ('submitted-tx', 1300)):
        d = lanes[name]
        assert (d['state'], d['samples'], d['actual'], d['coverage']) == ('pending', samples, [0, samples], 'inferred')
        assert d['spans'] == [{'absolute': [0, samples], 'offset': 0}]
    assert 'coverage inferred' in result.stdout


def test_a_reopened_session_keeps_the_last_exit_among_its_exits(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    (root / 'recording.json').write_text(json.dumps(
        {'policy': 'everything', 'lanes': {}, 'contacts': {}, 'segments': [],
         'exits': [{'signal': 'SIGHUP'}], 'exit': {'signal': 'SIGTERM'}}))
    rec = module().RecordingSession('everything', root, report=lambda message: None)
    flush(rec)
    bounded(rec.close)
    facts = index(root)
    assert 'exit' not in facts and facts['exits'] == [{'signal': 'SIGHUP'}, {'signal': 'SIGTERM'}]


def test_the_start_scan_lists_dead_unrecovered_captures_once(tmp_path, monkeypatch):
    from hfmodem.station import capture
    root = tmp_path / 'captures'
    dead = _a40d(root)
    for name, extra in (('capture-closed', {'closed': True}), ('capture-recovered', {})):
        (root / name).mkdir()
        facts = {'lanes': {'rx': {'source': 'x/receive.wav', **extra}}, 'segments': []}
        if name == 'capture-recovered':
            facts['exit'] = {'recovered': {'utc': '', 'reports': []}}
        (root / name / 'recording.json').write_text(json.dumps(facts))
    rec = module().RecordingSession('everything', root / 'capture-live', report=lambda message: None)
    rec.stream('rx', rate=1000, clock='card')
    flush(rec)
    for reader in (recordings, wav):
        monkeypatch.setattr(reader, 'extents', lambda *args: pytest.fail('the scan read a journal'))
    try:
        before = _hashes(root)
        assert capture.unsealed(root) == [
            f'capture {dead} ended unsealed; recover it with: python -m hfmodem.core.recording recover {dead}']
        assert capture.unsealed(root) == []
        assert _hashes(root) == before
    finally:
        bounded(rec.close)


def test_the_start_scan_skips_an_index_it_cannot_read(tmp_path):
    from hfmodem.station import capture
    root = tmp_path / 'captures'
    for name, text in (('list', '[]'), ('lanes', '{"lanes": [1]}'), ('lane', '{"lanes": {"rx": 3}}'),
                       ('torn', '{"lanes": {')):
        (root / f'capture-{name}').mkdir(parents=True)
        (root / f'capture-{name}' / 'recording.json').write_text(text)
    reports = capture.unsealed(root)
    assert sorted(reports) == sorted(
        f'capture {root / f"capture-{name}"}: recording.json unreadable; not checked'
        for name in ('list', 'lanes', 'lane', 'torn'))
