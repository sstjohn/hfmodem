# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Segment journals: the files alone say which samples are audio, and which are intact."""
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import wave

import numpy as np
import pytest

from hfmodem.core import capture_identity as ci, wav
from hfmodem.tests.station.recording_support import TIMEOUT, bounded, flush, module, pcm, shown

FS, BLOCK = 1000, 100
HEADER = 44


def _feed(rec, lane, start, stop):
    for first in range(start, stop, BLOCK):
        lane.push(first, pcm(first, first + BLOCK))
    flush(rec)


def _record(sessions, owned=False):
    """A dropped block, then one within a second of it that the drainer fills with silence."""
    rec, root = sessions('everything', report=lambda message: None)
    owner = None
    if owned:
        capture = ci.allocate({'capture': root / 'owned'}, {'modem': 'capture'})
        owner = ci.Recording.reserve(capture.claim('modem'), 'receive.wav', clock_id='card', continuous=True)
    lane = rec.stream('rx', rate=FS, clock='card', ownership=owner)
    _feed(rec, lane, 1000, 1100)
    _feed(rec, lane, 1200, 1500)
    _feed(rec, lane, 1600, 2000)
    bounded(rec.close)
    assert lane.gaps == [[1100, 1200], [1500, 1600]]
    return root, lane


def _spans(loaded):
    return sorted([s['absolute'] for s in d['spans']] for d in loaded['segments'] if d.get('lane') == 'rx')


def test_a_filled_hole_stays_a_gap_without_the_index(sessions):
    root, lane = _record(sessions)
    (root / 'recording.json').unlink()
    reports = []
    loaded = module().load_recording_index(root, report=reports.append)
    assert loaded['lanes']['rx']['gaps'] == lane.gaps
    assert _spans(loaded) == [[[1000, 1100]], [[1200, 1500], [1600, 2000]]]
    assert not any('coverage' in d for d in loaded['segments'])
    assert reports == []


def test_a_recording_older_than_journals_loads_as_before(sessions):
    root, lane = _record(sessions)
    for journal in root.rglob('*.extents'):
        journal.unlink()
    loaded = module().load_recording_index(root, report=lambda message: None)
    assert loaded['lanes']['rx']['gaps'] == lane.gaps
    assert _spans(loaded) == [[[1000, 1100]], [[1200, 1500], [1600, 2000]]]
    assert not any('coverage' in d for d in loaded['segments'])
    (root / 'recording.json').unlink()
    reports = []
    loaded = module().load_recording_index(root, report=reports.append)
    assert loaded['lanes']['rx']['gaps'] == [[1100, 1200]]
    assert _spans(loaded) == [[[1000, 1100]], [[1200, 2000]]]
    assert [d.get('coverage') for d in loaded['segments']] == ['inferred', 'inferred']
    assert len(reports) == 2 and all('coverage inferred' in message for message in reports)


def test_the_journal_never_counts_fill_as_audio(sessions):
    root, _ = _record(sessions)
    runs = []
    for journal in sorted(root.rglob('*.extents')):
        rate, _, found, complete = wav.extents(journal, journal.with_suffix('.wav'))
        assert rate == FS and complete
        runs.append([])
        for first, count, offset in found:
            if runs[-1] and runs[-1][-1][1] == first:
                runs[-1][-1][1] += count
            else:
                runs[-1].append([first, first + count, offset])
    assert runs == [[[1000, 1100, 0]], [[1200, 1500, 0], [1600, 2000, 400]]]
    filled = sorted(root.rglob('*-s00000000000000001200.wav'))[0]
    _, audio = wav.read_pcm(filled)
    assert not np.frombuffer(audio, '<i2')[300:400].any()


def test_owned_segments_publish_their_journals(sessions):
    root, _ = _record(sessions, owned=True)
    owned = root / 'owned'
    segments = sorted(p for p in owned.rglob('*-s*.wav'))
    assert len(segments) == 2
    assert not list(owned.rglob('*.pending.*'))
    for segment in segments:
        journal = wav.journal_path(segment)
        assert ci.artifact_binding(journal)['status'] == 'bound'
        assert wav.extents(journal, segment).runs
    states = ci.load(owned).lifecycle()['artifact_states']
    assert list(states.values()).count('present') >= 2


def _filled(root):
    [segment] = root.rglob('*-s00000000000000001200.wav')
    return segment


def test_no_write_lands_in_the_header_until_seal(sessions, monkeypatch):
    writes = {}
    opener = Path.open

    class Watched(io.FileIO):
        def write(self, data):
            writes.setdefault(self.name, []).append((self.tell(), len(data)))
            return super().write(data)

    def watched(path, mode='r', buffering=-1, *args, **kwargs):
        if path.suffix == '.wav' and mode == 'xb':
            raw = Watched(path, mode)
            return raw if buffering == 0 else io.BufferedWriter(raw)
        return opener(path, mode, buffering, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', watched)
    _record(sessions)
    assert len(writes) == 2
    for name, made in writes.items():
        header = [write for write in made if write[0] < HEADER]
        assert header == [made[0], (0, HEADER)] and made[-1] == (0, HEADER), name


def test_a_rollover_opens_its_segment_with_one_write_of_header_and_samples(sessions, monkeypatch):
    writes = {}
    opener = Path.open

    class Watched(io.FileIO):
        def write(self, data):
            writes.setdefault(Path(self.name).name, []).append((self.tell(), len(data)))
            return super().write(data)

    def watched(path, mode='r', buffering=-1, *args, **kwargs):
        if path.suffix == '.wav' and mode == 'xb':
            raw = Watched(path, mode)
            return raw if buffering == 0 else io.BufferedWriter(raw, buffer_size=64)
        return opener(path, mode, buffering, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', watched)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    lane.push(0, pcm(0, 3 * FS // 2))
    flush(rec)
    [opened] = [made for name, made in writes.items() if name.endswith(f'-s{FS:020d}.wav')]
    assert opened == [(0, HEADER + FS)]
    bounded(rec.close)


def test_a_segment_reads_sealing_until_storage_writes_its_header(sessions, monkeypatch):
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    release = threading.Event()
    rec._enqueue(lambda: release.wait(TIMEOUT))
    try:
        lane.push(0, pcm(0, 3 * FS // 2))
        shown(rec)
        [handed] = root.rglob(f'*-s{0:020d}.wav')
        [descriptor] = [d for d in json.loads((root / 'recording.json').read_text())['segments']
                        if d['source'].endswith(handed.name)]
        assert descriptor['state'] == 'sealing' and descriptor['samples'] == FS
        assert handed.read_bytes()[40:44] == bytes(4)
        from hfhost.recordings import audio_info
        assert audio_info(handed) == (FS, FS)
    finally:
        release.set()
    flush(rec)
    [descriptor] = [d for d in json.loads((root / 'recording.json').read_text())['segments']
                    if d['source'].endswith(handed.name)]
    assert descriptor['state'] != 'sealing'
    with wave.open(str(handed)) as audio:
        assert audio.getnframes() == FS
    bounded(rec.close)


def test_a_contact_writes_its_pre_roll_in_one_write_per_unbroken_run(sessions, monkeypatch):
    writers = []
    opener = Path.open

    class Watched(io.FileIO):
        def write(self, data):
            writers.append(threading.current_thread().name)
            return super().write(data)

    def watched(path, mode='r', buffering=-1, *args, **kwargs):
        if path.suffix == '.wav' and mode == 'xb':
            raw = Watched(path, mode)
            return raw if buffering == 0 else io.BufferedWriter(raw, buffer_size=64)
        return opener(path, mode, buffering, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', watched)
    rec, root = sessions('contacts')
    lane = rec.stream('rx', rate=FS, clock='card')
    # A ring entry per pass, and a hole the contact must keep.
    for first in [*range(0, FS, BLOCK), *range(FS + BLOCK, FS + 5 * BLOCK, BLOCK)]:
        lane.push(first, pcm(first, first + BLOCK))
        flush(rec)
    writers.clear()
    rec.begin('c1', {'card': FS + 5 * BLOCK})
    shown(rec)
    assert writers.count('recording-pcm') == 2, writers
    rec.end('c1', {'card': FS + 5 * BLOCK})
    bounded(rec.close)
    ref = json.loads((root / 'recording.json').read_text())['contacts']['c1']['lanes']['rx']
    assert ref['actual'][0] == 0 and [FS, FS + BLOCK] in ref['gaps']



def _drainer_writes(monkeypatch, failing=None):
    """Thread names of segment-WAV writes; each entry in `failing` fails one drainer write with that error."""
    writers = []
    opener = Path.open

    class Watched(io.FileIO):
        def write(self, data):
            name = threading.current_thread().name
            if failing and name == 'recording-pcm':
                raise failing.pop()
            writers.append(name)
            return super().write(data)

    def watched(path, mode='r', buffering=-1, *args, **kwargs):
        if path.suffix == '.wav' and mode == 'xb':
            raw = Watched(path, mode)
            return raw if buffering == 0 else io.BufferedWriter(raw, buffer_size=64)
        return opener(path, mode, buffering, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', watched)
    return writers


def _hold_next_pass(rec, monkeypatch):
    """The drainer waits before its next take, so what is pushed meanwhile is one pass; set the result to run it."""
    entered, release, gate = threading.Event(), threading.Event(), [True]
    take = rec._pcm.take
    def gated(timeout):
        if gate:
            gate.clear()
            entered.set()
            release.wait(TIMEOUT)
        return take(timeout)
    monkeypatch.setattr(rec._pcm, 'take', gated)
    assert entered.wait(TIMEOUT)
    return release


def test_a_control_item_mid_pass_costs_the_drainer_no_write(sessions, monkeypatch):
    writers = _drainer_writes(monkeypatch)
    rec, root = sessions('everything')
    lanes = [rec.stream('rx', rate=FS, clock='card'), rec.stream('submitted-tx', rate=FS, clock='dac')]
    rec.begin('c1', {'card': 0, 'dac': 0})
    for lane in lanes:
        lane.push(0, pcm(0, BLOCK))
    flush(rec)
    release = _hold_next_pass(rec, monkeypatch)
    for lane in lanes:
        lane.push(BLOCK, pcm(BLOCK, 3 * BLOCK))
    rec.end('c1', {'card': 3 * BLOCK, 'dac': 3 * BLOCK})
    for lane in lanes:
        lane.push(3 * BLOCK, pcm(3 * BLOCK, 5 * BLOCK))
    writers.clear()
    release.set()
    shown(rec)
    # The end cuts both lanes' runs; each segment still takes one write.
    assert writers.count('recording-pcm') == 2, writers
    bounded(rec.close)


def test_a_failed_write_loses_its_segment_and_the_next_pass_records_afresh(sessions, monkeypatch):
    import errno
    failing = []
    _drainer_writes(monkeypatch, failing)
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    published = []
    publish = rec._publish
    def publishing(contact):
        published.append(json.loads(json.dumps(contact['row']['lanes']['rx'])))
        publish(contact)
    monkeypatch.setattr(rec, '_publish', publishing)
    rec.begin('c1', {'card': 0})
    rec.end('c1', {'card': 0})
    for first in range(0, 4900, 700):
        _feed(rec, lane, first, min(first + 700, 4900))
    failing.append(OSError(errno.EIO, 'synthetic write failure'))
    # Held, so both blocks are one pass: it carries the contact past its post-roll, so the
    # contact finishes in the pass whose write fails.
    release = _hold_next_pass(rec, monkeypatch)
    for first in (4900, 5000):
        lane.push(first, pcm(first, first + BLOCK))
    release.set()
    flush(rec)
    _feed(rec, lane, 5100, 5200)
    bounded(rec.close)
    assert not failing
    assert [0, 5100] in lane.gaps
    [ref] = published
    assert ref['gaps'] == [[0, 5000]]
    loaded = module().load_recording_index(root, report=lambda message: None)
    [failed] = [d for d in loaded['segments'] if d['source'].endswith(f'-s{0:020d}.wav')]
    assert all(last <= 4900 for _, last in (s['absolute'] for s in failed['spans']))
    [fresh] = [d for d in loaded['segments'] if d['source'].endswith(f'-s{5100:020d}.wav')]
    assert [s['absolute'] for s in fresh['spans']] == [[5100, 5200]]


@pytest.mark.parametrize('failure', ['once', 'lasting', 'torn'])
def test_a_small_failed_write_leaves_its_segment_sealed_at_the_samples_it_holds(sessions, monkeypatch, failure):
    import errno
    opener, failing = Path.open, []

    class Failing(io.FileIO):
        def write(self, data):
            if failing and threading.current_thread().name == 'recording-pcm':
                if failure == 'torn' and failing == [True]:
                    # A short write tearing a sample, then the disk fills.
                    failing.append(True)
                    return super().write(data[:len(data) // 2 + 1])
                if failure != 'lasting':
                    failing.clear()
                raise OSError(errno.ENOSPC if failure == 'torn' else errno.EIO, 'synthetic write failure')
            return super().write(data)

    def watched(path, mode='r', buffering=-1, *args, **kwargs):
        if path.suffix == '.wav' and mode == 'xb':
            raw = Failing(path, mode)
            return raw if buffering == 0 else io.BufferedWriter(raw)
        return opener(path, mode, buffering, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', watched)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, lane, 0, BLOCK)
    failing.append(True)
    _feed(rec, lane, BLOCK, 2 * BLOCK)
    bounded(rec.close)
    [segment] = root.rglob(f'*-s{0:020d}.wav')
    with wave.open(str(segment)) as audio:
        frames = audio.getnframes()
    assert frames == BLOCK and segment.stat().st_size == HEADER + 2 * BLOCK and wav.sealed(segment)
    [descriptor] = [d for d in json.loads((root / 'recording.json').read_text())['segments']
                    if d['source'].endswith(segment.name)]
    assert descriptor['state'] == 'partial' and descriptor['samples'] == frames
    # The failed segment is gapped whole, the samples that never reached the file included.
    assert any(first <= BLOCK and 2 * BLOCK <= last for first, last in lane.gaps), lane.gaps


def test_a_segment_is_listed_only_once_its_header_is_in_the_file(sessions, monkeypatch):
    sizes, listed = [], threading.Event()
    write_json = wav._write_json
    def listing(path, facts):
        if 'segments' in facts:
            sizes.extend((path.parent / name).stat().st_size for name in facts['segments'])
            listed.set()
        return write_json(path, facts)
    monkeypatch.setattr(wav, '_write_json', listing)
    flush_writers = module().RecordingSession._flush_writers
    def held(rec):
        # A listing published ahead of the pass's write would land here.
        listed.wait(.5)
        flush_writers(rec)
    monkeypatch.setattr(module().RecordingSession, '_flush_writers', held)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    lane.push(0, pcm(0, 10))
    shown(rec)
    assert listed.wait(TIMEOUT)
    assert sizes and min(sizes) >= HEADER, sizes
    bounded(rec.close)



def test_both_lanes_roll_over_after_a_control_item_for_one_write_each(sessions, monkeypatch):
    writers = _drainer_writes(monkeypatch)
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything')
    lanes = [rec.stream('rx', rate=FS, clock='card'), rec.stream('submitted-tx', rate=FS, clock='dac')]
    rec.begin('c1', {'card': 0, 'dac': 0})
    for lane in lanes:
        lane.push(0, pcm(0, 6 * BLOCK))
    flush(rec)
    release = _hold_next_pass(rec, monkeypatch)
    # One pass: the end cuts each lane's run, and the second half would cross the segment's capacity.
    for lane in lanes:
        lane.push(6 * BLOCK, pcm(6 * BLOCK, 8 * BLOCK))
    rec.end('c1', {'card': 8 * BLOCK, 'dac': 8 * BLOCK})
    for lane in lanes:
        lane.push(8 * BLOCK, pcm(8 * BLOCK, FS + BLOCK))
    writers.clear()
    release.set()
    shown(rec)
    assert writers.count('recording-pcm') == 2, writers
    bounded(rec.close)
    segments = json.loads((root / 'recording.json').read_text())['segments']
    for lane in lanes:
        assert sorted(d['actual'] for d in segments if d['lane'] == lane.name) == [[0, 6 * BLOCK], [6 * BLOCK, FS + BLOCK]]
        assert all(d['source'].endswith(f"-s{d['actual'][0]:020d}.wav") for d in segments if d['lane'] == lane.name)


def test_a_provisional_contact_keeps_its_segments_on_the_capacity_grid(sessions, monkeypatch):
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('contacts')
    lane = rec.stream('rx', rate=FS, clock='card')
    posted = []
    put = rec._pcm.put
    def recording(item, **kwargs):
        posted.append(item[0])
        return put(item, **kwargs)
    monkeypatch.setattr(rec._pcm, 'put', recording)
    _feed(rec, lane, 0, 300)
    rec.begin('c1', {'card': 300}, provisional=True)
    flush(rec)
    # Passes of 300 never meet the grid, so only the grid itself can place these boundaries.
    for first in range(300, 2500, 300):
        _feed(rec, lane, first, min(first + 300, 2500))
    rec.end('c1', {'card': 2500}, keep=True)
    flush(rec)
    bounded(rec.close)
    segments = json.loads((root / 'recording.json').read_text())['segments']
    assert sorted(d['actual'] for d in segments if d.get('contact_id') == 'c1') == [[0, 1000], [1000, 2000], [2000, 2500]]
    assert 'candidate-ready' not in posted



def _listings(monkeypatch):
    """Every segment name the family's segment list has named."""
    named = set()
    write_json = wav._write_json
    def listing(path, facts):
        if 'segments' in facts:
            named.update(facts['segments'])
        return write_json(path, facts)
    monkeypatch.setattr(wav, '_write_json', listing)
    return named


def test_a_segment_whose_first_write_fails_is_never_listed(sessions, monkeypatch):
    import errno
    named = _listings(monkeypatch)
    _drainer_writes(monkeypatch, [OSError(errno.EIO, 'synthetic write failure')])
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, lane, 0, BLOCK)
    _feed(rec, lane, BLOCK, 2 * BLOCK)
    bounded(rec.close)
    segments = json.loads((root / 'recording.json').read_text())['segments']
    [failed] = [d for d in segments if d['source'].endswith(f'-s{0:020d}.wav')]
    assert failed['state'] == 'partial'
    assert f'-s{0:020d}' not in ' '.join(named)
    assert failed['spans'] == [] and failed['actual'] == [0, 0]
    assert any(name.endswith(f'-s{BLOCK:020d}.wav') for name in named), named


def test_a_failed_journal_write_leaves_its_segment_partial(sessions, monkeypatch):
    import errno
    opener = Path.open
    failing = [OSError(errno.EIO, 'synthetic journal failure')]

    class Journal(io.FileIO):
        writes = 0

        def write(self, data):
            Journal.writes += 1
            # The first write is the journal header at open; the next carries the pass's runs.
            if Journal.writes == 2 and failing:
                raise failing.pop()
            return super().write(data)

    def watched(path, mode='r', *args, **kwargs):
        if path.suffix == '.extents' and mode == 'xb' and not Journal.writes:
            return io.BufferedWriter(Journal(path, mode))
        return opener(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', watched)
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, lane, 0, 100)
    _feed(rec, lane, 100, 200)
    bounded(rec.close)
    assert not failing
    assert [0, 100] in lane.gaps
    segments = json.loads((root / 'recording.json').read_text())['segments']
    [failed] = [d for d in segments if d['source'].endswith(f'-s{0:020d}.wav')]
    assert failed['state'] == 'partial'
    [fresh] = [d for d in segments if d['source'].endswith(f'-s{100:020d}.wav')]
    assert fresh['actual'] == [100, 200]


SEALING = '''
import os, sys, threading
from hfmodem.core import wav
from hfmodem.core.recording import RecordingSession
from hfmodem.tests.station.recording_support import TIMEOUT, pcm, shown
wav.SEGMENT_SAMPLES = 48000
rec = RecordingSession('everything', sys.argv[1], report=lambda message: None)
lane = rec.stream('rx', rate=1000, clock='card')
held = threading.Event()
rec._enqueue(lambda: held.set() or threading.Event().wait())
assert held.wait(TIMEOUT)
lane.push(0, pcm(0, 1500))
shown(rec)
os._exit(0)
'''


def test_a_crash_before_storage_seals_a_handed_off_segment_keeps_its_samples(tmp_path):
    root = tmp_path / 'crashed'
    subprocess.run([sys.executable, '-c', SEALING, str(root)], check=True, timeout=60)
    [handed] = root.rglob(f'*-s{0:020d}.wav')
    # Every sample reached the file at hand-off; the header still promises none.
    assert handed.read_bytes()[40:44] == bytes(4) and handed.stat().st_size == HEADER + 2 * FS
    reports = []
    loaded = module().load_recording_index(root, report=reports.append)
    [descriptor] = [d for d in loaded['segments'] if d['source'].endswith(handed.name)]
    assert [s['absolute'] for s in descriptor['spans']] == [[0, FS]] and descriptor['samples'] == FS
    with wave.open(str(handed)) as audio:
        assert audio.readframes(audio.getnframes()) == np.round(pcm(0, FS) * 32768).astype('<i2').tobytes()
    assert any('header' in message for message in reports)


def test_a_segment_that_died_before_its_first_write_recovers_empty(sessions, monkeypatch):
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    lane.push(0, pcm(0, 3 * FS // 2))
    bounded(rec.close)
    [opened] = root.rglob(f'*-s{FS:020d}.wav')
    journal = wav.journal_path(opened)
    # Opened, journal header written, header still waiting for the first samples.
    opened.write_bytes(b'')
    journal.write_bytes(journal.read_bytes()[:wav._JOURNAL.size])
    (root / 'recording.json').unlink()
    loaded = module().load_recording_index(root, report=lambda message: None)
    [descriptor] = [d for d in loaded['segments'] if d['source'].endswith(opened.name)]
    assert descriptor['spans'] == [] and descriptor['samples'] == 0
    assert loaded['lanes']['rx']['unknown_from'] == FS


def test_a_damaged_chunk_and_everything_after_it_are_unavailable(sessions):
    root, _ = _record(sessions)
    segment = _filled(root)
    damaged = 1350
    with segment.open('r+b') as audio:
        audio.seek(HEADER + 2 * (damaged - 1200))
        byte = audio.read(1)
        audio.seek(-1, 1)
        audio.write(bytes([byte[0] ^ 1]))
    loaded = module().load_recording_index(root, report=lambda message: None)
    [descriptor] = [d for d in loaded['segments'] if d['source'].endswith(segment.name)]
    assert descriptor['state'] == 'partial'
    spans = [s['absolute'] for s in descriptor['spans']]
    assert len(spans) <= 1 and all(first == 1200 and last <= damaged for first, last in spans)


def test_a_torn_header_is_rewritten_from_the_journal(sessions):
    root, _ = _record(sessions)
    segment = _filled(root)
    original = segment.read_bytes()
    segment.write_bytes(bytes(HEADER) + original[HEADER:])
    reports = []
    loaded = module().load_recording_index(root, report=reports.append)
    assert segment.read_bytes() == original
    assert segment.with_name(segment.stem + '.crashed.wav').read_bytes()[:HEADER] == bytes(HEADER)
    assert _spans(loaded)[1] == [[1200, 1500], [1600, 2000]]
    assert any('header' in message for message in reports)


def test_a_riff_size_mismatch_reads_as_partial(sessions):
    root, _ = _record(sessions)
    for journal in root.rglob('*.extents'):
        journal.unlink()
    segment = _filled(root)
    with segment.open('r+b') as audio:
        size = struct.unpack('<I', audio.read(8)[4:])[0]
        audio.seek(4)
        audio.write(struct.pack('<I', size + 2))
    loaded = module().load_recording_index(root, report=lambda message: None)
    states = {Path(d['source']).name: d['state'] for d in loaded['segments']}
    assert states[segment.name] == 'partial'
    assert list(states.values()).count('partial') == 1


CRASH = '''
import os, sys
from hfmodem.core.recording import RecordingSession
from hfmodem.tests.station.recording_support import flush, pcm
rec = RecordingSession('everything', sys.argv[1], report=lambda message: None)
lane = rec.stream('rx', rate=1000, clock='card')
for first in range(1000, 1700, 100):
    lane.push(first, pcm(first, first + 100))
    flush(rec)
lane.push(1700, pcm(1700, 1800))
os._exit(0)
'''


@pytest.fixture
def crashed(tmp_path):
    """A session that died mid-segment: its WAV still has the header it opened with."""
    root = tmp_path / 'crashed'
    subprocess.run([sys.executable, '-c', CRASH, str(root)], check=True, timeout=60)
    [segment] = root.rglob('*.wav')
    assert segment.read_bytes()[40:44] == bytes(4)
    reports = []
    loaded = module().load_recording_index(root, report=reports.append)
    [descriptor] = loaded['segments']
    frames = sum(s['absolute'][1] - s['absolute'][0] for s in descriptor['spans'])
    assert 700 <= frames <= 800 and descriptor['samples'] == frames
    assert descriptor['state'] == 'pending'
    assert segment.stat().st_size == HEADER + 2 * frames
    assert any('header' in message for message in reports)
    assert module().load_recording_index(root, report=reports.append) == loaded
    return segment, frames


def test_a_crashed_segment_opens_in_stock_readers_after_recovery(crashed):
    segment, frames = crashed
    with wave.open(str(segment)) as audio:
        assert audio.getnframes() == frames
        assert audio.readframes(frames) == np.round(pcm(1000, 1000 + frames) * 32768).astype('<i2').tobytes()


def test_a_crashed_segment_opens_in_soundfile_after_recovery(crashed):
    soundfile = pytest.importorskip('soundfile')
    segment, frames = crashed
    assert soundfile.info(str(segment)).frames == frames


def test_recovery_leaves_a_live_segment_alone(sessions):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    _feed(rec, lane, 1000, 1300)
    [segment] = root.rglob('*.wav')
    inode = segment.stat().st_ino
    loaded = module().load_recording_index(root, report=lambda message: None)
    assert [d['samples'] for d in loaded['segments']] == [300]
    # Until seal a stock reader sees no samples; ours read what has reached the file.
    with wave.open(str(segment)) as audio:
        assert audio.getnframes() == 0
    from hfhost.recordings import audio_info
    assert audio_info(segment) == (FS, 300)
    _, raw = wav.read_pcm(segment)
    assert raw == np.round(pcm(1000, 1300) * 32768).astype('<i2').tobytes()
    _feed(rec, lane, 1300, 1500)
    bounded(rec.close)
    assert segment.stat().st_ino == inode and not list(root.rglob('*.crashed.wav'))
    with wave.open(str(segment)) as audio:
        assert audio.getnframes() == 500
