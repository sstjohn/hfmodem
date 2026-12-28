# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recording policy, sample clocks, contact selection and serial storage."""
from __future__ import annotations

import argparse
import atexit
import bisect
import errno
from collections import deque
from contextlib import contextmanager, suppress
from copy import deepcopy
from functools import partial
from heapq import merge
from itertools import pairwise
from operator import itemgetter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import uuid
import wave
import weakref

import numpy as np

if os.name == 'nt':
    import msvcrt
    fcntl = None
else:
    import fcntl

from hfmodem.core import gil, posix, wav
from hfmodem.core.capture_identity import _absolute
from hfmodem.core.recording_policy import (  # noqa: F401 -- re-exported for existing importers
    OFF_WARNING, POLICIES, ResolvedRecording, add_recording_argument, resolve_recording,
)
from hfhost.waits import join, wait_until

_CLOSE_TIMEOUT = 30
_WINDOWS = os.name == 'nt'
#: Windows byte-range locks are mandatory against every other handle, so the
#: candidate lock sits past the identity that readers open the file for.
_LOCK_OFFSET = 1 << 30
# Between boundaries, per-block progress reaches the index at most this often.
_INDEX_INTERVAL = 0.25
# How much PCM waits for the drainer, well inside the two-second queue bound.
# A block that woke the drainer on arrival put a GIL contender on every audio
# callback; batched, the drainer runs ten times a second whatever the block size.
_DRAIN_INTERVAL = 0.1
_STOP = object()
_CLOCK_KEYS = ('monotonic_origin', 'clock_uncertainty_s', 'measured_rate', 'adc_origin', 'uncertain')
# Sessions not yet closed or sealed, for the exit paths that end the process without a close.
_OPEN = weakref.WeakSet()


def _python_adc_spread(residuals):
    residuals = np.asarray(residuals)
    return (float(np.quantile(np.abs(residuals - np.median(residuals)), .9))
            if len(residuals) >= 8 else 0.)


try:
    from hfmodem.core._dsp import adc_residual_spread as _adc_spread
except ImportError:
    _adc_spread = _python_adc_spread


def seal_open(why, total):
    """Seal every open session within `total` seconds, each taking what the ones before it left.

    The panic, fatal and interpreter-exit paths call this once their own work is
    done; none of them can wait for a close and its FLAC storage.
    """
    deadline = time.monotonic() + total
    def left():
        return max(0., deadline - time.monotonic())
    # A session whose directory is gone has nothing left to seal: a test's, mostly.
    sessions = [session for session in list(_OPEN) if session._root.is_dir() or session.policy == 'off']
    # Every live drainer starts its emergency now; then the work no drainer does (a dead drainer's
    # emergency, owed headers, 'off'), so one wedged session costs the others no time.
    exits = {}
    for session in sessions:
        if not session._interrupted():
            with suppress(Exception):
                exits[session] = session._post_emergency(why, left)
    for session, exit in exits.items():
        with suppress(Exception), session._within():
            session._seal_step(exit, left)
    unsealed = 0
    for session in sessions:
        if not left() and not session._seal_done.is_set():
            unsealed += 1
            continue
        try:
            session.seal(why, left(), exit=exits.get(session))
        except Exception as exc:
            _fatal(f'recording not sealed: {type(exc).__name__}: {exc}\n')
    if unsealed:
        _fatal(f'recording seal budget ran out; {unsealed} session{"s" * (unsealed > 1)} not sealed\n')


def _fatal(message):
    from hfmodem.core.rig import fatal_write
    fatal_write(message.encode())


atexit.register(seal_open, 'interpreter exit', 2.0)


def publish_policy(session, *, write=None):
    facts = {key: session.index[key] for key in ('policy', 'source')}
    def publish():
        session._root.mkdir(parents=True, exist_ok=True)
        (write or wav._write_json)(session._root / 'recording-policy.json', facts)
    session.after_pending(publish)


def _id():
    return uuid.uuid4().hex


def _gap(gaps, first, last):
    """Merge [first, last) into sorted, disjoint gaps; new loss arrives at the tail."""
    if last <= first:
        return
    if not gaps or first > gaps[-1][1]:
        gaps.append([first, last])
        return
    if first >= gaps[-1][0]:
        gaps[-1][1] = max(gaps[-1][1], last)
        return
    i = bisect.bisect_right(gaps, first, key=itemgetter(0))
    if i and gaps[i - 1][1] >= first:
        i -= 1
    j = i
    while j < len(gaps) and gaps[j][0] <= last:
        j += 1
    if j > i:
        first, last = min(first, gaps[i][0]), max(last, gaps[j - 1][1])
    gaps[i:j] = [[first, last]]


def _coalesced(intervals):
    """Union intervals ordered by their starts without changing the inputs."""
    merged = []
    for first, last in intervals:
        if last <= first:
            continue
        if merged and first <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], last)
        else:
            merged.append([first, last])
    return merged


def _holes(descriptor):
    """Fill inside one segment: the stretches between its spans."""
    spans = sorted(span['absolute'] for span in descriptor.get('spans', ()))
    return [(a[1], b[0]) for a, b in zip(spans, spans[1:]) if b[0] > a[1]]


def _relative(path, root):
    # Either side may be in Windows extended-length form; recorded names are
    # portable either way.
    return _absolute(path).relative_to(_absolute(root)).as_posix()


def _local(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        return None
    path = root / relative
    if any(p.is_symlink() for p in (path, *path.parents) if p == root or root in p.parents):
        return None
    return path


def _publish_json(path, facts, *, sync=False):
    """Temp, flush, rename: whole for every running reader, and after a crash only if `sync`."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=path.parent,
                                         prefix=f'.{path.name}.', suffix='.partial', delete=False) as out:
            temporary = Path(out.name)
            # One encoded write: json.dump streams each token through the file
            # object, which dominated a long contact's per-segment index rewrites.
            # Encoded through iterencode rather than json.dumps, whose one-shot
            # C encoder holds the GIL for the whole index and starves the audio
            # callback; the generator is preemptible at every switch interval.
            out.write(''.join(json.JSONEncoder(indent=2).iterencode(facts)) + '\n')
            out.flush()
            if sync:
                os.fsync(out.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if sync:
        _sync_directory(path.parent)


_durable_json = partial(_publish_json, sync=True)


def _sync_directory(path):
    # Windows cannot open a directory to fsync it; NTFS journals the rename.
    if os.name == 'nt':
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _lane_stem(name, stem='receive'):
    return stem + '-l' + name.encode('utf-8').hex()


def _lane_name(stem):
    match = re.fullmatch(r'.+-l([0-9a-f]+)', stem)
    if match:
        try:
            return bytes.fromhex(match[1]).decode('utf-8')
        except (ValueError, UnicodeError):
            pass
    return None


def _retained_wav(path):
    """Rate, whole frames through the end of the file, and whether either header size disagrees."""
    with path.open('rb') as stream, wave.open(stream, 'rb') as audio:
        rate = audio.getframerate()
        width = audio.getnchannels() * audio.getsampwidth()
        stream.seek(4)
        riff = struct.unpack('<I', stream.read(4))[0]
        stream.seek(12)
        while header := stream.read(8):
            tag, size = struct.unpack('<4sI', header)
            if tag == b'data':
                start = stream.tell()
                end = stream.seek(0, os.SEEK_END)
                length = end - start
                return rate, length // width, length != size or bool(length % width) or riff != end - 8
            stream.seek(size + (size & 1), os.SEEK_CUR)
    raise ValueError('Recording has no PCM payload')


def _journaled(descriptor, physical, path, report, live):
    """Take a segment's length, state and spans from its journal and the CRC-verified runs.

    A crashed segment's WAV is given the header for its verified samples, unless
    `live(journal)` says its writer may still be writing. False for a recording
    made before journals.
    """
    journal = next((j for j in (wav.journal_path(physical), wav.journal_path(path)) if j.is_file()), None)
    if journal is None:
        return False
    audio = next((p for p in (physical, path) if p.suffix == '.wav' and p.is_file()), None)
    try:
        live = live(journal)
        facts = wav.extents(journal, None if live else audio)
        runs = facts.runs
        if audio is not None:
            frames = runs[-1][2] + runs[-1][1] if runs else 0
            if live:
                # Its writer owns it: never stored, sealed or repaired from here.
                descriptor.update(rate=facts.rate, samples=frames, state='unsealed', live=True)
            else:
                if not wav.sealed(audio):
                    kept = wav.repair(audio, facts.rate, frames)
                    report(f'Recording recovery {audio}: unsealed; header rewritten for its {frames} '
                           f'verified samples, as found in {kept.name}')
                rate, samples, damaged = _retained_wav(audio)
                descriptor.update(rate=rate, samples=samples)
                if damaged or not facts.complete:
                    descriptor['state'] = 'partial'
    except (OSError, EOFError, ValueError, struct.error, wave.Error) as exc:
        report(f'Recording recovery {journal}: {exc}')
        return False
    spans = []
    for first, count, offset in runs:
        last = spans[-1] if spans else None
        if last and last['absolute'][1] == first and last['offset'] + first - last['absolute'][0] == offset:
            last['absolute'][1] += count
        else:
            spans.append({'absolute': [first, first + count], 'offset': offset})
    actual = [spans[0]['absolute'][0], spans[-1]['absolute'][1]] if spans else None
    if actual is None and descriptor.get('live') and (named := re.search(r'-s(\d{20})\.', path.name)):
        # Readers list a live segment that has no samples yet where its name says it starts.
        actual = [int(named[1])] * 2
    descriptor.update(spans=spans, actual=actual)
    return True


def _take_lock(root):
    """`root`'s recording.lock held exclusively, or None and why it cannot be had.

    A reader's probe holds it for an instant, so taking it retries for 2 s.
    """
    try:
        handle = (root / 'recording.lock').open('a+b', buffering=0)
    except OSError as exc:
        return None, f'cannot lock: {exc}'
    def attempt(remaining):
        try:
            wav._hold(handle)
        except BlockingIOError:
            time.sleep(min(remaining, .001))
            return False
        return True
    try:
        if wait_until(attempt, time.monotonic() + 2):
            return handle, None
        why = 'held by another live session'
    except OSError as exc:
        why = f'cannot lock: {exc}'
    handle.close()
    return None, why


def _lock_directory(root, report):
    """Hold `root`'s recording.lock for the session's life, which tells readers the session is live.

    A lock that cannot be had, because another live session holds it or the
    volume cannot lock, is reported and the session records unlocked: None.
    """
    handle, why = _take_lock(root)
    if handle is None:
        report(f'Recording lock {root / "recording.lock"}: {why}; recording unlocked')
    return handle


@contextmanager
def _claimed(root):
    """Hold `root`'s recording.lock for a recovery's run; yields None, or why it cannot be had.

    A directory whose lock cannot be had is read as live.
    """
    handle, why = _take_lock(root)
    try:
        yield why
    finally:
        if handle is not None:
            _unlock_directory(handle)


def _always(journal):
    return True


def _unlock_directory(handle):
    try:
        if os.name == 'nt':
            import msvcrt
            handle.seek(1 << 30)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_UN)
    except OSError:
        pass
    handle.close()


def load_recording_index(directory, *, report=print, held=False):
    """Read the session cache and adopt unindexed recording artifacts as pending.

    Missing clock mappings stay unknown. Candidate lifetimes are not resumed.
    Crashed segments are repaired only under the directory's recording.lock:
    `held` when the caller has it, else taken for the run if it is free. While
    another session holds it, every segment is read as live and left as found.
    Under the lock only a writer from before recording.lock can be live, and it
    holds its segment's journal; probing that cannot collide with a session's
    writer, which takes its journal only once it has the lock.
    """
    root = _absolute(directory)
    if held:
        return _load_recording_index(root, report, wav.live)
    with _claimed(root) as refused:
        return _load_recording_index(root, report, _always if refused else wav.live)


def _load_recording_index(root, report, live):
    def local(name):
        return _local(root, name)
    def read(path):
        if path is None or not path.is_file():
            return {}
        try:
            facts = json.loads(path.read_text())
            return facts if isinstance(facts, dict) else {}
        except (OSError, ValueError) as exc:
            report(f'Recording recovery {path}: {exc}')
            return {}
    index = read(local('recording.json'))
    for key, value in (('lanes', {}), ('contacts', {}), ('segments', [])):
        index.setdefault(key, value)
    families = {}
    def family(source, lane=None, contact=None):
        path = local(source)
        if path is not None:
            families.setdefault(path.with_suffix(''), (lane or _lane_name(path.stem), contact))
    for name, lane in index['lanes'].items():
        if lane.get('source'):
            family(lane['source'], name)
    for cid, contact in index['contacts'].items():
        for name, ref in contact.get('lanes', {}).items():
            if ref.get('source') and ref.get('kind') == 'cutout':
                family(ref['source'], name, cid)
    if root.is_dir() and not root.is_symlink():
        for directory in root.iterdir():
            if directory.is_symlink() or not directory.is_dir():
                continue
            if re.fullmatch('[0-9a-f]{32}', directory.name):
                family(_relative(directory / 'receive.wav', root))
            elif re.fullmatch('contact-[0-9a-f]{32}', directory.name):
                for child in directory.iterdir():
                    if child.is_dir() and re.fullmatch('[0-9a-f]{32}', child.name):
                        source = _relative(child / 'receive.wav', root)
                        path = local(source)
                        if path is not None:
                            families.setdefault(path.with_suffix(''), (None, None))
    origins = {}
    if root.is_dir() and not root.is_symlink():
        for marker in sorted(root.rglob('*.lane')):
            if local(_relative(marker, root)) is None:
                continue
            match = re.fullmatch(r'(.+)-o(unknown|[0-9]{20})\.lane', marker.name)
            if not match:
                continue
            name = _lane_name(match[1])
            if name is None:
                continue
            base = marker.with_name(match[1])
            facts = read(marker)
            row = index['lanes'].setdefault(name, {})
            for key in ('rate', 'clock', 'source_id', 'index_id'):
                if key in facts:
                    row[key] = facts[key]
            if match[2] != 'unknown':
                origins[name] = int(match[2])
            source = facts.get('source', _relative(base.with_suffix('.wav'), root))
            if local(source) is None:
                continue
            row.setdefault('source', source)
            families[base] = (name, None)
        for directory in root.rglob('*'):
            if not directory.is_dir() or local(_relative(directory, root)) is None:
                continue
            if not re.fullmatch('[0-9a-f]{32}', directory.name):
                continue
            for path in directory.iterdir():
                match = re.fullmatch(r'\.?(.+-l[0-9a-f]+)-\d{8}T\d{4}Z-s\d{20}(?:\.pending)?\.(wav|flac|json)', path.name)
                if match:
                    family(_relative(path.with_name(match[1] + '.wav'), root))
    index['segments'] = [d for d in index['segments']
                         if local(d['source']) is not None and
                         ('pending_source' not in d or local(d['pending_source']) is not None)]
    descriptors = {str(Path(d['source']).with_suffix('')): d for d in index['segments']}
    for descriptor in descriptors.values():
        descriptor['recovered'] = True
        if descriptor.pop('live', False) or descriptor['state'] in ('sealing', 'storing'):
            descriptor['state'] = 'pending'
    for base, (name, cid) in families.items():
        if not base.parent.is_dir():
            continue
        candidate_dir = base.parent.parent
        in_contact = candidate_dir.name.startswith('contact-') and candidate_dir.is_relative_to(root)
        if name is not None and cid is None and not in_contact:
            index['lanes'].setdefault(name, {'source': _relative(base.with_suffix('.wav'), root)})
        candidate = read(local(_relative(candidate_dir / 'candidate.json', root))) if in_contact else {}
        if candidate:
            identity = read(local(_relative(candidate_dir / 'candidate.identity', root)))
            lock = read(local(_relative(candidate_dir / 'candidate.lock', root)))
            valid = identity == lock and all(candidate.get(k) == identity.get(k)
                      for k in ('candidate_id', 'contact_id', 'directory'))
            valid = (valid and isinstance(candidate.get('directory'), str)
                     and _absolute(candidate['directory']) == _absolute(candidate_dir)
                     and identity.get('candidate_id'))
            candidate_state = candidate.get('state') if valid else 'unknown'
            cid = candidate.get('contact_id') if valid else cid
        else:
            candidate_state = None
        paths = set()
        aggregate = read(local(_relative(base.with_suffix('.json'), root)))
        if not aggregate and name is not None:
            source = local(index['lanes'].get(name, {}).get('source', ''))
            if source is not None and source.parent == base.parent:
                aggregate = read(local(_relative(source.with_suffix('.json'), root)))
        for segment in (*aggregate.get('segments', []), *aggregate.get('segment_artifacts', {})):
            if Path(segment).name == segment:
                paths.add(base.parent / segment)
        for path in base.parent.iterdir():
            if re.fullmatch(r'\.?' + re.escape(base.name) + r'-\d{8}T\d{4}Z(?:-s\d{20})?(?:\.pending)?\.(wav|flac|json)', path.name):
                paths.add(path)
        for physical in sorted(paths):
            if local(_relative(physical, root)) is None:
                continue
            staged = physical.name.startswith('.') and physical.name.endswith('.pending.wav')
            path = physical.with_name(physical.name[1:].replace('.pending.wav', '.wav')) if staged else physical
            side = (read(local(_relative(path.with_suffix('.json'), root))) or
                    aggregate.get('segment_artifacts', {}).get(path.with_suffix('.wav').name, {}))
            if path.suffix == '.json':
                audio_name = side.get('wav', path.with_suffix('.wav').name)
                if Path(audio_name).name != audio_name or Path(audio_name).suffix not in ('.wav', '.flac'):
                    continue
                path = path.with_name(audio_name)
            if local(_relative(path, root)) is None:
                continue
            source = _relative(path, root)
            key = str(Path(source).with_suffix(''))
            descriptor = descriptors.get(key)
            if descriptor is None:
                lane = index['lanes'].get(name, {})
                descriptor = {'source': source, 'lane': name, 'rate': side.get('samplerate', lane.get('rate')),
                              'samples': side.get('samples'), 'actual': None, 'spans': [],
                              'source_id': lane.get('source_id'), 'index_id': lane.get('index_id'),
                              'state': 'pending', 'recovered': True}
                expected = next((c for c in lane.get('expected', [])
                                 if str(Path(c['source']).with_suffix('')) == key), {})
                descriptor.update({k: deepcopy(expected[k]) for k in ('actual', 'spans') if k in expected})
                descriptors[key] = descriptor
                index['segments'].append(descriptor)
            if staged:
                descriptor['pending_source'] = _relative(physical, root)
            if side.get('capture_state') == 'finalized':
                descriptor['stored_state'] = 'finalized'
                stored = Path(side.get('wav', path.name))
                if (stored.name == str(stored) and stored.stem == path.stem and
                        stored.suffix in ('.wav', '.flac') and
                        local(_relative(path.with_name(stored.name), root)) is not None):
                    descriptor['source'] = _relative(path.with_name(stored.name), root)
            if aggregate.get('artifact_id') or side.get('artifact_id'):
                descriptor['owned'] = True
            if cid is not None:
                descriptor['contact_id'] = cid
            if candidate_state is not None:
                descriptor['candidate_state'] = candidate_state
            if in_contact:
                descriptor['contact_directory'] = _relative(candidate_dir, root)
            if _journaled(descriptor, physical, path, report, live):
                continue
            if physical.suffix == '.wav' and physical.is_file():
                try:
                    rate, samples, damaged = _retained_wav(physical)
                    descriptor.update(rate=rate, samples=samples)
                    if damaged:
                        descriptor['state'] = 'partial'
                except (OSError, EOFError, ValueError, struct.error, wave.Error) as exc:
                    report(f'Recording recovery {physical}: {exc}')
            match = re.search(r'-s(\d{20})\.', path.name)
            if match and descriptor.get('samples') is not None:
                first = int(match[1])
                last = first + descriptor['samples']
                if descriptor.get('actual') != [first, last] or not descriptor.get('spans'):
                    # A recording older than journals: nothing says which samples were fill.
                    descriptor.update(actual=[first, last], spans=[{'absolute': [first, last], 'offset': 0}],
                                      coverage='inferred')
                    report(f'Recording recovery {physical}: coverage inferred from its length')
        if name is not None and cid is None and not in_contact:
            lane = index['lanes'][name]
            coverage = sorted((d for d in descriptors.values() if d.get('lane') == name and
                               not d.get('contact_id') and d.get('actual') is not None),
                              key=lambda d: d['actual'][0])
            origin = origins.get(name, coverage[0]['actual'][0] if coverage else lane.get('origin'))
            if origin is not None:
                gaps, end = [], origin
                for d in coverage:
                    _gap(gaps, end, d['actual'][0])
                    for hole in _holes(d):
                        _gap(gaps, *hole)
                    end = max(end, d['actual'][1])
                if lane.get('closed'):
                    for first, last in lane.get('gaps', []):
                        _gap(gaps, max(first, end), last)
                    end = max(end, lane.get('position', end))
                else:
                    lane['unknown_from'] = end
                lane.update(origin=origin, position=end, gaps=gaps,
                            expected=[{k: deepcopy(d[k]) for k in ('source', 'actual', 'spans')} for d in coverage])
                if coverage:
                    lane['rate'] = coverage[0]['rate']
    for contact in index['contacts'].values():
        if contact.get('state') == 'discarded':
            continue
        for name, ref in contact.get('lanes', {}).items():
            lane = index['lanes'].get(name, {})
            if lane.get('closed') or not ref.get('source'):
                continue
            base = local(ref['source'])
            if base is None:
                continue
            stems = (base.stem, _lane_stem(name, base.stem))
            member = re.compile('(?:' + '|'.join(re.escape(stem) for stem in stems) +
                                r')(?:-\d{8}T\d{4}Z(?:-s\d{20})?)?')
            coverage = sorted((d for d in descriptors.values()
                               if d.get('lane') == name and d.get('actual') is not None and
                               local(d['source']).parent == base.parent and
                               member.fullmatch(Path(d['source']).stem)),
                              key=lambda d: d['actual'][0])
            end = max((d['actual'][1] for d in coverage), default=lane.get('origin'))
            if end is None:
                continue
            start, stop = ref['requested']
            limit = end if stop is None else min(stop, end)
            first = start
            if 'selection' in ref:
                first = max(first, ref['selection'][0])
                limit = min(limit, ref['selection'][1])
            gaps, previous = [], lane.get('origin', coverage[0]['actual'][0] if coverage else end)
            selected = []
            for d in coverage:
                _gap(gaps, max(first, previous), min(limit, d['actual'][0]))
                for a, b in _holes(d):
                    _gap(gaps, max(first, a), min(limit, b))
                previous = max(previous, d['actual'][1])
                spans = [{'absolute': [max(first, span['absolute'][0]), min(limit, span['absolute'][1])],
                          'offset': span['offset'] + max(0, first - span['absolute'][0])}
                         for span in d['spans'] if span['absolute'][0] < limit and span['absolute'][1] > first]
                if spans:
                    selected.append({'source': d['source'], 'actual': [spans[0]['absolute'][0], spans[-1]['absolute'][1]],
                                     'spans': spans})
            anchor = min(max(start, lane.get('origin', end)), stop) if stop is not None else max(start, end)
            ref['actual'] = ([selected[0]['actual'][0], selected[-1]['actual'][1]] if selected else [anchor, anchor])
            ref['missing_pre_roll'] = ref['actual'][0] - start
            if stop is not None:
                contact_end = contact.get('end_positions', {}).get(ref['clock'], stop - 5 * ref['rate'])
                ref['missing_post_roll'] = max(0, stop - max(contact_end, ref['actual'][1] if selected else contact_end))
            ref.update(gaps=gaps, unknown_from=end, state='partial',
                       segments=[d['source'] for d in selected], coverage=selected)
            if 'selection' in ref:
                ref['selection'] = list(ref['actual'])
            contact['state'] = 'partial'
    return index


def _background(report):
    # Windows only. On macOS a background-QoS worker holding the GIL kept the
    # callback out 8-28 ms, so there and on Linux the workers stay at normal
    # priority and breathe instead.
    if sys.platform != 'win32':
        return
    from hfmodem.core import winproc
    try:
        winproc.lower_thread_priority()
    except OSError as exc:
        report(f'Recording storage priority unavailable: {exc}')


def record_window(lane, samples):
    """Admit a whole finite window against the separate acquired-window budget."""
    if len(samples):
        lane._push(lane.position, samples, acquired=True)


def _lock_candidate(file):
    """Exclusive and nonblocking; BlockingIOError while another owner holds it."""
    if fcntl is not None:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    position = file.tell()
    file.seek(_LOCK_OFFSET)
    try:
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise BlockingIOError(exc.errno, 'candidate lock is held') from None
    finally:
        file.seek(position)


def _control_end(value):
    """A descriptor number, or on Windows the name of a launch extra holding it."""
    if value.isdigit():
        return int(value)
    from hfmodem.core import claim
    return claim.extra(value)


def control_fds(environ=None):
    values = (os.environ if environ is None else environ).get('HFMODEM_RECORDING_CONTROL_OUT_FDS', '')
    return tuple(_control_end(value) for value in values.split(',') if value)


def control_fd(environ=None):
    return _control_end((os.environ if environ is None else environ)['HFMODEM_RECORDING_CONTROL_FD'])


def control_launch(env, *, read=None):
    """`(env, spawn options)` handing `read` and env's out ends to exactly one child."""
    env = dict(env)
    out = control_fds(env)
    env.pop('HFMODEM_RECORDING_CONTROL_OUT_FDS', None)
    if read is None:
        env.pop('HFMODEM_RECORDING_CONTROL_FD', None)
    if not _WINDOWS:
        if out:
            env['HFMODEM_RECORDING_CONTROL_OUT_FDS'] = ','.join(map(str, out))
        if read is not None:
            env['HFMODEM_RECORDING_CONTROL_FD'] = str(read)
        passed = (*out, *(() if read is None else (read,)))
        return env, (dict(pass_fds=passed) if passed else {})
    handles = {f'recording-out-{i}': fd for i, fd in enumerate(out)}
    if handles:
        env['HFMODEM_RECORDING_CONTROL_OUT_FDS'] = ','.join(handles)
    if read is not None:
        handles['recording-control'] = read
        env['HFMODEM_RECORDING_CONTROL_FD'] = 'recording-control'
    return env, (dict(handles=handles) if handles else {})


class ChildControlSender:
    """Bounded delivery to one attached recorder; end and close have reserved slots."""

    def __init__(self, fd, capacity=64, report=print):
        self.capacity, self.report = capacity, report
        self._fd = fd
        os.set_blocking(fd, False)
        self._condition = threading.Condition()
        self._queue, self._active = deque(), {}
        self._pending_ids = set()
        self._retiring = set()
        self._closed = False
        self._loss = False
        self._session, self._anchors = None, {}
        self._thread = threading.Thread(target=self._run, args=(fd,), name='recording-control',
                                        daemon=True)
        self._thread.start()

    def bind(self, session, anchors):
        with self._condition:
            self._session, self._anchors = session, deepcopy(anchors)
        session._child_controls.append(self)

    def _source_time(self, lane, position):
        source = lane.row.get('source_anchor')
        if source is not None:
            parent = next((item for item in self._session.lanes.values()
                           if item.clock == source['clock']), None)
            timing = parent.timing() if parent is not None else {}
            if 'monotonic_origin' in timing:
                sample = source['sample'] + (position - source['position']) * parent.rate / lane.rate
                return timing['monotonic_origin'] + sample / timing.get('measured_rate', parent.rate)
        timing = lane.timing()
        if 'monotonic_origin' in timing:
            return timing['monotonic_origin'] + position / timing.get('measured_rate', lane.rate)
        return None

    def send(self, record):
        record = deepcopy(record)
        if self._session is not None:
            positions = record.get('positions', {})
            record.setdefault('source_anchors', {
                lane.name: dict(clock=lane.clock, position=positions[lane.clock],
                                rate=timing.get('measured_rate', lane.rate),
                                monotonic=self._source_time(lane, positions[lane.clock]),
                                uncertainty_s=timing.get('clock_uncertainty_s'))
                for lane in self._session.lanes.values() if lane.clock in positions
                for timing in (lane.timing(),)})
        with self._condition:
            if self._closed:
                return
            op, cid = record['op'], record.get('contact_id')
            record.setdefault('anchors', deepcopy(self._anchors))
            record.setdefault('monotonic', time.monotonic())
            if op == 'begin':
                if cid in self._active:
                    return
                if len(self._pending_ids) >= self.capacity:
                    self._loss = True
                    self._condition.notify()
                    return
                self._active[cid] = record
                self._pending_ids.add(cid)
            elif op == 'end':
                if cid not in self._active:
                    return
                del self._active[cid]
            if self._fd is None:
                # No recorder: keep the lifecycle for the next one, write nothing.
                if op == 'end':
                    self._pending_ids.discard(cid)
                return
            if op not in ('end', 'close') and len(self._queue) >= self.capacity:
                self._loss = True
                # An undelivered begin has no matching child lifetime.
                if op == 'begin':
                    self._active.pop(cid, None)
                    self._pending_ids.discard(cid)
                self._condition.notify()
                return
            if op == 'end':
                # Pending anchors are expendable; lifecycle decisions are not.
                self._queue = deque(item for item in self._queue if item[1]['op'] != 'anchor')
            self._queue.append((self._fd, record))
            self._condition.notify()

    def replace(self, fd, anchors):
        os.set_blocking(fd, False)
        with self._condition:
            if self._closed or self._retiring:
                os.close(fd)
                raise RuntimeError('Recording child replacement is pending or closed')
            old, self._fd = self._fd, fd
            self._anchors = deepcopy(anchors)
            if old is not None:
                self._retiring.add(old)
                self._queue.append((old, dict(op='close')))
            for record in self._active.values():
                record['anchors'] = deepcopy(anchors)
                if anchors:
                    record['positions'] = {a['parent_clock']: a['sample'] for a in anchors.values()}
                record['monotonic'] = time.monotonic()
                self._queue.append((fd, deepcopy(record)))
            self._condition.notify()

    def idle(self):
        """No recorder reads the pipe any more: write nothing until `replace`. A
        write the worker has already taken may still go out and fail."""
        with self._condition:
            if self._closed or self._fd is None:
                return
            old, self._fd = self._fd, None
            for fd, record in self._queue:
                if fd == old and record['op'] == 'end':
                    self._pending_ids.discard(record.get('contact_id'))
            self._queue = deque(item for item in self._queue if item[0] != old)
            self._retiring.add(old)
            self._queue.append((old, dict(op='close')))
            self._condition.notify()

    def _run(self, first):
        import select
        descriptors = {first}
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._queue or self._loss or self._closed, timeout=1)
                    loss, self._loss = self._loss, False
                    item = self._queue.popleft() if self._queue else None
                    done = self._closed and not self._queue
                if loss:
                    try:
                        self.report('Recording child control overflow: coverage lost')
                    except Exception:
                        pass
                if item is not None:
                    fd, record = item
                    descriptors.add(fd)
                    data = (json.dumps(record) + '\n').encode()
                    deadline = time.monotonic() + _CLOSE_TIMEOUT
                    try:
                        while data:
                            if time.monotonic() >= deadline:
                                raise TimeoutError('child pipe stalled')
                            # Windows select() takes only sockets; there the write itself polls.
                            if os.name == 'nt' or select.select([], [fd], [], .1)[1]:
                                try:
                                    data = data[os.write(fd, data):]
                                except BlockingIOError:
                                    time.sleep(.01)
                                except OSError as exc:
                                    # What Windows says of a pipe whose reader has gone.
                                    if os.name == 'nt' and exc.errno == errno.EINVAL:
                                        raise BrokenPipeError from exc
                                    raise
                    except BrokenPipeError:
                        # The recorder exited: a witness that never placed a receiver
                        # does, and says so itself. Only an open contact loses marks.
                        if fd == self._fd:
                            with self._condition:
                                open_contacts = bool(self._active)
                            self.idle()
                            if open_contacts:
                                try:
                                    self.report('Recording witness exited; its contact marks stop here')
                                except Exception:
                                    pass
                    except (OSError, TimeoutError) as exc:
                        # A retired pipe's close may find its recorder already gone.
                        if not (record['op'] == 'close' and fd != self._fd):
                            try:
                                self.report(f'Recording child control unavailable: {exc}')
                            except Exception:
                                pass
                    if record['op'] == 'end':
                        with self._condition:
                            self._pending_ids.discard(record['contact_id'])
                    if record['op'] == 'close' and fd != self._fd:
                        os.close(fd)
                        descriptors.discard(fd)
                        with self._condition:
                            self._retiring.discard(fd)
                if done:
                    return
        finally:
            for fd in descriptors:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def close(self, timeout=_CLOSE_TIMEOUT):
        with self._condition:
            if not self._closed:
                if self._fd is not None:
                    self._queue.append((self._fd, dict(op='close')))
                self._closed = True
                self._condition.notify()
        if not join(self._thread, time.monotonic() + timeout):
            self.report('Recording child control close timed out: coverage lost')


class ChildControlReceiver:
    """Nonblocking JSON pipe reader with independent child source clocks."""

    def __init__(self, session, fd):
        self.session, self.fd = session, fd
        os.set_blocking(fd, False)
        self._buffer = b''
        self._active = {}
        self._closed = False

    def _anchors(self, record):
        anchors = record.get('anchors', {})
        if anchors:
            return anchors
        source = next((a for a in record.get('source_anchors', {}).values()
                       if a.get('monotonic') is not None), None)
        if source is None:
            return {}
        return {lane.name: dict(clock=lane.clock, parent_clock=source['clock'],
                    sample=source['position'], parent_rate=source['rate'],
                    rate=timing.get('measured_rate', lane.rate),
                    position=round((source['monotonic'] - timing['monotonic_origin']) *
                                   timing.get('measured_rate', lane.rate)),
                    monotonic=source['monotonic'],
                    uncertainty_s=(source['uncertainty_s'] + timing['clock_uncertainty_s']
                                   if source.get('uncertainty_s') is not None and
                                   timing.get('clock_uncertainty_s') is not None else None))
                for lane in self.session.lanes.values() for timing in (lane.timing(),)
                if 'monotonic_origin' in timing}

    def _positions(self, record):
        positions = record.get('positions', {})
        anchors = self._anchors(record)
        if anchors:
            return {a['clock']: round(a['position'] +
                    (positions[a['parent_clock']] - a['sample']) * a['rate'] / a['parent_rate'])
                    for a in anchors.values() if a['parent_clock'] in positions}
        if any(lane.clock in positions for lane in self.session.lanes.values()):
            return dict(positions)
        return {lane.clock: round((record.get('monotonic', time.monotonic()) -
                timing.get('monotonic_origin', time.monotonic())) *
                timing.get('measured_rate', lane.rate))
                for lane in self.session.lanes.values() for timing in (lane.timing(),)}

    def _finish(self):
        if self._closed:
            return
        self._closed = True
        if isinstance(self.session, ChildControlSender):
            self.session.close()
            return
        positions = {lane.clock: lane.position for lane in self.session.lanes.values()}
        for cid, provisional in self._active.items():
            self.session.end(cid, positions, keep=not provisional, reason='child control interrupted')
        self._active.clear()

    def _receive(self, record):
        if self._closed:
            return
        if isinstance(self.session, ChildControlSender):
            if record['op'] == 'close':
                self._finish()
            else:
                self.session.send(record)
            return
        op, cid = record['op'], record.get('contact_id')
        if op == 'close':
            self._finish()
        elif op == 'begin' and cid not in self._active:
            provisional = bool(record.get('provisional', False))
            self._active[cid] = provisional
            self.session.begin(cid, self._positions(record), provisional=provisional,
                               anchors=self._anchors(record),
                               parent_source_anchors=record.get('source_anchors', {}),
                               boundary_monotonic=record.get('monotonic'))
        elif op == 'end' and cid in self._active:
            self._active.pop(cid)
            self.session.end(cid, self._positions(record), keep=record.get('keep', True),
                             reason=record.get('reason', 'disconnect'),
                             end_parent_source_anchors=record.get('source_anchors', {}),
                             end_boundary_monotonic=record.get('monotonic'))

    def drain(self):
        if self._closed:
            return
        try:
            for _ in range(64):
                try:
                    data = os.read(self.fd, 65536)
                except BlockingIOError:
                    break
                if not data:
                    self._finish()
                    break
                self._buffer += data
                if len(self._buffer) > 262144:
                    raise ValueError('oversized child control record')
                while b'\n' in self._buffer:
                    line, self._buffer = self._buffer.split(b'\n', 1)
                    self._receive(json.loads(line))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reporter = getattr(self.session, 'report_later', self.session.report)
            reporter(f'Recording child control: {exc}')
            self._finish()


class _HeldLock:
    """A plain lock that knows which threads are in it, so a seal on one of them can tell.

    A thread counts from before it acquires until after it releases, so no bytecode on that
    thread holds the lock uncounted; one still waiting to acquire counts too.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.threads = set()

    def acquire(self, blocking=True, timeout=-1):
        me = threading.get_ident()
        self.threads.add(me)
        if self._lock.acquire(blocking, timeout):
            return True
        self.threads.discard(me)
        return False

    def release(self):
        self._lock.release()
        self.threads.discard(threading.get_ident())

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


class _Inbox:
    """The drainer's queue: a producer may leave an item for the next tick."""

    def __init__(self):
        self.queue = deque()
        self._wake = threading.Event()

    def put(self, item, *, wake=True):
        self.queue.append(item)
        if wake:
            self._wake.set()

    def take(self, timeout):
        self._wake.wait(timeout)
        self._wake.clear()
        items = []
        while self.queue:
            items.append(self.queue.popleft())
        return items


def _runs(blocks):
    """Contiguous (first, pcm) blocks joined, in order; a hole starts a new run."""
    runs = []
    for first, pcm in blocks:
        if runs and runs[-1][1] == first:
            runs[-1][1] += len(pcm)
            runs[-1][2].append(pcm)
        else:
            runs.append([first, first + len(pcm), [pcm]])
    return [(first, np.concatenate(parts)) for first, _, parts in runs]


# A USB sound card moves its audio in 1 ms frames, so its stamps say nothing
# finer about loss; a real step outlasts the wander of a few late ones.
_ADC_STEP_S = 0.001
_ADC_HOLD_S = 0.02


class AdcClock:
    def __init__(self, rate):
        self.rate = rate
        self.position = 0
        self.origin = None
        self.alsa_loss = None
        self._adc_ahead = None
        self._adc_frames = 0
        self._adc_previous = None
        self._adc_fit = None
        self._adc_anchors = []
        self._adc_stride = 1
        self._adc_seen = 0
        self._adc_residuals = deque(maxlen=64)
        self._adc_step = None  # (sign, samples held, smallest error, overflow reported) of an unconfirmed step
        self._adc_monotonic = None
        self._adc_facts = {}
        self._timing = None

    def push(self, first_sample, pcm, *, timing=None):
        self._timing = timing
        if not len(pcm):
            return
        if self.origin is None:
            self.origin = first_sample
        self.position = first_sample + len(pcm)

    def timing(self):
        return dict(self._timing or {})

    def push_adc(self, pcm, times, *, overflow=False, captured_at=None, missing=0,
                 measured=False):
        """Place ADC samples on the source clock; unknown loss has a lower bound of one.

        With measured loss the producer supplies the full gap in missing.
        Independent ALSA clocks use the same confirmation window as the card.
        Other clocks retain their own stamp fit. Unless the host
        reports an overflow or the ring a drop, a step counts once it exceeds
        `_ADC_STEP_S` and the stamps have kept it for `_ADC_HOLD_S`, and is
        placed at the block that confirms it. Stamps that stay behind move the
        clock fit and lose nothing.

        `times` is None where the host's stamps carry no converter time: blocks
        are then contiguous and only a reported overflow is loss.
        Otherwise it may be an owned copy of the callback stamp fields, exposing
        inputBufferAdcTime and currentTime; captured_at stays callback wall time
        even when the producer defers this work to its reader.
        `missing` counts frames discarded by the capture ring before this block.
        """
        adc = getattr(times, 'inputBufferAdcTime', None)
        current = getattr(times, 'currentTime', None)
        facts = self._adc_facts
        if measured:
            self._adc_ahead = None
        elif self.alsa_loss is not None:
            self._adc_frames += missing
            if adc is not None:
                ahead = adc - self._adc_frames / self.rate
                missing += self.alsa_loss.update(ahead, self._adc_ahead, self._adc_frames,
                                                 len(pcm), overflow)
                # The first stamp supplies a baseline but cannot measure a gap.
                measured = self._adc_ahead is not None
                self._adc_ahead = ahead
            self._adc_frames += len(pcm)
        first = self.position + missing
        rate = facts.get('measured_rate', self.rate)
        confirmed = unknown = False
        # CoreAudio raises the overflow flag a few blocks after a stall the
        # converter's stamps have already placed, and on stalls that lost
        # nothing (two per session on the FTDX10's codec). Where the stamps
        # judge the block, the flag adds no loss of its own.
        judged = adc is not None and self._adc_previous is not None
        if measured or self.alsa_loss is not None:
            self._adc_step = None
        elif judged:
            _, count = self._adc_previous
            fit_adc, fit_sample = self._adc_fit
            error = fit_sample + (adc - fit_adc) * rate - first
            spread = _adc_spread(self._adc_residuals)
            # A flagged block has lost whatever the stamps say beyond rounding.
            tolerance = 2. if overflow else max(2., count / 8, 3 * spread)
            if (overflow or missing) and error > tolerance:
                first += round(error)
                self._adc_step = None
            elif abs(error) > max(tolerance, _ADC_STEP_S * self.rate):
                sign = 1 if error > 0 else -1
                held, least, flagged = 0, abs(error), overflow
                if self._adc_step is not None and self._adc_step[0] == sign:
                    held = self._adc_step[1] + count
                    least = min(least, self._adc_step[2])
                    flagged = overflow or self._adc_step[3]
                if held < _ADC_HOLD_S * self.rate:
                    self._adc_step = sign, held, least, flagged
                else:
                    # Lost samples leave the card's clock where it was, so the
                    # fit stands and what the smallest error left out still
                    # shows. Moving it onto one stamp would hide a second loss.
                    self._adc_step, confirmed = None, True
                    if sign > 0:
                        first += round(least)
                    else:
                        # Stamps that step back cannot measure a loss the host reports.
                        unknown = flagged
                        self._adc_fit = fit_adc, fit_sample + least
                        self._adc_anchors.clear()
                        self._adc_seen, self._adc_stride = 0, 1
            else:
                self._adc_step = None
                if not overflow:
                    self._adc_residuals.append(error)
        if unknown or overflow and not measured and not judged and first <= self.position and self.origin is not None:
            facts.setdefault('uncertain', dict(from_sample=self.position,
                                              reason='input loss length unknown'))
            first = max(first, self.position + 1)
        if adc is None:
            self._adc_previous = self._adc_fit = None
            self._adc_anchors.clear()
            self._adc_seen, self._adc_stride = 0, 1
            self._adc_residuals.clear()
            self._adc_step = None
            facts.pop('measured_rate', None)
            rate = self.rate
        else:
            new_epoch = self._adc_fit is None or (first > self.position and not confirmed
                                                 and self._adc_step is None)
            if new_epoch:
                self._adc_fit = (adc, first)
                self._adc_anchors.clear()
                self._adc_seen, self._adc_stride = 0, 1
                facts.pop('measured_rate', None)
                rate = self.rate
            if self._adc_step is None and self._adc_seen % self._adc_stride == 0:
                self._adc_anchors.append((adc, first))
                if len(self._adc_anchors) == 65:
                    self._adc_anchors = self._adc_anchors[::2]
                    self._adc_stride *= 2
                # Separated anchors measure the crystal; individual residuals
                # never correct its rate. Thinning keeps the full epoch bounded.
                if len(self._adc_anchors) >= 33 and self._adc_seen % (16 * self._adc_stride) == 0:
                    anchors = self._adc_anchors
                    separation = len(anchors) // 2
                    rate = float(np.median([(b[1] - a[1]) / (b[0] - a[0])
                        for i, a in enumerate(anchors) for b in anchors[i + separation:]
                        if b[0] > a[0]]))
                    fit_adc, fit_sample = anchors[0]
                    phase = float(np.median([n - fit_sample - (t - fit_adc) * rate
                                             for t, n in anchors]))
                    self._adc_fit = (fit_adc - phase / rate, fit_sample)
                    facts['measured_rate'] = rate
                    self._adc_residuals.clear()
                    self._adc_residuals.extend((t - self._adc_fit[0]) * rate + fit_sample - n
                                              for t, n in anchors)
            self._adc_seen += 1
            self._adc_previous = (adc, len(pcm))
            facts['adc_origin'] = self._adc_fit[0] - self._adc_fit[1] / rate
        if self.origin is None or first > self.position or confirmed or adc is not None and new_epoch:
            now = time.monotonic() if captured_at is None else captured_at
            origin = now + (adc - current if adc is not None and current is not None else 0)
            self._adc_monotonic = (origin, first, adc)
            # PortAudio and monotonic are sampled separately; no error bound is supplied.
            facts['clock_uncertainty_s'] = None
        if self._adc_monotonic is not None:
            origin, sample, anchor_adc = self._adc_monotonic
            facts['monotonic_origin'] = (
                origin + self._adc_fit[0] - anchor_adc - self._adc_fit[1] / rate
                if anchor_adc is not None and self._adc_fit is not None else origin - sample / rate)
        self.push(first, pcm, timing=dict(facts))


class Lane(AdcClock):
    """A bounded input queue and a monotonically advancing source clock."""

    def __init__(self, session, name, rate, clock, ownership, queue_s=2):
        self.session, self.name, self.clock = session, name, clock
        super().__init__(rate)
        self.ownership = ownership
        self.queue_s = queue_s
        self.consumed = 0
        self.delivered = 0
        self.dropped = 0
        self.queued = 0
        self.window_queued = 0
        self._gaps = []
        self._gap_deltas = []
        self.disabled = False
        self.ring = deque() if session.policy == 'contacts' else None
        self.writer = None
        self.family = None
        self.gap_boundary = None
        self._drop_notice = None
        self._warnings = set()
        self._reported = None
        # Producer clock facts cross into index rows only at a checkpoint.
        self._clock_default = {}
        self.row = {'rate': rate, 'clock': clock, 'source_id': _id(), 'index_id': _id(),
                    'gaps': [], 'state': 'ongoing', 'position': 0}

    # Producers append loss deltas; state owns the ordered history.
    @property
    def gaps(self):
        with self.session._state_lock:
            with self.session._input_lock:
                deltas, self._gap_deltas = self._gap_deltas, []
            for first, last in deltas:
                _gap(self._gaps, first, last)
            return self._gaps

    def _write_origin(self):
        if self.family is None or self.disabled:
            return
        origin = 'unknown' if self.origin is None else f'{self.origin:020d}'
        path = self.family.with_name(f'{self.family.stem}-o{origin}.lane')
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            facts = {k: self.row[k] for k in ('rate', 'clock', 'source_id', 'index_id')}
            facts['source'] = self.row.get('source', _relative(self.family, self.session._root))
            marker = path.open('xb')
            try:
                marker.write(json.dumps(facts).encode('utf-8'))
                marker.flush()
            except BaseException:
                marker.close()
                raise
            return marker
        except Exception as exc:
            self._origin_failure(exc)

    def _sync_origin(self, marker):
        if marker is None:
            return
        path = Path(marker.name)
        try:
            with marker:
                os.fsync(marker.fileno())
            for directory in (path.parent, path.parent.parent):
                _sync_directory(directory)
        except Exception as exc:
            self._origin_failure(exc)

    def _origin_failure(self, error):
        with self.session._state_lock:
            self.disabled = True
        self.session._enqueue(lambda: self.session.report(f'Recording {self.name} origin: {error}'))

    def _clock(self, facts):
        # The caller holds the input lock. Producer facts outrank an owner's.
        for key, value in self._clock_default.items():
            facts.setdefault(key, value)
        if self._timing is not None:
            if 'measured_rate' not in self._timing:
                facts.pop('measured_rate', None)
            facts.update(self._timing)
        return facts

    def _settle(self):
        with self.session._input_lock:
            position, origin = self.position, self.origin
            facts = self._clock({key: self.row[key] for key in _CLOCK_KEYS if key in self.row})
        self.row.pop('measured_rate', None)
        self.row.update(position=position, origin=origin, gaps=[list(g) for g in self.gaps])
        self.row.update(facts)
        if self.disabled and self.row['state'] == 'ongoing':
            self.row['state'] = 'disabled'

    def unrecorded(self):
        """Delivered samples that no finalized segment of this lane holds."""
        with self.session._within(), self.session._state_lock:
            kept = sum(b - a for row in self.session.index['segments']
                       if row.get('lane') == self.name and 'contact_id' not in row
                       and row.get('state') == 'finalized'
                       for a, b in (span['absolute'] for span in row.get('spans', ())))
            with self.session._input_lock:
                return self.delivered - kept

    def timing(self):
        """Clock facts as of the latest block, ahead of the next index snapshot."""
        with self.session._input_lock:
            return self._clock({key: self.row[key] for key in _CLOCK_KEYS if key in self.row})

    def push(self, first_sample, pcm, *, timing=None):
        """Admit PCM at a source sample; `timing` replaces the lane's published clock facts.

        An empty `pcm` publishes `timing` alone.
        """
        self._push(first_sample, pcm, acquired=False, timing=timing)

    def _push(self, first_sample, pcm, *, acquired, timing=None):
        rec = self.session
        count = len(pcm)
        block = None if rec.policy == 'off' else np.array(pcm, copy=True)
        with rec._input_lock:
            if rec._closing:
                if rec._exiting or rec._drainer_died:
                    # What an exit path or a dead drainer loses; a normal close loses nothing to count.
                    self.dropped += count
                return
            if timing is not None:
                self._timing = timing
            if not count:
                return
            first, last = int(first_sample), int(first_sample) + count
            if (not self._clock_default and 'monotonic_origin' not in self.row
                    and 'monotonic_origin' not in (self._timing or ())):
                self._clock_default = dict(monotonic_origin=time.monotonic() - first / self.rate,
                                           clock_uncertainty_s=count / self.rate)
            if self.origin is None:
                self.origin = first
                self.consumed = first
                if self.family is not None and not self.disabled:
                    rec._pcm.put(('origin', self), wake=False)
            if first < self.position:
                rec._notice(self, 'overlap', f'Recording {self.name}: overlapping input dropped')
                return
            if first > self.position and self.position != 0:
                _gap(self._gap_deltas, self.position, first)
            self.position = last
            self.delivered += count
            if rec.policy == 'off':
                self.consumed = last
                return
            queued = self.window_queued if acquired else self.queued
            capacity = max(5 * self.rate, count) if acquired else self.queue_s * self.rate
            if count + queued > capacity:
                _gap(self._gap_deltas, first, last)
                self.dropped += count
                rec._notice(self, 'overflow', f'Recording {self.name}: queue overflow; dropped blocks')
                if self._drop_notice is None:
                    self._drop_notice = [last]
                    rec._pcm.put(('advance', self, self._drop_notice))
                else:
                    self._drop_notice[0] = last
                return
            if acquired:
                self.window_queued += count
            else:
                self.queued += count
            self._drop_notice = None
            rec._pcm.put(('window' if acquired else 'pcm', self, first, block),
                         wake=acquired or self.queued >= _DRAIN_INTERVAL * self.rate)


class RecordingSession:
    """A PCM drainer, a storage worker, and a publisher of what is visible; producers queue lane origins."""

    # State -> input or job queue; neither takes state in return. Publication
    # is storage-only and never nests with state, input or the job queue. The
    # reader index has its own lock, taken before state, so storage holding
    # publication never delays what a barrier shows.
    def __init__(self, policy, directory, *, source='default', report=print,
                 publish=None, clock=time.monotonic, disk_usage=shutil.disk_usage, attached_children=True):
        if policy not in POLICIES:
            raise ValueError('Invalid recording policy')
        self.policy, self.directory = policy, Path(directory).absolute()
        # Contact recordings nest deep enough under a station data directory to
        # pass MAX_PATH, so every file operation goes through the extended form.
        self._root = _absolute(self.directory)
        self.report, self.publish = report, publish
        self.clock, self.disk_usage = clock, disk_usage
        self.lanes = {}
        self._reserved = set()
        self.contacts = {}
        self._active_contacts = {}
        self._child_controls = []
        self.index = {'policy': policy, 'source': source, 'lanes': {}, 'contacts': {}, 'segments': []}
        self._input_lock = _HeldLock()
        self._state_lock = threading.RLock()
        # Threads inside the recorder's own ending or lane setup, which a signal handler's seal
        # on the same thread must not reenter: they may hold or have released what it needs.
        self._inside = {}
        self._publication_lock = threading.Lock()
        self._index_lock = threading.Lock()
        self._snapshot = None
        self._snapshot_generation = 0
        self._prepared_snapshot = None
        self._seals = {}
        self._finished = []
        self._stale = False
        self._snapshot_due = float('-inf')
        self._closing = self._closed = self._resealed = self._waited = False
        self._check_at = self._warn_at = float('-inf')
        self._space_pending = False
        self._jobs = deque()
        self._storage_condition = threading.Condition()
        self._queued_descriptors = 0
        self._deferred = deque()
        self._storage_stop = False
        self._faults = set()
        self._lock = None
        # No header is still owed: no writer opens again (`_ended`) and `_seals` is empty.
        # Not `_sealed`, the storage step.
        self._seal_done = threading.Event()
        # The session ends once, by close ('close': the drainer's or close's own) or by an exit
        # path's emergency ('exit'), claimed under state before any of its writes, which let other
        # threads take state. `_ended` is set once that end has run; an emergency that fails ends too.
        self._ending = None
        self._ended = threading.Event()
        self._drainer_died = False
        self._exiting = False
        # Close has decided it owns the end: an 'off' seal no longer takes it over.
        self._close_committed = False
        # recording.lock is released; nothing publishes the index after it.
        self._released = False
        self._exit = None
        self._seal_failure = None
        self._headers_writing = 0
        if policy != 'off':
            self._pcm, self._visible = _Inbox(), _Inbox()
            self._visible_thread = threading.Thread(target=self._show, name='recording-visible', daemon=True)
            self._visible_thread.start()
            self._start_storage()
            try:
                self._storage_call(self._reserve_index)
            except Exception as exc:
                self._enqueue(lambda error=exc: self.report(f'Recording index: {error}'))
            self._pcm_thread = threading.Thread(target=self._drain, name='recording-pcm', daemon=True)
            self._pcm_thread.start()
        elif self._root.is_dir():
            self.index.update(load_recording_index(self._root, report=self.report))
        for fd in control_fds() if attached_children else ():
            ChildControlSender(os.dup(fd), report=report).bind(self, anchors={})
        _OPEN.add(self)

    def _reserve_index(self):
        # The lock before recovery reads or repairs anything: readers then see a live session.
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_directory(self._root, self.report) or False
        recovered = load_recording_index(self._root, report=self.report, held=bool(self._lock))
        if 'exit' in recovered:
            recovered.setdefault('exits', []).append(recovered.pop('exit'))
        with self._state_lock:
            self.index.update(recovered)
        self._save()
        self._flush_index()

    def _storage_call(self, fn):
        finished, errors = threading.Event(), []
        def run():
            try:
                fn()
                self._flush_index()
            except Exception as exc:
                errors.append(exc)
            finally:
                finished.set()
        self._enqueue(run)
        if not wait_until(finished.wait, time.monotonic() + 30):
            raise TimeoutError('Recording storage operation timed out')
        if errors:
            raise errors[0]

    def _publish_io(self, fn):
        with self._publication_lock:
            return fn()

    def _queue_publication(self, fn):
        self._enqueue(lambda: self._publish_io(fn))

    def _save(self):
        with self._state_lock:
            if self.policy == 'off' and not self.contacts:
                return
            self._stale = False
            self._snapshot_due = time.monotonic() + _INDEX_INTERVAL
            wake = self._snapshot is None
            self._snapshot_generation += 1
            self._snapshot = True
            if wake and self.policy != 'off':
                self._visible.put(None)

    def _take_snapshot(self):
        for lane in self.lanes.values():
            lane._settle()
        for contact in self._active_contacts.values():
            self._reconcile(contact)
        self._audio_states()
        return deepcopy(self.index)

    def _touch(self):
        self._stale = True

    def _flush_index(self, *, wait=False, timeout=-1):
        """Publish the latest snapshot for readers: a cache, replaced whole and never synced.

        False if the index lock was not had within `timeout`.
        """
        # Taken and written under one lock, so a later snapshot is never overwritten by an earlier.
        until = None if timeout < 0 else time.monotonic() + timeout
        if not self._index_lock.acquire(timeout=timeout):
            return False
        try:
            if self._released:
                return True
            if not self._state_lock.acquire(timeout=-1 if until is None else max(0., until - time.monotonic())):
                return False
            try:
                prepared, self._prepared_snapshot = self._prepared_snapshot, None
                snapshot = None
                if self._snapshot is not None:
                    if prepared is not None and prepared[0] == self._snapshot_generation:
                        snapshot = prepared[1]
                    else:
                        snapshot = self._take_snapshot()
                self._snapshot = None
            finally:
                self._state_lock.release()
            if snapshot is None:
                return True
            try:
                self._root.mkdir(parents=True, exist_ok=True)
                if self._lock is None:
                    # Taken once, before any writer opens: the first index publishes before streams exist.
                    self._lock = _lock_directory(self._root, self.report) or False
                _publish_json(self._root / 'recording.json', snapshot)
            except Exception:
                with self._state_lock:
                    if self._snapshot is None:
                        self._snapshot = True
                raise
            return True
        finally:
            self._index_lock.release()

    def _show(self):
        """Publish the index, then run the barrier callbacks it covers; storage never holds either."""
        _background(self._report)
        with gil.joined():
            next_snapshot = 0.
            while True:
                items = self._visible.take(None)
                while all(fn is None for fn in items) and not self._closing:
                    delay = next_snapshot - time.monotonic()
                    if delay <= 0:
                        break
                    items.extend(self._visible.take(delay))
                for fn in [self._flush_index, *items]:
                    if fn is _STOP:
                        return
                    if fn is not None:
                        try:
                            fn()
                        except Exception as exc:
                            self._storage_fault(exc, f'Recording storage: {exc}')
                next_snapshot = time.monotonic() + min(.25, _INDEX_INTERVAL)

    def _shown(self):
        """Wait until readers see everything saved so far; only before live audio."""
        shown = threading.Event()
        self._visible.put(shown.set)
        if not wait_until(shown.wait, time.monotonic() + 30):
            raise TimeoutError('Recording index publication timed out')

    def _notice(self, lane, kind, message):
        if kind in lane._warnings:
            return
        lane._warnings.add(kind)
        self._start_storage()
        def deliver():
            try:
                self.report(message)
            finally:
                with self._input_lock:
                    lane._warnings.discard(kind)
        self._enqueue(deliver)

    def _start_storage(self):
        if not hasattr(self, '_storage_thread'):
            self._storage_thread = threading.Thread(target=self._storage, name='recording-store', daemon=True)
            self._storage_thread.start()

    def stream(self, name, *, rate, clock, ownership=None, queue_s=2):
        """A lane whose producer may run `queue_s` seconds ahead of the drainer before blocks drop."""
        if rate <= 0 or int(rate) != rate:
            raise ValueError('Recording rate must be a positive integer')
        with self._within():
            # The name is held from here until the lane is listed, so a refused
            # caller makes no files and a racing one cannot share them.
            with self._state_lock:
                if self._closing:
                    raise ValueError('Recording session is closing')
                if name in self.index['lanes'] or name in self._reserved:
                    raise ValueError(f'Duplicate recording lane {name}')
                self._reserved.add(name)
            try:
                lane = self._new_lane(name, rate, clock, ownership, queue_s)
            finally:
                with self._state_lock:
                    self._reserved.discard(name)
            if self.policy != 'off':
                self._save()
        if self.policy != 'off':
            try:
                self._shown()
            except Exception as exc:
                self._enqueue(lambda error=exc: self.report(f'Recording index: {error}'))
        return lane

    def _new_lane(self, name, rate, clock, ownership, queue_s=2):
        """A reserved lane's files, made before any other thread sees it, then the lane listed."""
        lane = Lane(self, name, rate, clock, ownership, queue_s)
        failed = marker = None
        if self.policy != 'off':
            path = ownership.base if ownership is not None else self._root / _id() / 'receive.wav'
            lane.family = path.with_name(_lane_stem(name, path.stem) + '.wav')
            if ownership is None:
                path = lane.family
            lane.row['source'] = _relative(path, self._root)
            marker = lane._write_origin()
            lane._sync_origin(marker)
        if self.policy == 'everything':
            try:
                lane.writer = self._writer(lane, path)
            except Exception as exc:
                failed = exc
        # The drainer may be copying the index for another lane's blocks.
        with self._state_lock:
            # Close may have begun meanwhile; its seals would never reach this lane.
            closing = self._closing
            if not closing:
                self.lanes[name] = lane
                self.index['lanes'][name] = lane.row
                if failed is not None:
                    self._failure(lane, failed, lane.consumed, lane.consumed)
                    if not lane.disabled:
                        lane.disabled = True
                        lane.row['state'] = 'failed'
        if closing:
            if lane.writer is not None:
                lane.writer.close()
            if marker is not None:
                Path(marker.name).unlink(missing_ok=True)
            if ownership is None and lane.family is not None:
                with suppress(OSError):
                    lane.family.parent.rmdir()
            raise ValueError('Recording session is closing')
        return lane

    def begin(self, contact_id, positions, *, provisional=False, **metadata):
        self._control('begin', contact_id, dict(positions), provisional, deepcopy(metadata))
        for child in self._child_controls:
            child.send(dict(op='begin', contact_id=contact_id, positions=positions, provisional=provisional))

    def end(self, contact_id, positions, *, keep=True, reason='disconnect', decided=None, **metadata):
        self._control('end', contact_id, dict(positions), keep, reason, deepcopy(metadata))
        if decided is not None:
            self._control('decided', decided)
        for child in self._child_controls:
            child.send(dict(op='end', contact_id=contact_id, positions=positions, keep=keep, reason=reason))

    def enrich(self, contact_id, **metadata):
        self._control('enrich', contact_id, deepcopy(metadata))

    def state(self, lane, sample, *, clock_generation=0, **changes):
        """Order decoder state changes with PCM on one lane's source clock."""
        self._control('state', lane, dict(sample=sample, clock_generation=clock_generation,
                                        **deepcopy(changes)))

    def _state_change(self, name, change):
        lane = self.lanes[name]
        if getattr(lane, 'context_generation', change['clock_generation']) != change['clock_generation']:
            lane.context_initial, lane.context_history = {}, []
        lane.context_generation = change['clock_generation']
        history = getattr(lane, 'context_history', [])
        history.append(change)
        cutoff = change['sample'] - 60 * lane.rate
        initial = getattr(lane, 'context_initial', {})
        while history and history[0]['sample'] < cutoff:
            old = history.pop(0)
            if old['clock_generation'] != initial.get('clock_generation'):
                initial = {}
            initial.update(old)
        lane.context_initial, lane.context_history = initial, history
        for contact in self.contacts.values():
            if not contact['done'] and name in contact['refs']:
                ctx = contact['row'].setdefault('context', {})
                ctx.setdefault('lane_states', {}).setdefault(name, {}).setdefault('changes', []).append(deepcopy(change))
                primary = 'rx' if 'rx' in contact['refs'] else next(iter(contact['refs']))
                if name == primary:
                    ctx.setdefault('changes', []).append(deepcopy(change))

    def after_pending(self, fn):
        self._control('barrier', fn)

    def _control(self, *args):
        with self._input_lock:
            if self._closing:
                return
            if self.policy == 'off':
                self._start_storage()
                self._enqueue(lambda: self._metadata_control(*args))
            else:
                for lane in self.lanes.values():
                    lane._drop_notice = None
                self._pcm.put(args)

    def _metadata_control(self, action, *args):
        publish = None
        with self._state_lock:
            if action == 'begin':
                self._begin(*args)
            elif action == 'end':
                publish = self._end(*args)
            elif action == 'enrich':
                contact_id, metadata = args
                if contact_id in self.contacts:
                    self.contacts[contact_id]['row'].update(metadata)
            elif action == 'state':
                self._state_change(*args)
            self._save()
        self._flush_index(wait=True)
        if publish is not None:
            self._publish(publish)
        if action == 'barrier':
            args[0]()
        elif action == 'decided':
            args[0]()

    def _enqueue(self, fn, *, descriptor=False):
        with self._storage_condition:
            self._jobs.append((fn, descriptor))
            self._storage_condition.notify()

    def _report(self, message):
        try:
            self.report(message)
        except Exception:
            pass

    def _storage_fault(self, exc, message):
        # A full disk fails every index write after it; the first one says so.
        code = getattr(exc, 'errno', None)
        if code is None or code not in self._faults:
            self._faults.add(code)
            self._report(message)

    def report_later(self, message):
        self._start_storage()
        self._enqueue(lambda: self._report(message))

    def _storage(self):
        _background(self._report)
        with gil.joined():
            self._store_jobs()

    def _store_jobs(self):
        while True:
            with self._storage_condition:
                self._storage_condition.wait_for(lambda: self._jobs or self._storage_stop, timeout=1)
                if not self._jobs:
                    if self._storage_stop:
                        return
                    continue
                fn, descriptor = self._jobs.popleft()
                if descriptor:
                    self._queued_descriptors -= 1
            for step in (fn, self._refill) if descriptor else (fn,):
                try:
                    step()
                except Exception as exc:
                    self._storage_fault(exc, f'Recording storage: {exc}')

    def _drain(self):
        try:
            with gil.joined():
                self._drain_blocks()
        except BaseException as exc:
            # Nothing is written after this, so nothing more is admitted; seal and close seal inline.
            self._closing = True
            self._drainer_died = True
            where = ', '.join(f'{lane.name} at {lane.consumed}' for lane in list(self.lanes.values()))
            self.report_later(f'RECORDING STOPPED -- {type(exc).__name__}: {exc}; recorded through {where}')

    def _drain_blocks(self):
        while True:
            pending, barriers = {}, []
            items = self._pcm.take(_DRAIN_INTERVAL)
            # Admission bounds what waits for the drainer, so a slow write never
            # counts against the next blocks. The drainer takes again only once
            # it has written all it took, which held no more than the bound: per
            # lane, admitted PCM not yet written stays under twice it.
            taken, room = {}, {}
            for item in items:
                if item[0] in ('pcm', 'window'):
                    room[item[1]] = room.get(item[1], 0) + len(item[3])
                if item[0] == 'pcm':
                    taken[item[1]] = taken.get(item[1], 0) + len(item[3])
            if taken:
                with self._input_lock:
                    for lane, samples in taken.items():
                        lane.queued -= samples
            self._make_room(room)
            for item in items + [None]:
                if item is not None and item[0] == 'pcm':
                    pending.setdefault(item[1], []).append(item[2:])
                    continue
                if item is not None and item[0] == 'origin':
                    lane = item[1]
                    marker = lane._write_origin()
                    if marker is not None:
                        self._enqueue(lambda lane=lane, marker=marker: lane._sync_origin(marker))
                    continue
                if item is not None and item[0] == 'barrier':
                    # Answered once the pass's PCM is written, so a barrier only
                    # sees more and never splits a run: a pass costs each lane
                    # one write however many barriers it holds.
                    barriers.append(item[1])
                    continue
                # Lanes are independent, so each lane's PCM is joined up to the
                # next control item and the control item still sees all of it.
                for lane, blocks in pending.items():
                    try:
                        runs = _runs(blocks)
                    except Exception:
                        runs = blocks  # joining is an economy; each block still stands alone
                    for first, block in runs:
                        self._handle('pcm', lane, first, block)
                pending.clear()
                if item is None:
                    break
                action = self._handle(*item)
                if action == 'close':
                    self._flush_writers()
                    self._publish_finished()
                    self._answer(barriers)
                    return
                if action == 'emergency':
                    # Its save woke the publisher, and the seal flushes once it sees the headers done.
                    self._answer(barriers)
                    return
            self._flush_writers()
            self._publish_finished()
            if barriers:
                self._answer(barriers)
            elif self._stale and time.monotonic() >= self._snapshot_due:
                try:
                    with self._state_lock:
                        if self._snapshot is None:
                            self._save()
                            self._prepared_snapshot = (self._snapshot_generation, self._take_snapshot())
                except Exception as exc:
                    self._enqueue(lambda error=exc: self.report(f'Recording: {error}'))

    def _answer(self, barriers):
        """Every admitted block before these barriers is written and flushed: show it, then call them."""
        try:
            self._save()
        except Exception as exc:
            self._enqueue(lambda error=exc: self.report(f'Recording: {error}'))
        for fn in barriers:
            self._visible.put(fn)

    def _handle(self, action, *args):
        try:
            with self._state_lock:
                if action == 'seal':
                    self._seal_writers()
                elif action == 'close':
                    if not (self._resealed or self._waited) and any(
                            c['waiting'] for c in self.contacts.values() if not c['done']):
                        # Their candidate-ready posts are already on the storage queue: one more hop
                        # resumes that audio into open segments, which the reseal round then stores.
                        self._waited = True
                        self._enqueue(lambda: self._enqueue(self._settled))
                        action = 'waited'
                    elif not self._resealed and self._seal_writers():
                        # A candidate resumed or activated after the seal opened these;
                        # they store before close as settle arranged for the rest.
                        self._resealed = True
                        self._enqueue(lambda: self._enqueue(self._settled))
                        action = 'resealed'
                    else:
                        self._close_end()
                elif action == 'ready':
                    self._activate(*args)
                elif action == 'candidate-ready':
                    self._resume_candidate(*args)
                elif action == 'emergency':
                    self._emergency(args[0])
                if action in ('pcm', 'window'):
                    lane, first, block = args
                    try:
                        self._consume(lane, first, block)
                    finally:
                        if action == 'window':
                            with self._input_lock:
                                lane.window_queued -= len(block)
                elif action == 'advance':
                    lane, notice = args
                    with self._input_lock:
                        last = notice[0]
                        if lane._drop_notice is notice:
                            lane._drop_notice = None
                    self._break_lane(lane, lane.consumed, last)
                    lane.consumed = max(lane.consumed, last)
                    self._update_contacts(lane)
                elif action == 'begin':
                    self._begin(*args)
                elif action == 'end':
                    self._end(*args)
                elif action == 'enrich':
                    contact_id, metadata = args
                    if contact_id in self.contacts:
                        self.contacts[contact_id]['row'].update(metadata)
                elif action == 'state':
                    self._state_change(*args)
                elif action == 'settle':
                    # Storage work queued before this (candidate preparation,
                    # authorizations) posts its results back here, ahead of close.
                    # The seals queue their segments' stores only as they run, so
                    # close follows one hop later: a contact that finishes at close
                    # then sees its segments stored. Segments the queue bound left
                    # pending are stored on that hop too, or its coverage freezes them
                    # pending.
                    self._enqueue(lambda: self._enqueue(self._settled))
                elif action == 'decided':
                    args[0]()
                if action in ('pcm', 'window', 'advance'):
                    self._touch()
                else:
                    self._save()
        except Exception as exc:
            self._enqueue(lambda error=exc: self.report(f'Recording: {error}'))
            if action in ('pcm', 'window'):
                self._lost(args[0], args[1] + len(args[2]))
        return action

    def _seal_writers(self):
        """Hand every open segment to storage; True if any was open."""
        opened = False
        for lane in list(self.lanes.values()):
            for writer in (lane.writer, *(c['writers'].get(lane.name) for c in self.contacts.values())):
                if writer is None:
                    continue
                opened = opened or writer._wav is not None
                try:
                    writer.seal()
                except Exception as exc:
                    coverage = next(reversed(writer.coverage.values()), None)
                    if coverage is not None:
                        self._failure(lane, exc, *coverage['actual'])
        return opened

    def _make_room(self, samples):
        """Before a pass writes anything, seal each segment its PCM would overflow, so a rollover costs no write.

        A provisional contact keeps the capacity grid: its segment names are
        authorized before they exist, and a name chosen here could not be.
        """
        with self._state_lock:
            for lane, count in samples.items():
                writers = [lane.writer, *(c['writers'].get(lane.name) for c in list(self._active_contacts.values())
                                          if not c['provisional'] and not c['done'])]
                for writer in writers:
                    if writer is None:
                        continue
                    try:
                        writer.make_room(count)
                    except Exception as exc:
                        coverage = next(reversed(writer.coverage.values()), None)
                        if coverage is not None:
                            self._failure(lane, exc, *coverage['actual'])

    def _flush_writers(self):
        """Each open segment's PCM and journal out to the OS: one write and one journal chunk per drainer pass."""
        with self._state_lock:
            writers = [(lane, writer) for lane in self.lanes.values()
                       for writer in (lane.writer, *(c['writers'].get(lane.name) for c in list(self._active_contacts.values())))
                       if writer is not None and writer._wav is not None]
        for lane, writer in writers:
            try:
                writer.flush()
            except Exception as exc:
                with self._state_lock:
                    coverage = next(reversed(writer.coverage.values()), None)
                    bounds = coverage['actual'] if coverage is not None else (lane.consumed,) * 2
                    self._failure(lane, exc, *bounds)
                    if coverage is not None:
                        # The live index claims only what the file holds.
                        end = min(bounds[1], bounds[0] + writer._written)
                        coverage['actual'][1] = end
                        coverage['spans'] = [dict(s, absolute=[s['absolute'][0], min(s['absolute'][1], end)])
                                             for s in coverage['spans'] if s['absolute'][0] < end]
                    # Sealed like a hole: the segment goes partial and the next pass starts afresh.
                    try:
                        writer.seal()
                    except Exception as error:
                        self._failure(lane, error, *bounds)

    def _publish_finished(self):
        """Contacts finished this pass, published once their PCM is written and any write failure is in their gaps."""
        if not self._finished:
            return
        with self._state_lock:
            finished, self._finished = self._finished, []
            try:
                self._save()
                self._audio_states()
            except Exception as exc:
                self._enqueue(lambda error=exc: self.report(f'Recording: {error}'))
        for contact in finished:
            self._enqueue(lambda c=contact: self._publish(c))

    def _lost(self, lane, last):
        """A block the drainer could not consume still advanced its source clock."""
        try:
            with self._state_lock:
                self._break_lane(lane, lane.consumed, last)
                lane.consumed = max(lane.consumed, last)
                self._update_contacts(lane)
                self._save()
        except Exception as exc:
            self._enqueue(lambda error=exc: self.report(f'Recording: {error}'))

    def _check_space(self):
        try:
            self._space()
        finally:
            with self._state_lock:
                self._space_pending = False

    def _space(self):
        now = self.clock()
        if now - self._check_at < 60:
            return
        self._check_at = now
        try:
            free = self.disk_usage(self._root).free
        except OSError as exc:
            self.report(f'Recording space check: {exc}')
            return
        with self._state_lock:
            threshold = max(2 << 30, sum(l.rate * 2 * 7200 for l in self.lanes.values() if not l.disabled))
        if free < threshold and now - self._warn_at >= 600:
            self._warn_at = now
            self.report(f'Recording space low: {free} bytes available; threshold {threshold}')

    def _writer(self, lane, path, contact=None):
        ownership = lane.ownership if contact is None else None
        writer = wav.SegmentedWriter(path, rate=lane.rate, ownership=ownership,
                                     defer_finalize=True, publication=self._queue_publication,
                                     # An unowned segment list is a reader cache, shown
                                     # with the index; owned metadata stays with storage.
                                     listing=self._visible.put if ownership is None else None,
                                     sealing=lambda p, seal: self._hand_off(lane, writer, p, seal),
                                     sample_clock=True,
                                     sample_stem=lane.family.stem if contact is None else None,
                                     # Every writer failure is raised into _failure, which reports it.
                                     report=lambda message: None,
                                     started=contact['started'] if contact else None,
                                     closed=lambda p: self._segment(lane, writer, p, contact),
                                     writing=self._unlocked)
        writer.coverage = {}
        if contact is None:
            lane.row['expected'] = []
        return writer

    @contextmanager
    def _unlocked(self):
        """A segment's disk write, with the state lock released however deeply the drainer holds it.

        Only the drainer opens, flushes or seals a segment, and it writes only
        between changes to what the lock guards: coverage, spans, `_seals` and
        the index are never mid-change while storage, publication or a new
        stream take the lock here. Input is never held across a write, so the
        lock order stays state then input.
        """
        lock = self._state_lock
        if not lock._is_owned():
            yield
            return
        held = lock._release_save()  # as Condition.wait releases its RLock
        try:
            yield
        finally:
            lock._acquire_restore(held)

    def _hand_off(self, lane, writer, path, seal):
        """A closed segment's samples are all in its file; storage writes its header."""
        # The drainer holds state and writes nothing between this and _segment
        # (wav._finish), so _segment records the descriptor before _sealed can look.
        with self._state_lock:
            self._seals[path] = [lane, writer, seal]
            if self._exit is not None:
                # The process is ending: the header now, not behind a store that may never run.
                self._sealed(path)
                return
        self._enqueue(lambda: self._sealed(path))

    def _sealed(self, path):
        # Storage, the emergency and a seal after the drainer stopped all claim here, so each header is written once.
        with self._state_lock:
            claimed = self._seals.pop(path, None)
            if claimed is None:
                return
            self._headers_writing += 1
        lane, writer, seal, *recorded = claimed
        try:
            seal()
            error = None
        except Exception as exc:
            error = exc
        finally:
            with self._state_lock:
                if error is not None and self._exiting:
                    self._seal_failure = self._seal_failure or error
                self._headers_writing -= 1
                self._check_sealed()
        if not recorded:
            if error is not None:
                raise error
            return
        descriptor, contact = recorded
        with self._state_lock:
            if error is not None:
                writer.error = writer.error or error
                self._failure(lane, error, *(descriptor['actual'] or (lane.consumed,) * 2))
                descriptor['state'] = 'partial'
            elif descriptor['state'] == 'sealing':
                descriptor['state'] = 'pending'
            self._save()
        self._dispose(lane, path, writer, contact, descriptor)

    def _segment(self, lane, writer, path, contact):
        descriptor = writer.coverage.get(path, {'source': _relative(path, self._root),
                                               'actual': None, 'spans': []})
        # Until storage has written its header, a handed-off segment is neither stored nor sealed.
        sealing = self._seals.get(path)
        descriptor.update(lane=lane.name, samples=writer._written, rate=lane.rate,
                          source_id=lane.row['source_id'], index_id=lane.row['index_id'],
                          capture_state=lane.row.get('capture_state', 'finalized'),
                          state='partial' if writer._segment_failed else 'sealing' if sealing else 'pending')
        if contact is not None:
            descriptor['contact_id'] = contact['row']['id']
        if path in writer._staged:
            descriptor['pending_source'] = _relative(writer._staged[path], self._root)
        with self._state_lock:
            self.index['segments'].append(descriptor)
            self._save()
            if sealing is not None:
                sealing += [descriptor, contact]
                return
        self._dispose(lane, path, writer, contact, descriptor)

    def _dispose(self, lane, path, writer, contact, descriptor):
        job = (descriptor, path, writer)
        if descriptor['state'] == 'partial':
            if descriptor['actual'] is not None:
                with self._state_lock:
                    _gap(lane.gaps, *descriptor['actual'])
            if contact is not None and contact['provisional']:
                contact['retention_error'] = True
            return
        if contact is not None and contact['provisional']:
            if contact['decision'] is False:
                return
            if not contact.get('kept'):
                return
            self._admit(job)
        else:
            self._admit(job)

    def _admit(self, job):
        with self._state_lock:
            # Behind a deferred segment, a newer one waits its turn too.
            if self._deferred or not self._queue_store(job):
                self._deferred.append(job)
            else:
                self._save()

    def _queue_store(self, job):
        with self._storage_condition:
            # Exit sealing cannot wait for daemon storage; recovery owns the remaining PCM.
            if self._exiting or self._queued_descriptors >= 8:
                return False
            self._queued_descriptors += 1
            job[0]['state'] = 'storing'
            self._enqueue(lambda: self._store(job), descriptor=True)
        return True

    def _refill(self):
        with self._state_lock:
            # A store queued now could land behind settle's _settled and freeze
            # 'storing' into a closing contact; settle's _pending stores the rest.
            if self._closing:
                return
            admitted = False
            while self._deferred:
                if self._deferred[0][0]['state'] == 'pending':
                    if not self._queue_store(self._deferred[0]):
                        break
                    admitted = True
                self._deferred.popleft()
            if admitted:
                self._save()

    def _store(self, job):
        descriptor, path, writer = job
        owner = writer.owners.get(path) if writer is not None else None
        try:
            local = _local(self._root, descriptor['source'])
            if (local is None or local != _absolute(path) or
                    ('pending_source' in descriptor and
                     _local(self._root, descriptor['pending_source']) is None)):
                raise ValueError('Recording segment path is outside session ownership')
            self._flush_index(wait=True)
            if writer is not None and writer._ownership is not None and owner is None:
                raise ValueError('Recording segment ownership is unavailable')
            with wave.open(str(path), 'rb') as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) != (
                        1, 2, descriptor['rate'], descriptor['samples']):
                    raise ValueError('Incomplete or mismatched recording PCM')
                remaining = descriptor['samples'] * 2
                while remaining:
                    data = audio.readframes(min(65536, remaining // 2))
                    if not data:
                        raise ValueError('Truncated recording PCM')
                    remaining -= len(data)
            facts = self._publish_io(lambda: wav.store(path, ownership=owner))
            if descriptor['actual'] is not None:
                facts.update(start_stream_sample=descriptor['actual'][0],
                             end_stream_sample=descriptor['actual'][1])
            state = ('finalized' if facts.get('sha256') and
                     descriptor.get('capture_state', 'finalized') == 'finalized' else 'partial')
            if owner is None:
                self._publish_io(lambda: wav._write_json(path.with_suffix('.json'), facts | {'capture_state': state,
                                    'samples': descriptor['samples'], 'samplerate': descriptor['rate']}))
            else:
                from hfmodem.core.capture_identity import audio_metadata
                prior = audio_metadata(path)
                self._publish_io(lambda: owner.sidecar.update({k: v for k, v in prior.items()
                                      if k not in owner.audio.record and k not in ('metadata_version', 'previous_sha256')}
                                     | facts | {'capture_state': state}))
            with self._state_lock:
                contact = self.contacts.get(descriptor.get('contact_id'))
                if state != 'finalized' and contact is not None and contact['provisional']:
                    contact['retention_error'] = True
                descriptor.pop('pending_source', None)
                descriptor.update(facts, state=state,
                                  source=_relative(path.with_name(facts['wav']), self._root))
                self._save()
            self._flush_index(wait=True)
            if contact is not None:
                self._release_contact(contact)
        except Exception as exc:
            self._storage_fault(exc, f'Recording storage {path}: {exc}')
            with self._state_lock:
                descriptor['state'] = 'partial'
                contact = self.contacts.get(descriptor.get('contact_id'))
                if contact is not None and contact['provisional']:
                    contact['retention_error'] = True
                self._save()

    def _failure(self, lane, exc, first, last):
        import errno
        with self._state_lock:
            _gap(lane.gaps, first, last)
        previous = lane._reported
        lane._reported = exc
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            if lane.disabled:
                return
            lane.disabled = True
            lane.row['state'] = 'disabled'
            self._enqueue(lambda: self.report(
                f'RECORDING STOPPED -- {lane.name}: the disk is full ({exc}); the session carries on unrecorded'))
            return
        if type(exc) is type(previous) and exc.args == previous.args:
            return
        self._enqueue(lambda: self.report(f'Recording {lane.name}: {exc}'))

    def _close_writer(self, lane, writer):
        try:
            writer.close()
        except Exception as exc:
            coverage = next(reversed(writer.coverage.values()), None)
            first, last = coverage['actual'] if coverage is not None else (lane.consumed, lane.consumed)
            self._failure(lane, exc, first, last)

    def _write(self, lane, writer, pcm, first, *, fill=False):
        try:
            writer.set_position(first)
        except Exception as exc:
            coverage = next(reversed(writer.coverage.values()), None)
            if coverage is not None:
                self._failure(lane, exc, *coverage['actual'])
            self._failure(lane, exc, first, first + len(pcm))
            return
        offset = 0
        for segment_index, path, within, count in list(writer.layout(len(pcm))):
            start, stop = first + offset, first + offset + count
            if lane.disabled:
                _gap(lane.gaps, start, stop)
                offset += count
                continue
            opened = path not in writer.coverage
            if opened:
                writer.coverage[path] = {'source': _relative(path, self._root),
                                        'actual': [start, start], 'spans': []}
                if writer is lane.writer:
                    lane.row['expected'].append(writer.coverage[path])
            coverage = writer.coverage[path]
            coverage['actual'][1] = stop
            spans = coverage['spans']
            if not fill:
                if spans and spans[-1]['absolute'][1] == start:
                    spans[-1]['absolute'][1] = stop
                else:
                    spans.append({'absolute': [start, stop], 'offset': within})
            # A segment's expected path reaches the index before its PCM does.
            if opened:
                self._save()
            else:
                self._touch()
            try:
                writer.queue_through(writer.samples + count)
                (writer.fill if fill else writer.writeframes)(pcm[offset:offset + count].tobytes())
                if writer._failed_index == segment_index:
                    self._failure(lane, writer.error, start, stop)
            except Exception as exc:
                bounds = coverage['actual'] if writer._failed_index == segment_index else (start, stop)
                self._failure(lane, exc, *bounds)
            offset += count

    def _break_lane(self, lane, first, last):
        if last <= first:
            return
        _gap(lane.gaps, first, last)
        # A hole ends its segment, so the files alone place every sample. One
        # within a second of the last segment's start stays in it as silence
        # the lane's gaps mark: churn stays at a segment a second and a lost
        # block costs the recording that block, never the second around it.
        close = (lane.gap_boundary is not None and first - lane.gap_boundary < lane.rate
                 and last - first <= lane.rate)
        writers = [(lane.writer, None), *((c['writers'].get(lane.name), c) for c in list(self._active_contacts.values()))]
        for writer, contact in writers:
            if writer is None or writer._wav is None:
                continue
            if close and writer.position == first and self._fillable(contact, lane, writer, last - first):
                self._write(lane, writer, np.zeros(last - first, '<i2'), first, fill=True)
                continue
            try:
                writer.seal()
            except Exception as exc:
                coverage = writer.coverage.get(writer.paths[-1])
                self._failure(lane, exc, *(coverage['actual'] if coverage else (first, last)))
        if not close:
            lane.gap_boundary = last

    def _fillable(self, contact, lane, writer, count):
        if contact is None:
            return True
        stop = contact['refs'][lane.name]['requested'][1]
        return (not contact['done'] and stop is None and lane.name not in contact['waiting']
                and (not contact['provisional'] or self._candidate_ready(contact, writer, count)))

    def _consume(self, lane, first, block):
        if not self._space_pending:
            self._space_pending = True
            self._enqueue(self._check_space)
        if first > lane.consumed:
            self._break_lane(lane, lane.consumed, first)
            lane.consumed = first
        finite = np.isfinite(block)
        if not finite.all():
            self._notice(lane, 'nonfinite', f'Recording {lane.name}: nonfinite PCM is unavailable')
            edges = np.flatnonzero(np.r_[True, finite[1:] != finite[:-1], True])
            for a, b in zip(edges[:-1], edges[1:]):
                if finite[a]:
                    self._consume(lane, first + int(a), block[a:b])
                else:
                    self._break_lane(lane, first + int(a), first + int(b))
                    lane.consumed = first + int(b)
                    self._update_contacts(lane)
            return
        pcm = np.round(np.clip(block, -1.0, 32767 / 32768) * 32768.0).astype('<i2')
        last = first + len(pcm)
        if lane.disabled:
            _gap(lane.gaps, first, last)
        if lane.writer is not None:
            self._write(lane, lane.writer, pcm, first)
        if self.policy == 'contacts':
            for contact in list(self._active_contacts.values()):
                if contact['done'] or lane.name not in contact['refs']:
                    continue
                self._contact_pcm(contact, lane, first, pcm)
            lane.ring.append((first, pcm))
            cutoff = last - 60 * lane.rate
            while lane.ring and lane.ring[0][0] + len(lane.ring[0][1]) <= cutoff:
                lane.ring.popleft()
            if lane.ring and lane.ring[0][0] < cutoff:
                start, data = lane.ring.popleft()
                lane.ring.appendleft((cutoff, data[cutoff - start:].copy()))
        lane.consumed = last
        self._update_contacts(lane)

    def _begin(self, contact_id, positions, provisional, metadata):
        if contact_id in self.contacts:
            return
        directory = self._root / ('contact-' + _id())
        row = {'id': contact_id, 'contact_id': contact_id, 'positions': positions, 'state': 'ongoing',
               'directory': _relative(directory, self._root), 'lanes': {},
               'provisional': provisional, **metadata}
        if 'context' not in row:
            primary = self.lanes.get('rx', next(iter(self.lanes.values()), None))
            initial = {k: v for k, v in getattr(primary, 'context_initial', {}).items()
                       if k not in ('sample', 'clock_generation')}
            row['context'] = {'initial': deepcopy(initial),
                              'changes': deepcopy(getattr(primary, 'context_history', []))}
        primary = self.lanes.get('rx', next(iter(self.lanes.values()), None))
        state = deepcopy(row['context'].get('initial', {}))
        start = positions.get(primary.clock) if primary is not None else None
        generation = getattr(primary, 'context_generation', 0)
        for change in sorted(row['context'].get('changes', []), key=lambda c: c['sample']):
            if (start is not None and change['sample'] <= start
                    and change.get('clock_generation') == generation):
                state.update(change)
        key = row.get('key')
        calls = state.get('calls', {})
        row.setdefault('protocol', key[1] if key else state.get('protocol'))
        row.setdefault('calls', {'local': key[3] if key else calls.get('local'),
                                 'peer': row.get('peer', calls.get('peer'))})
        row.setdefault('local_role', state.get('local_role'))
        contact = {'row': row, 'refs': row['lanes'], 'writers': {}, 'provisional': provisional,
                   'decision': None, 'done': False, 'directory': directory, 'lock': None,
                   'interval_states': {}, 'started': int(time.time()), 'preparing': False,
                   'buffers': {}, 'waiting': {}, 'authorized': set(), 'losses': {}}
        self.contacts[contact_id] = contact
        self._active_contacts[contact_id] = contact
        self.index['contacts'][contact_id] = row
        if self.policy == 'off':
            return
        if provisional:
            contact['preparing'] = True
            contact['candidate'] = {'candidate_id': _id(), 'contact_id': contact_id,
                                    'directory': str(self.directory / directory.name),
                                    'state': 'undecided', 'owned_files': []}
        # A pre-roll write lets stream() list a lane mid-loop.
        for lane in list(self.lanes.values()):
            if lane.clock not in positions:
                continue
            start = positions[lane.clock] - 60 * lane.rate
            available = lane.ring[0][0] if lane.ring else lane.origin
            actual = max(start, available if available is not None else positions[lane.clock])
            ref = {'kind': 'interval' if self.policy == 'everything' else 'cutout',
                   'lane': lane.name, 'rate': lane.rate, 'clock': lane.clock,
                   'source_id': lane.row['source_id'], 'index_id': lane.row['index_id'],
                   'requested': [start, None], 'actual': [actual, actual],
                   'missing_pre_roll': actual - start, 'missing_post_roll': 0,
                   'gaps': [], 'state': 'ongoing', 'segments': []}
            contact['refs'][lane.name] = ref
            ctx = row['context']
            ctx.setdefault('lanes', {}).setdefault(lane.name, {}).setdefault(
                'clock_generation', getattr(lane, 'context_generation', 0))
            ctx.setdefault('lane_states', {}).setdefault(lane.name, {
                'initial': deepcopy({k: v for k, v in getattr(lane, 'context_initial', {}).items()
                                     if k not in ('sample', 'clock_generation')}),
                'changes': deepcopy(getattr(lane, 'context_history', []))})
            if self.policy == 'contacts':
                path = directory / _id() / (_lane_stem(lane.name) + '.wav')
                ref['source'] = _relative(path, self._root)
                snapshot = [(max(first, actual), data[max(0, actual - first):].copy())
                            for first, data in lane.ring if first + len(data) > actual]
                if provisional:
                    contact['buffers'][lane.name] = {'pre': snapshot, 'live': [], 'samples': 0}
                    capacity = max(1, wav.SEGMENT_SAMPLES * lane.rate // 48000)
                    spans = []
                    for first, data in snapshot:
                        _gap(spans, first, first + len(data))
                    for first, last in spans or [(lane.consumed, lane.consumed)]:
                        self._candidate_paths(contact, path, lane.rate, capacity, 0,
                                              last - first + 2 * capacity, origin=first)
                else:
                    self._open_contact_lane(contact, lane, snapshot)
            else:
                ref['source'] = lane.row['source']
        self._reconcile(contact)
        self._save()
        if provisional:
            self._enqueue(lambda: self._prepare_candidate(contact))

    def _open_contact_lane(self, contact, lane, blocks):
        ref = contact['refs'][lane.name]
        if lane.disabled:
            ref['state'] = 'partial'
            return
        try:
            writer = self._writer(lane, self._root / ref['source'], contact)
        except Exception as exc:
            ref['state'] = 'partial'
            self._failure(lane, exc, ref['actual'][0], lane.consumed)
            return
        contact['writers'][lane.name] = writer
        # The pre-roll ring holds a block per drainer pass; joined, it is one write per unbroken run.
        for first, data in _runs(blocks):
            self._contact_pcm(contact, lane, first, data)

    def _prepare_candidate(self, contact):
        directory = contact['directory']
        identity = {k: contact['candidate'][k] for k in ('candidate_id', 'contact_id', 'directory')}
        ready = False
        def prepare():
            directory.mkdir()
            lock = (directory / 'candidate.lock').open('x+b')
            _lock_candidate(lock)
            contact['lock'] = lock
            lock.write(json.dumps(identity).encode())
            lock.flush()
            os.fsync(lock.fileno())
            _durable_json(directory / 'candidate.identity', identity)
        try:
            self._publish_io(prepare)
            self._candidate_save(contact)
            self._flush_index()
            ready = True
        finally:
            self._pcm.put(('ready', contact, ready))

    def _activate(self, contact, ready):
        contact['preparing'] = False
        if not ready:
            contact['retention_error'] = True
        for name, buffer in contact['buffers'].items():
            lane = self.lanes[name]
            blocks = buffer['pre'] + buffer['live']
            if ready:
                self._open_contact_lane(contact, lane, blocks)
            else:
                for first, data in blocks:
                    _gap(contact['losses'].setdefault(name, []), first, first + len(data))
        contact['buffers'].clear()
        if contact['decision'] is not None:
            self._resolve_decision(contact)
        self._update_contacts()

    def _resume_candidate(self, contact, lane):
        blocks = contact['waiting'].pop(lane.name)
        if contact['decision'] is False:
            return
        for first, pcm in blocks:
            self._contact_pcm(contact, lane, first, pcm, retry=False)
        self._update_contacts(lane)

    def _contact_pcm(self, contact, lane, first, pcm, *, retry=True):
        ref = contact['refs'][lane.name]
        stop = ref['requested'][1]
        end = first + len(pcm) if stop is None else min(stop, first + len(pcm))
        if end <= first:
            return
        pcm = pcm[:end - first]
        if lane.name in contact['waiting']:
            blocks = contact['waiting'][lane.name]
            if sum(len(data) for _, data in blocks) + len(pcm) <= 2 * lane.rate:
                blocks.append((first, pcm.copy()))
                return
        elif contact['preparing']:
            buffer = contact['buffers'][lane.name]
            if buffer['samples'] + len(pcm) <= 2 * lane.rate:
                buffer['live'].append((first, pcm.copy()))
                buffer['samples'] += len(pcm)
                return
        else:
            writer = contact['writers'].get(lane.name)
            if writer is not None and not lane.disabled and not self._resealed:
                try:
                    writer.set_position(first)
                except Exception as exc:
                    coverage = next(reversed(writer.coverage.values()), None)
                    if coverage is not None:
                        self._failure(lane, exc, *coverage['actual'])
                    self._failure(lane, exc, first, end)
                    _gap(contact['losses'].setdefault(lane.name, []), first, end)
                    return
                self._candidate_files(contact, writer, len(pcm))
                if not contact['provisional'] or self._candidate_ready(contact, writer, len(pcm)):
                    self._write(lane, writer, pcm, first)
                    return
                if retry and len(pcm) <= 2 * lane.rate:
                    contact['waiting'][lane.name] = [(first, pcm.copy())]
                    self._enqueue(lambda: self._pcm.put(('candidate-ready', contact, lane)))
                    return
        self._drop(contact, lane, first, end, self._resealed)

    def _drop(self, contact, lane, first, end, closing):
        _gap(contact['losses'].setdefault(lane.name, []), first, end)
        with self._input_lock:
            lane.dropped += end - first
            if closing:
                self._notice(lane, 'closing', f'Recording {lane.name}: closing; dropped candidate blocks')
            else:
                self._notice(lane, 'candidate', f'Recording {lane.name}: candidate storage pending; dropped blocks')

    def _reconcile(self, contact):
        for name, ref in contact['refs'].items():
            lane = self.lanes[name]
            start, stop = ref['requested']
            limit = lane.consumed if stop is None else stop
            edge = contact['row']['positions'][lane.clock]
            if lane.origin is not None:
                _gap(lane.gaps, edge, lane.origin)
            elif stop is not None and self._closing:
                _gap(lane.gaps, edge, stop)
            history = lane.gaps
            if 'selected_coverage' in contact and start <= limit:
                lo = bisect.bisect_right(history, start, key=itemgetter(1))
                hi = bisect.bisect_left(history, limit, key=itemgetter(0))
                history = history[lo:hi]
            gaps = [list(g) for g in history]
            losses = contact['losses'].get(name, ())
            if losses:
                gaps = _coalesced(merge(gaps, losses, key=itemgetter(0)))
            ref['gaps'] = [[max(a, start), min(b, limit)] for a, b in gaps if a < limit and b > start]
            writer = contact['writers'].get(name, lane.writer)
            selected = contact.get('selected_coverage', {}).get(name)
            coverage = selected if selected is not None else (writer.coverage.values() if writer else ())
            spans = [span['absolute'] for coverage in coverage
                     for span in coverage['spans']
                     if span['absolute'][0] < limit and span['absolute'][1] > start]
            if 'selection' in ref:
                first, last = ref['selection']
                spans = [[max(a, first), min(b, last)] for a, b in spans if a < last and b > first]
            if any(a[0] > b[0] for a, b in pairwise(spans)):
                spans.sort(key=itemgetter(0))
            available = []
            cursor = 0
            for first, last in _coalesced(spans):
                while cursor < len(gaps) and gaps[cursor][1] <= first:
                    cursor += 1
                while cursor < len(gaps) and gaps[cursor][0] < last:
                    a, b = gaps[cursor]
                    if a > first:
                        available.append([first, a])
                    first = max(first, b)
                    if first >= last:
                        break
                    cursor += 1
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

    def _end(self, contact_id, positions, keep, reason, metadata):
        contact = self.contacts.get(contact_id)
        if contact is None or contact['decision'] is not None:
            return
        contact['decision'] = bool(keep)
        row = contact['row']
        row.update(metadata, end_positions=positions, reason=reason)
        if reason != 'disconnect':
            row['state'] = 'partial'
        if self.policy == 'off':
            contact['done'] = True
            self._active_contacts.pop(contact['row']['id'], None)
            if row['state'] != 'partial':
                row['state'] = 'finalized' if keep else 'discarded'
            if keep:
                return contact
            return
        for name, ref in contact['refs'].items():
            lane = self.lanes[name]
            end = positions.get(lane.clock, lane.consumed)
            ref['requested'][1] = end + 5 * lane.rate
        if not contact['preparing']:
            self._resolve_decision(contact)

    def _resolve_decision(self, contact):
        if contact['provisional'] and contact['decision']:
            for name, writer in contact['writers'].items():
                lane = self.lanes[name]
                stop = contact['refs'][name]['requested'][1]
                self._candidate_files(contact, writer, max(0, stop - lane.consumed))
        if contact['provisional']:
            self._enqueue(lambda: self._decide(contact))
        if not contact['decision']:
            self._reconcile(contact)
            for name, writer in contact['writers'].items():
                self._close_writer(self.lanes[name], writer)
            self._reconcile(contact)
            contact['done'] = True
            self._active_contacts.pop(contact['row']['id'], None)
            contact['row']['state'] = 'discarded'
            self._enqueue(lambda: self._discard(contact))
        else:
            self._update_contacts()

    def _decide(self, contact):
        with self._state_lock:
            previous = contact['candidate']['state']
            contact['candidate']['state'] = 'keep' if contact['decision'] else 'discard'
            facts = deepcopy(contact['candidate'])
        try:
            self._publish_io(lambda: _durable_json(contact['directory'] / 'candidate.json', facts))
        except Exception:
            with self._state_lock:
                contact['candidate']['state'] = previous
            raise
        with self._state_lock:
            contact['kept'] = contact['decision']
            held = [d for d in self.index['segments'] if d.get('contact_id') == contact['row']['id']
                    and d['state'] == 'pending']
        if contact['decision']:
            for descriptor in held:
                with self._state_lock:
                    descriptor['state'] = 'storing'
                    self._save()
                self._store((descriptor, self._root / descriptor['source'],
                             contact['writers'].get(descriptor['lane'])))

    def _update_contacts(self, lane=None, closing=False):
        for contact in list(self._active_contacts.values()):
            if contact['done']:
                continue
            if closing and contact['decision'] is True:
                # The drainer stops at close, so audio still waiting for candidate storage never resumes.
                for name, blocks in contact['waiting'].items():
                    for first, data in blocks:
                        self._drop(contact, self.lanes[name], first, first + len(data), True)
                contact['waiting'].clear()
            if contact['preparing'] or contact['waiting']:
                continue
            if contact['decision'] is not True:
                continue
            if not closing and any(self.lanes[n].consumed < ref['requested'][1]
                                   for n, ref in contact['refs'].items()):
                continue
            for name, writer in contact['writers'].items():
                self._close_writer(self.lanes[name], writer)
            self._reconcile(contact)
            contact['done'] = True
            self._active_contacts.pop(contact['row']['id'], None)
            contact['selected_coverage'] = {}
            for name, ref in contact['refs'].items():
                ref['selection'] = list(ref['actual'])
                contact['interval_states'][name] = ('partial' if ref['missing_post_roll'] or ref['gaps']
                                                     else 'finalized')
                ref['state'] = 'pending'
                writer = contact['writers'].get(name, self.lanes[name].writer)
                if writer is None:
                    contact['interval_states'][name] = 'partial'
                selected = [coverage for coverage in (writer.coverage.values() if writer else ())
                            if coverage['actual'][0] < ref['actual'][1]
                            and coverage['actual'][1] > ref['actual'][0]]
                contact['selected_coverage'][name] = selected
                ref['coverage'] = deepcopy(selected)
            self._finished.append(contact)

    def _audio_states(self):
        for contact in self.contacts.values():
            if not contact['done'] or contact['decision'] is not True or self.policy == 'off':
                continue
            token = []
            for name, ref in contact['refs'].items():
                first, last = ref['selection']
                history = self.lanes[name].gaps
                lo = bisect.bisect_right(history, first, key=itemgetter(1))
                hi = bisect.bisect_left(history, last, key=itemgetter(0))
                token.append(([tuple(g) for g in history[lo:hi]],
                              [(c['source'], c.get('state', 'pending'),
                                [(max(first, a), min(last, b))
                                 for a, b in (s['absolute'] for s in c['spans'])
                                 if a < last and b > first])
                               for c in contact['selected_coverage'][name]]))
            token = (token, contact.get('kept'), contact.get('retention_error'),
                     contact['row'].get('reason'))
            if token == contact.get('audio_state_token'):
                continue
            contact['audio_state_token'] = deepcopy(token)
            self._reconcile(contact)
            for name, ref in contact['refs'].items():
                writer = contact['writers'].get(name, self.lanes[name].writer)
                first, last = ref['selection']
                coverage = contact['selected_coverage'][name]
                states = [c.get('state', 'pending') for c in coverage]
                ref['segments'] = [c['source'] for c in coverage]
                ref['state'] = ('partial' if writer is None or 'partial' in states or ref['gaps'] or
                                ref['missing_post_roll'] or contact['interval_states'].get(name) == 'partial'
                                else 'pending' if not states or any(s != 'finalized' for s in states)
                                else 'finalized')
            if contact['row'].get('reason') != 'disconnect':
                contact['row']['state'] = 'partial'
            else:
                states = [r['state'] for r in contact['refs'].values()]
                contact['row']['state'] = ('partial' if 'partial' in states else
                                          'pending' if 'pending' in states else 'finalized')
            if contact['provisional'] and (not contact.get('kept') or contact.get('retention_error')):
                contact['row']['state'] = 'pending'

    def _publish(self, contact):
        with self._state_lock:
            if self.policy != 'off' and contact['provisional'] and (
                    not contact.get('kept') or contact.get('retention_error')):
                contact['row']['state'] = 'pending'
                self._save()
                return
            row = deepcopy(contact['row'])
            for name in row['lanes']:
                row.setdefault('context', {}).setdefault('lanes', {}).setdefault(name, {}).setdefault(
                    'clock_generation', getattr(self.lanes[name], 'context_generation', 0))
        self._context_record(row)
        with self._state_lock:
            contact['row']['context'] = row['context']
            for name, ref in row['lanes'].items():
                contact['refs'][name].update(clock_generation=ref['clock_generation'],
                                            participation=ref['participation'])
            self._save()
            # The snapshot that settles this contact's lanes comes later, on another thread.
            self._audio_states()
            row = deepcopy(contact['row'])
        try:
            self._flush_index(wait=True)
            if self.publish is not None:
                self._publish_io(lambda: self.publish(row))
        except Exception:
            with self._state_lock:
                contact['retention_error'] = True
                self._save()
            raise
        with self._state_lock:
            contact['publication_done'] = True
        self._release_contact(contact)

    def _context_record(self, row):
        ctx = deepcopy(row.get('context', {}))
        ctx.update(version=1, contact_id=row['id'])
        ctx.setdefault('id', _id())
        ctx['endpoint_generation'] = row.get('endpoint_generation',
            row.get('key', [None])[-1] if row.get('key') else ctx.get('endpoint_generation'))
        ctx.setdefault('initial', {'expected_session': None})
        ctx['initial'].setdefault('expected_session', None)
        ctx.setdefault('protocol', row.get('protocol'))
        ctx.setdefault('calls', dict(row['calls'], peer=row.get('peer', row['calls'].get('peer'))))
        ctx.setdefault('local_role', row.get('local_role'))
        for name in ('transcript', 'probe'):
            link = ctx.get(name)
            if not link or link.get('sha256'):
                continue
            try:
                path = _local(self._root, link['path'])
                first, last = link['range']
                if first < 0 or last < first:
                    raise ValueError('Invalid context range')
                digest, remaining = hashlib.sha256(), last - first
                with path.open('rb') as stream:
                    stream.seek(first)
                    while remaining:
                        block = stream.read(min(65536, remaining))
                        if not block:
                            raise ValueError('Context range unavailable')
                        digest.update(block)
                        remaining -= len(block)
                link['sha256'] = digest.hexdigest()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                ctx.update(state='incomplete', reason=str(exc))
        ctx.setdefault('lanes', {})
        for name, ref in row['lanes'].items():
            mapping = ctx['lanes'].setdefault(name, {})
            old_id = mapping.get('source_id')
            mapping.update({k: ref[k] for k in ('source_id', 'index_id', 'clock', 'rate')})
            mapping.setdefault('clock_generation', ref.get('clock_generation', 0))
            ref['clock_generation'] = mapping['clock_generation']
            mapping['retained'] = list(ref['actual'])
            for tx in ctx.get('tx', []):
                if old_id is not None and tx.get('source_id') == old_id:
                    tx['source_id'] = ref['source_id']
            ref['participation'] = [row['positions'].get(ref['clock']),
                                    row.get('end_positions', {}).get(ref['clock'])]
            schedule = ctx.get('lane_states', {}).get(name)
            if schedule is not None:
                changes = sorted((c for c in schedule.get('changes', [])
                                  if c['clock_generation'] == mapping['clock_generation']), key=lambda c: c['sample'])
                first, last = ref['actual']
                for change in changes:
                    if change['sample'] <= first:
                        schedule.setdefault('initial', {}).update({k: v for k, v in change.items()
                            if k not in ('sample', 'clock_generation')})
                schedule['changes'] = [c for c in changes if first < c['sample'] < last]
        primary = row['lanes'].get('rx', next(iter(row['lanes'].values()), None))
        if primary is not None:
            first, last = ctx['retained'] = list(primary['actual'])
            generation = primary['clock_generation']
            changes = sorted((c for c in ctx.get('changes', [])
                              if c.get('clock_generation') == generation), key=lambda c: c['sample'])
            for change in changes:
                if change['sample'] <= first:
                    ctx['initial'].update({k: v for k, v in change.items()
                                           if k not in ('sample', 'clock_generation')})
            ctx['changes'] = [c for c in changes if first < c['sample'] < last]
            grid = [g for g in ctx.get('grid', []) if g.get('clock_generation') == generation]
            prior = [g for g in grid if g['sample'] <= first]
            ctx['grid'] = prior[-1:] + [g for g in grid if first < g['sample'] < last]
        def retained_tx(tx):
            first = tx.get('ptt_start_sample', tx.get('audio_start_sample'))
            last = tx.get('ptt_end_sample', tx.get('audio_end_sample'))
            return first is not None and last is not None and any(
                tx.get('source_id') == ref['source_id'] and tx.get('clock_generation') == ref['clock_generation']
                and first < ref['actual'][1] and last > ref['actual'][0] for ref in row['lanes'].values())
        if 'tx' in ctx:
            ctx['tx'] = [tx for tx in ctx['tx'] if retained_tx(tx)]
        row['context'] = ctx

    def _release_contact(self, contact):
        with self._state_lock:
            if not contact.get('publication_done') or contact.get('retention_error'):
                return
            if any(d['state'] != 'finalized' for d in self.index['segments']
                   if d.get('contact_id') == contact['row']['id']):
                return
            lock, contact['lock'] = contact['lock'], None
        if lock is not None:
            lock.close()

    def _candidate_save(self, contact):
        with self._state_lock:
            facts = deepcopy(contact['candidate'])
        try:
            self._publish_io(lambda: _durable_json(contact['directory'] / 'candidate.json', facts))
        except Exception:
            with self._state_lock:
                contact['retention_error'] = True
                self._save()
            raise
        with self._state_lock:
            contact['authorized'].update(facts['owned_files'])

    def _candidate_paths(self, contact, path, rate, capacity, first, stop, *, origin=0):
        owned = contact['candidate']['owned_files']
        paths = [path.with_suffix('.json')]
        for i in range(first // capacity, (max(first + 1, stop) - 1) // capacity + 1):
            stamp = time.strftime('%Y%m%dT%H%MZ', time.gmtime(contact['started']))
            segment = path.with_name(f'{path.stem}-{stamp}-s{origin + i * capacity:020d}.wav')
            paths += [segment, wav.journal_path(segment)]
        for item in paths:
            for p in (item, item.with_suffix('.json')):
                name = _relative(p, contact['directory'])
                if name not in owned:
                    owned.append(name)

    def _candidate_files(self, contact, writer, additional=0):
        if not contact['provisional']:
            return
        before = len(contact['candidate']['owned_files'])
        if writer.position is None:
            return
        for _, path, _, _ in writer.layout(additional + 2 * writer.segment_samples):
            for item in (path, path.with_suffix('.json'), wav.journal_path(path)):
                name = _relative(item, contact['directory'])
                if name not in contact['candidate']['owned_files']:
                    contact['candidate']['owned_files'].append(name)
        if len(contact['candidate']['owned_files']) != before:
            self._enqueue(lambda: self._candidate_save(contact))

    def _candidate_ready(self, contact, writer, additional):
        for _, path, _, _ in writer.layout(additional):
            if _relative(path, contact['directory']) not in contact['authorized']:
                return False
        return True

    def _discard(self, contact):
        if not contact['provisional']:
            return
        try:
            self._publish_io(lambda: _remove_candidate(contact['directory']))
            with self._state_lock:
                prefix = _relative(contact['directory'], self._root) + '/'
                self.index['segments'][:] = [d for d in self.index['segments'] if not d['source'].startswith(prefix)]
                self._save()
        finally:
            if contact['lock'] is not None:
                contact['lock'].close()
                contact['lock'] = None

    def _finish_session(self):
        for cid, contact in self.contacts.items():
            if contact['decision'] is None:
                publish = self._end(cid, {l.clock: l.consumed for l in self.lanes.values()},
                                    not contact['provisional'], 'owner teardown', {})
                if publish is not None:
                    self._enqueue(lambda c=publish: self._publish(c))
        for lane in list(self.lanes.values()):
            if lane.writer is not None:
                self._close_writer(lane, lane.writer)
        self._update_contacts(closing=True)
        for lane in self.lanes.values():
            lane.row['closed'] = True
        self._save()
        self._ended.set()
        self._check_sealed()

    def _claim_end(self, who):
        """True if `who` now owns the session's one ending; the caller holds state."""
        if self._ending is not None:
            return False
        self._ending = who
        return True

    def _close_end(self, *, exit=None, claimed=False):
        """Close's end of the session, if close owns it; the caller holds state.

        An end that raises gives its claim up, so a later close or seal can take the end over.
        """
        if not (claimed or self._claim_end('close')):
            return False
        try:
            with self._within():
                if exit is not None:
                    self.index['exit'] = exit
                self._finish_session()
        except BaseException:
            self._ending = None
            raise
        return True

    def _finish_off(self):
        with self._state_lock:
            # A seal may have taken over an end that had not started.
            if self._ending == 'close' and not self._ended.is_set():
                self._close_end(claimed=True)

    @contextmanager
    def _within(self):
        me = threading.get_ident()
        self._inside[me] = self._inside.get(me, 0) + 1
        try:
            yield
        finally:
            if self._inside[me] == 1:
                del self._inside[me]
            else:
                self._inside[me] -= 1

    def _interrupted(self):
        """This thread is inside the recorder: a signal handler has interrupted it there."""
        me = threading.get_ident()
        return me in self._inside or me in self._input_lock.threads

    def _check_sealed(self):
        """The caller holds state."""
        if self._ended.is_set() and not self._seals and not self._headers_writing:
            self._seal_done.set()

    def _emergency(self, exit):
        """Every header written and the index told why, with no store and no publication; under state."""
        with self._within():
            if not self._claim_end('exit'):
                return
            if self._drainer_died:
                # Admitted but never written: the positions on disk are where recording stopped.
                exit = dict(exit, positions={lane.clock: lane.consumed for lane in self.lanes.values()})
            self._exit = exit
            self._emergency_body(exit)

    def _emergency_body(self, exit):
        try:
            self._seal_writers()
            for path in list(self._seals):
                try:
                    self._sealed(path)
                except Exception as exc:
                    self.report_later(f'Recording {path}: {exc}')
            # A provisional contact stays undecided, its audio on disk, for discard-candidate to rule on.
            for contact in self.contacts.values():
                if contact['done'] or contact['provisional']:
                    continue
                self._reconcile(contact)
                contact['row'].update(reason=f"process exit: {exit['why']}",
                                      end_positions=exit['positions'], state='partial')
            self.index['exit'] = exit
            for lane in self.lanes.values():
                lane.row['closed'] = True
            self._save()
        except BaseException as exc:
            self._seal_failure = exc
            raise
        finally:
            # Ended either way, so seal reports what failed rather than waiting on a drainer that has gone.
            self._ended.set()
            self._check_sealed()

    def _post_emergency(self, why, left=lambda: .05):
        """Close admission and queue the emergency behind the PCM already admitted.

        Posted once per seal; the drainer ends at the first, and the claim makes the rest no-ops.
        """
        self._closing = self._exiting = True
        # Bounded: another thread may be holding input; this one never is (`_interrupted`).
        held = self._input_lock.acquire(timeout=min(.05, left()))
        try:
            # Read under input, so a push already past the closing check is inside them.
            exit = {'why': why, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'positions': {lane.clock: lane.position for lane in list(self.lanes.values())}}
            if self.policy != 'off':
                self._pcm.put(('emergency', exit))
        finally:
            if held:
                self._input_lock.release()
        return exit

    def seal(self, why, budget, *, exit=None):
        """Write every owed header and publish the index within `budget` seconds; True if done.

        For a process that is ending: no contact is published, a provisional one
        stays undecided, and a segment's store, if queued, runs only while the
        process lives; recovery maps whatever it left. recording.lock stays held:
        close releases it, and an exit path's process exit frees it.
        """
        deadline = time.monotonic() + budget
        def left():
            return max(0., deadline - time.monotonic())
        if self._interrupted():
            # The interrupted frame may hold, or have let go of, what a seal needs. Step 1's
            # journal recovery reads what it wrote; the budget goes to the other sessions.
            _fatal('recording not sealed: interrupted inside the recorder\n')
            return False
        with self._within():
            sealed = self._seal(why, left, exit or self._post_emergency(why, left))
        if sealed:
            _OPEN.discard(self)
        return sealed

    def _seal_step(self, exit, left):
        """The seal's work that needs no drainer: an 'off' end, a dead drainer's emergency, owed headers."""
        if self.policy == 'off':
            self._seal_off(left)
            return
        if self._pcm_thread.is_alive() or self._seal_done.is_set():
            return
        if not self._state_lock.acquire(timeout=left()):
            return
        try:
            if self._ending is None:
                # No end yet, or close's raised and gave its claim up.
                self._emergency(exit)
            elif self._ended.is_set():
                # The end has run: its owed headers now, not behind storage's stores.
                for path in list(self._seals):
                    self._sealed(path)
                self._check_sealed()
        except Exception as exc:
            self.report_later(f'Recording seal: {exc}')
        finally:
            self._state_lock.release()

    def _seal_off(self, left):
        # Close's end runs whole under state, so holding it, an end not yet run is not running.
        # Unless close has committed to running it, this seal takes it over, as it does one never
        # claimed or one that raised.
        if not self._state_lock.acquire(timeout=left()):
            return
        try:
            if self._ended.is_set():
                mine = False
            elif self._close_committed and self._ending == 'close':
                return
            else:
                mine, self._ending = True, 'exit'
        finally:
            self._state_lock.release()
        try:
            if self.contacts:
                # Close's end leaves its rows unpublished until its later index job.
                self._save()
                self._flush_index(timeout=left())
        finally:
            if mine:
                self._ended.set()
            self._seal_done.set()

    def _seal(self, why, left, exit):
        self._seal_step(exit, left)
        # 'off' has no drainer to wait for: its end is this step's, or close's.
        while self.policy != 'off' and not self._seal_done.is_set() and self._seal_failure is None and left():
            self._seal_done.wait(min(.01, left()))
            self._seal_step(exit, left)
        if (failure := self._seal_failure) is not None:
            _fatal(f'recording not sealed: {type(failure).__name__}: {failure}\n')
            return False
        if not self._seal_done.is_set():
            waited = ('close still finishing' if self._ending == 'close'
                      else 'drainer busy' if self.policy != 'off' else 'state busy')
            _fatal(f'recording not sealed: {waited}\n')
            return False
        if self.policy != 'off':
            with suppress(Exception):
                self._flush_index(timeout=left())
        return True

    def _settled(self):
        try:
            self._pending()
            with self._state_lock:
                self._deferred.clear()
        finally:
            self._pcm.put(('close',))

    def _pending(self):
        for descriptor in self.index['segments']:
            if descriptor['state'] != 'pending':
                continue
            if descriptor.get('recovered'):
                if descriptor.get('stored_state') == 'finalized':
                    descriptor['state'] = 'finalized'
                    self._save()
                    continue
                if (descriptor.get('contact_directory') or descriptor.get('pending_source') or descriptor.get('owned') or
                        descriptor.get('samples') is None or descriptor.get('rate') is None):
                    continue
            contact = self.contacts.get(descriptor.get('contact_id'))
            if contact is not None and contact['provisional'] and not contact.get('kept'):
                continue
            path = self._root / descriptor['source']
            # Settle runs this while the drainer still opens contacts and writers,
            # so iterate copies and claim the descriptor under the lock.
            writers = [l.writer for l in list(self.lanes.values())]
            writers.extend(w for c in list(self.contacts.values()) for w in list(c['writers'].values()))
            writer = next((w for w in writers if w is not None and path in w.owners), None)
            with self._state_lock:
                if descriptor['state'] != 'pending':
                    continue
                descriptor['state'] = 'storing'
                self._save()
            self._store((descriptor, path, writer))

    def close(self, timeout=None):
        """Seal, store and publish everything, within the caller's `timeout` share (default `_CLOSE_TIMEOUT`).

        An armed deadman is only a ceiling: close ends 0.7 s before it, and a
        close it cuts short seals what it can in its last half second.
        """
        now = time.monotonic()
        deadline = now + (_CLOSE_TIMEOUT if timeout is None else timeout)
        if (ceiling := posix.itimer_left()) > 0:
            deadline = min(deadline, now + ceiling - .7)
        try:
            self._close(deadline)
        except TimeoutError:
            # Only a deadman ends the process after this; without one, storage still writes the headers.
            if (budget := min(.5, posix.itimer_left() - .2)) > 0:
                self.seal('close cut short', budget)
            raise

    def _close(self, deadline):
        for child in self._child_controls:
            child.close()
        if not wait_until(lambda r: self._input_lock.acquire(True, r), deadline):
            raise TimeoutError('Recording input close timed out')
        try:
            if self._closed:
                return
            finish_off = False
            if not self._closing:
                self._closing = True
                if self.policy != 'off':
                    self._pcm.put(('seal',))
                    self._pcm.put(('settle',))
                else:
                    finish_off = hasattr(self, '_storage_thread')
        finally:
            self._input_lock.release()
        if finish_off:
            # Claimed here, before storage runs it, so a seal meanwhile leaves the end to close.
            with self._within(), self._state_held(deadline):
                if self._claim_end('close'):
                    self._enqueue(self._finish_off)
        if self.policy != 'off':
            if not join(self._pcm_thread, deadline):
                raise TimeoutError('Recording PCM close timed out')
            if not self._ended.is_set():
                # The drainer stopped before close reached it, or its end raised: finish here, as its
                # close would have, and keep the lock through the storage after it.
                stopped = None
                if self._drainer_died:
                    stopped = {'why': 'recording stopped', 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                               'positions': {lane.clock: lane.consumed for lane in self.lanes.values()}}
                with self._within():
                    with self._state_held(deadline):
                        ended_here = not self._ended.is_set() and self._close_end(exit=stopped)
                    if ended_here:
                        self._publish_finished()
        # An exit path's emergency that claimed the end owns it: close waits for it, then stops
        # the workers, adding no store, save or publication of its own. Decided under state, once:
        # from here an 'off' seal no longer takes the end over.
        with self._within(), self._state_held(deadline):
            owned = self._ending == 'exit'
            self._close_committed = not owned
        if owned:
            if not wait_until(self._ended.wait, deadline):
                raise TimeoutError('Recording exit seal timed out')
            if (failure := self._seal_failure) is not None:
                self._report(f'Recording not sealed: {type(failure).__name__}: {failure}')
        if self.policy != 'off':
            # The drainer has answered its last barrier; a retried close finds storage still running.
            self._visible.put(_STOP)
            if not join(self._visible_thread, deadline):
                raise TimeoutError('Recording publication close timed out')
            if not owned:
                self._enqueue(self._pending)
        if hasattr(self, '_storage_thread'):
            if not owned:
                finished = threading.Event()
                def finish():
                    try:
                        with self._within():
                            self._save()
                            self._flush_index()
                    finally:
                        finished.set()
                self._enqueue(finish)
                if not wait_until(finished.wait, deadline):
                    raise TimeoutError('Recording pending storage timed out')
            with self._storage_condition:
                self._storage_stop = True
                self._storage_condition.notify()
            if not join(self._storage_thread, deadline):
                raise TimeoutError('Recording worker close timed out')
        with self._within():
            if not wait_until(lambda r: self._index_lock.acquire(timeout=r), deadline):
                raise TimeoutError('Recording index close timed out')
            try:
                self._released = True
                if self._lock:
                    _unlock_directory(self._lock)
                    self._lock = False
            finally:
                self._index_lock.release()
        self._closed = True
        _OPEN.discard(self)

    @contextmanager
    def _state_held(self, deadline):
        if not wait_until(lambda r: self._state_lock.acquire(timeout=r), deadline):
            raise TimeoutError('Recording state close timed out')
        try:
            yield
        finally:
            self._state_lock.release()


def lane_positions(session, positions=None):
    """Map a source snapshot through submitted-lane sample anchors."""
    snapshot = ({lane.clock: lane.position for lane in session.lanes.values()}
                if positions is None else dict(positions))
    result = dict(snapshot)
    by_clock = {lane.clock: lane for lane in session.lanes.values()}
    for lane in session.lanes.values():
        anchor = lane.row.get('source_anchor')
        if anchor is not None and anchor['clock'] in snapshot:
            source = by_clock[anchor['clock']]
            result[lane.clock] = anchor['position'] + round(
                (snapshot[source.clock] - anchor['sample']) * lane.rate / source.rate)
    return result


def inherit_boundaries(target, owner):
    """Inject an owner's optional source hooks without replacing observers."""
    for name in ('recording_boundaries', 'recording_positions'):
        value = getattr(owner, name, None)
        if value is not None:
            setattr(target, name, value)
    return target


def contact_established(source, protocol, local, peer, *, slot="link", generation=None):
    boundaries = getattr(source, 'recording_boundaries', None)
    if boundaries is None:
        return
    try:
        key = getattr(source, '_recording_key', None)
        if key is not None and generation is not None and generation < key[-1]:
            return
        if key is None or generation is not None and generation > key[-1]:
            generation = (getattr(source, '_recording_generation', 0) + 1
                          if generation is None else generation)
            source._recording_generation = generation
            endpoint = getattr(source, '_recording_endpoint', None) or _id()
            source._recording_endpoint = endpoint
            key = (boundaries.run, protocol, endpoint, local, slot, generation)
            source._recording_key = key
            positions = source.recording_positions()
        else:
            positions = {}
        source._recording_id = boundaries.established(key, peer, positions)
    except Exception as exc:
        boundaries.report(f'Recording boundary: {exc}')


def contact_ended(source, reason='disconnect'):
    key = getattr(source, '_recording_key', None)
    if key is None:
        return
    source._recording_key = None
    boundaries = source.recording_boundaries
    try:
        boundaries.ended(key, source.recording_positions(), reason)
    except Exception as exc:
        boundaries.report(f'Recording boundary: {exc}')


class ContactBoundaries:
    """Idempotent endpoint generations; callbacks isolate recording failures."""

    def __init__(self, session, *, run):
        self.session, self.run = session, run
        self._keys = {}
        self._lock = threading.Lock()

    def report(self, message):
        try:
            reporter = getattr(self.session, 'report_later', self.session.report)
            reporter(message)
        except Exception:
            pass

    def _call(self, method, *args, **kwargs):
        try:
            getattr(self.session, method)(*args, **kwargs)
        except Exception as exc:
            self.report(f'Recording boundary: {exc}')

    def established(self, key, peer, positions, *, provisional=False):
        with self._lock:
            if len(key) != 6 or key[0] != self.run:
                return
            slot, generation = tuple(key[:-1]), key[-1]
            old = self._keys.get(slot)
            if old is not None:
                gen, contact_id, active = old
                if generation < gen or generation == gen and not active:
                    return
                if generation == gen:
                    if peer:
                        self._call('enrich', contact_id, peer=peer)
                    return contact_id
                if active:
                    self._call('end', contact_id, dict(positions), reason='generation retired')
            contact_id = _id()
            self._keys[slot] = (generation, contact_id, True)
            for name, lane in getattr(self.session, 'lanes', {}).items():
                if lane.clock in positions:
                    self._call('state', name, positions[lane.clock],
                               clock_generation=getattr(lane, 'context_generation', 0),
                               protocol=key[1], calls=dict(local=key[3], peer=peer))
            self._call('begin', contact_id, dict(positions), provisional=provisional,
                       peer=peer, key=list(key))
            return contact_id

    def ended(self, key, positions, reason, *, keep=True, decided=None):
        with self._lock:
            old = self._keys.get(tuple(key[:-1]))
            if old is None or old[0] != key[-1] or not old[2]:
                return
            self._keys[tuple(key[:-1])] = (old[0], old[1], False)
            self._call('end', old[1], dict(positions), reason=reason, keep=keep, decided=decided)

    def close_owner(self, positions, reason):
        with self._lock:
            for slot, (generation, contact_id, active) in list(self._keys.items()):
                if active:
                    self._keys[slot] = generation, contact_id, False
                    self._call('end', contact_id, dict(positions), reason=reason)


def _remove_candidate(directory):
    for name in ('candidate.json', 'candidate.identity', 'candidate.lock'):
        if (directory / name).is_symlink():
            raise ValueError('Candidate identity/state is a symlink')
    facts = json.loads((directory / 'candidate.json').read_text())
    identity = json.loads((directory / 'candidate.lock').read_text())
    identity_path = directory / 'candidate.identity'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Candidate identity mismatch')
    if any(facts.get(k) != identity[k] for k in ('candidate_id', 'contact_id', 'directory')):
        raise ValueError('Candidate identity mismatch')
    if _absolute(identity['directory']) != _absolute(directory) or not identity['candidate_id']:
        raise ValueError('Candidate directory identity mismatch')
    if facts['state'] not in ('undecided', 'discard'):
        raise ValueError(f"Candidate state {facts['state']!r} cannot be discarded")
    paths = []
    for name in facts['owned_files']:
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or not relative.parts:
            raise ValueError('Candidate owned path escapes directory')
        path = directory / relative
        if any(p.is_symlink() for p in [path, *path.parents] if p != directory.parent):
            raise ValueError('Candidate owned path is a symlink')
        if path.suffix not in ('.wav', '.json', '.extents') or path.name == 'candidate.json':
            raise ValueError('Unknown candidate temporary file')
        side = path.with_suffix('.json')
        if side.exists() and json.loads(side.read_text()).get('capture_state') == 'finalized':
            raise ValueError('Finalized audio cannot be discarded')
        paths.append(path)
    for path in paths:
        path.unlink(missing_ok=True)
    identity_path.unlink(missing_ok=True)
    (directory / 'candidate.json').unlink()


def discard_candidate(directory):
    directory = _absolute(directory)
    if any(p.is_symlink() for p in [directory, *directory.parents]):
        raise ValueError('Candidate directory is a symlink')
    if not (directory / 'candidate.json').is_file():
        raise ValueError('Missing candidate identity/state')
    lock_path = directory / 'candidate.lock'
    if lock_path.is_symlink():
        raise ValueError('Candidate lock is a symlink')
    with lock_path.open('r+b') as lock:
        try:
            _lock_candidate(lock)
        except BlockingIOError:
            raise ValueError('Candidate has an active owner lock') from None
        _remove_candidate(directory)


def recover(directory, *, report=print):
    """Repair a dead session's directory under its recording.lock and publish the index it holds.

    The index as found stays beside it as recording.crashed.json.
    """
    root = _absolute(directory)
    index = root / 'recording.json'
    if not index.is_file():
        raise ValueError(f'{root}: no recording.json')
    with _claimed(root) as refused:
        if refused:
            raise ValueError(f'{root}: recording.lock {refused}')
        # Under the lock only a writer from before recording.lock can be live, holding its journal.
        if any(wav.live(journal) for journal in root.rglob('*.extents')):
            raise ValueError(f'{root}: a segment journal is held by a live writer')
        crashed = root / 'recording.crashed.json'
        if not crashed.exists():
            os.link(index, crashed)
        reports = []
        def note(message):
            reports.append(message)
            report(message)
        recovered = load_recording_index(root, report=note, held=True)
        recovered.setdefault('exit', {})['recovered'] = {
            'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'reports': reports}
        _durable_json(index, recovered)
    return recovered


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {'discard-candidate': discard_candidate, 'recover': recover}
    for name in commands:
        command = sub.add_parser(name)
        command.add_argument('directory')
        command.set_defaults(operation=commands[name])
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.operation(args.directory)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Cannot {args.command.replace('-', ' ')}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
