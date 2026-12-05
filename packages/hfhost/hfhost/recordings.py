# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Logical recording discovery and file replacement retries, without DSP imports."""
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
import io
import os
import json
from pathlib import Path
import re
import struct
import zlib

from hfhost import executables


def metadata(path):
    try:
        side = json.loads(Path(path).with_suffix('.json').read_text())
    except (FileNotFoundError, ValueError):
        return None
    if (isinstance(side, dict) and isinstance(side.get('segments'), list)
            and side['segments'] and all(isinstance(name, str) for name in side['segments'])
            and isinstance(side.get('started_utc'), str) and side['started_utc']):
        return side
    return None


def base(path):
    path = Path(path)
    match = re.fullmatch(r'(.+)-\d{8}T\d{4}Z(?:-s\d{20})?', path.stem)
    if match:
        stems = [match[1], re.sub(r'-l[0-9a-f]+$', '', match[1])]
        for stem in dict.fromkeys(stems):
            candidate = path.with_name(stem + '.wav')
            side = metadata(candidate)
            if side and path.with_suffix('.wav').name in {
                    Path(name).with_suffix('.wav').name for name in side['segments']}:
                return candidate
    return path


def stored(path):
    path = Path(path)
    for candidate in (path, path.with_suffix('.wav'), path.with_suffix('.flac')):
        try:
            candidate.stat()
        except FileNotFoundError as exc:
            if exc.filename != os.fspath(candidate):
                raise
            continue
        return candidate
    return path


class _Unsealed(io.RawIOBase):
    """A recorder segment not yet sealed, read as the WAV of every whole sample on disk.

    Its writer leaves the header promising no samples until seal; this is the
    header it would have, so a reader sees what has reached the file so far.
    `partial` when a dead writer's journal vouches for less than the file holds.
    """

    def __init__(self, raw, header, size, partial):
        self.raw, self.header, self.size, self.position = raw, header, size, 0
        self.partial = partial
        self.name = raw.name

    def readable(self):
        return True

    def seekable(self):
        return True

    def fileno(self):
        return self.raw.fileno()

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        self.position = max(0, (0, self.position, self.size)[whence] + offset)
        return self.position

    def readinto(self, buffer):
        view = memoryview(buffer).cast('B')
        count = max(0, min(len(view), self.size - self.position))
        head = max(0, min(count, len(self.header) - self.position))
        view[:head] = self.header[self.position:self.position + head]
        if count > head:
            self.raw.seek(self.position + head)
            count = head + (self.raw.readinto(view[head:count]) or 0)
        self.position += count
        return count

    def close(self):
        self.raw.close()
        super().close()


_UNSEALED = struct.Struct('<4sI4s4sIHHIIHH4sI')
# A sample-clock segment's journal: which of its samples are audio. Silence that
# fills a short hole is in the WAV but never in the journal.
_JOURNAL = struct.Struct('<4sHHIHI')  # magic, version, channels, rate, sample width, payload offset
_EXTENT = struct.Struct('<QQQI')  # first sample, count, byte offset, CRC-32 of one run of real audio


def journal_path(path):
    return Path(path).with_suffix('.extents')


Extents = namedtuple('Extents', 'rate payload runs complete')
"""A segment journal: real-audio runs as (first sample, count, frame offset), and
whether every run it records is held intact."""


def extents(journal, audio=None):
    """Read a segment journal; given the segment's WAV, runs stop at the first it does not hold intact."""
    with Path(journal).open('rb') as stream:
        magic, version, channels, rate, width, payload = _JOURNAL.unpack(stream.read(_JOURNAL.size))
        body = stream.read()
    if magic != b'HFXT' or version != 1 or (channels, width) != (1, 2):
        raise ValueError(f'{journal}: not a segment journal')
    records = list(_EXTENT.iter_unpack(body[:len(body) - len(body) % _EXTENT.size]))
    runs = []
    with nullcontext() if audio is None else Path(audio).open('rb') as pcm:
        for first, count, at, crc in records:
            if at < payload or (at - payload) % 2:
                break
            if pcm is not None:
                pcm.seek(at)
                data = pcm.read(2 * count)
                if len(data) != 2 * count or zlib.crc32(data) != crc:
                    break
            runs.append((first, count, (at - payload) // 2))
    return Extents(rate, payload, runs, len(runs) == len(records))


def _hold(file):
    """Exclusive and nonblocking: BlockingIOError while the segment's writer is live."""
    if os.name != 'nt':
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    import msvcrt
    position = file.tell()
    # Windows byte-range locks are mandatory, so the lock sits past any record.
    file.seek(1 << 30)
    try:
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise BlockingIOError(exc.errno, 'segment journal is held') from None
    finally:
        file.seek(position)


def live(journal):
    """True while a writer holds the segment journal open."""
    with Path(journal).open('rb') as probe:
        try:
            _hold(probe)
        except BlockingIOError:
            return True
    return False


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@lru_cache(maxsize=256)
def _verified(audio, journal, audio_identity, journal_identity):
    """Samples through a dead segment's last intact run, and whether its journal is whole.

    Keyed by both files' identities, so each dead segment is CRC-read once.
    """
    facts = extents(journal, audio)
    return (facts.runs[-1][2] + facts.runs[-1][1] if facts.runs else 0), facts.complete


def _session_root(path):
    """The directory whose recording.lock speaks for `path`: the nearest with a lock or an index."""
    for parent in Path(path).parents:
        if (parent / 'recording.lock').exists() or (parent / 'recording.json').exists():
            return parent
    return None


def _served(stream, align):
    """Whole samples a reader may take from an unsealed segment, and whether that is less than it holds.

    While its session holds recording.lock, the writer may be mid-flush, so a
    reader sees the whole file. Once the session is gone its journal says how far
    the samples are intact; one made before journals is read whole.
    """
    info = os.fstat(stream.fileno())
    frames = (info.st_size - _UNSEALED.size) // align
    root = _session_root(stream.name)
    if root is not None and _session_holds(root):
        return frames, False
    journal = journal_path(stream.name)
    try:
        verified, complete = _verified(stream.name, journal, _identity(info), _identity(journal.stat()))
    except FileNotFoundError:
        return frames, False
    except (OSError, ValueError, struct.error):
        return frames, True
    verified = min(verified, frames)
    return verified, verified < frames or not complete


def _readable(stream):
    head = stream.read(_UNSEALED.size)
    stream.seek(0)
    if len(head) < _UNSEALED.size:
        return stream
    fields = list(_UNSEALED.unpack(head))
    riff, total, kind, fmt, size, _, channels, _, _, align, _, data, length = fields
    if (riff, total, kind, fmt, size, data, length) != (b'RIFF', 36, b'WAVE', b'fmt ', 16, b'data', 0) or not align:
        return stream
    frames, partial = _served(stream, align)
    if not frames and not partial:
        return stream
    length = frames * align
    fields[1], fields[-1] = 36 + length, length
    return _Unsealed(stream, _UNSEALED.pack(*fields), _UNSEALED.size + length, partial)


def _session_holds(root):
    """Whether a recording session may be live in `root`, judged by its recording.lock.

    A session holds the lock exclusively for its whole life; this probe shares it
    for an instant and lets go. No lock file means a session too old to take one,
    or none at all. A lock that cannot be probed, held or not, counts as live.
    """
    try:
        probe = (root / 'recording.lock').open('rb')
    except FileNotFoundError:
        return False
    except OSError:
        return True
    with probe:
        try:
            if os.name != 'nt':
                import fcntl
                fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(probe, fcntl.LOCK_UN)
            else:
                import msvcrt
                # The byte the session holds, as its journals do: Windows locks are mandatory.
                probe.seek(1 << 30)
                msvcrt.locking(probe.fileno(), msvcrt.LK_NBLCK, 1)
                probe.seek(1 << 30)
                msvcrt.locking(probe.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            return True
    return False


def open_segment(path):
    """The open descriptor survives storage replacing the file."""
    for attempt in range(2):
        candidate = stored(path)
        try:
            stream = candidate.open('rb', buffering=0)
        except FileNotFoundError:
            if attempt:
                raise
            continue
        return _readable(stream) if candidate.suffix == '.wav' else stream


@contextmanager
def wave_source(stream, *, decode=None):
    """Decode an already open FLAC, preserving its original WAV header."""
    if Path(stream.name).suffix != '.flac':
        yield stream
        return
    exe = executables.executable_path('flac')
    if decode is None and not exe:
        raise FileNotFoundError('flac is not installed (macOS: brew install flac; Debian/Ubuntu: apt install flac)')
    # FLAC's foreign-metadata restore requires a named seekable input.
    with tempfile.TemporaryDirectory() as tmp:
        encoded, decoded = Path(tmp) / 'input.flac', Path(tmp) / 'decoded.wav'
        with encoded.open('wb') as out:
            shutil.copyfileobj(stream, out)
        if decode is None:
            subprocess.run([exe, '-s', '-d', '--keep-foreign-metadata-if-present',
                            '-o', str(decoded), str(encoded)], check=True, capture_output=True)
        else:
            decode(encoded, decoded)
        with decoded.open('rb', buffering=0) as out:
            yield out


def audio_info(path):
    with open_segment(path) as stream:
        rate, count = stream_info(stream)
        if rate <= 0:
            raise ValueError('Invalid recording sample rate')
        if not count and Path(stream.name).suffix == '.flac':
            try:
                with wave_source(stream) as decoded:
                    result = stream_info(decoded)
                    if not result[1]:
                        raise ValueError('Recording length unavailable')
                    return result
            except subprocess.CalledProcessError as exc:
                raise ValueError('Recording length unavailable') from exc
        return rate, count


def require_frames(actual, promised, name, *, error=ValueError):
    """Recordings shorter than the promised frame count raise."""
    if actual < promised:
        raise error(f'{name}: recording ended early ({actual} of {promised} frames)')


def stream_info(stream):
    """Rate and promised frames, leaving the open recording at its beginning."""
    try:
        header = stream.read(12)
        if header[:4] == b'fLaC':
            info = header[8:] + stream.read(14)
            packed = int.from_bytes(info[10:18], 'big')
            return packed >> 44, packed & ((1 << 36) - 1)
        if header[:4] != b'RIFF' or header[8:] != b'WAVE':
            raise ValueError(f'{stream.name}: invalid recording header')
        rate = align = frames = None
        while chunk := stream.read(8):
            tag, size = chunk[:4], struct.unpack('<I', chunk[4:])[0]
            if tag == b'fmt ':
                fmt = stream.read(size)
                rate = struct.unpack_from('<I', fmt, 4)[0]
                align = struct.unpack_from('<H', fmt, 12)[0]
                if size & 1:
                    stream.read(1)
            elif tag == b'data':
                frames = size
                if not align:
                    raise ValueError(f'{stream.name}: incomplete recording header')
                offset = stream.tell()
                actual = stream.seek(0, 2) - offset
                require_frames(actual // align, size // align, stream.name)
                break
            else:
                stream.seek(size + (size & 1), 1)
        if rate is None or not align or frames is None:
            raise ValueError(f'{stream.name}: incomplete recording header')
        return rate, frames // align
    except struct.error as exc:
        raise ValueError(f'{stream.name}: incomplete recording header') from exc
    finally:
        stream.seek(0)


def sample_offset(path):
    match = re.search(r'-\d{8}T\d{4}Z-s(\d{20})(?:\.pending)?\.(?:wav|flac|json)$', Path(path).name)
    return int(match[1]) if match else None


def offset_segments(path):
    """Map absolute source offsets to files for an offset-named family."""
    path = Path(path)
    side = metadata(path)
    if side is None or not any(sample_offset(name) is not None for name in side['segments']):
        return None
    result = {}
    pattern = re.compile(re.escape(path.stem) + r'(?:-l[0-9a-f]+)?-\d{8}T\d{4}Z-s\d{20}\.(wav|flac)')
    for name in side['segments']:
        first = sample_offset(name)
        if not pattern.fullmatch(name) or first is None or first in result:
            raise ValueError('Recording sidecar names an invalid segment')
        result[first] = stored(path.parent / name)
    return dict(sorted(result.items()))


def _policy(path):
    path = Path(path).absolute().with_suffix('.wav')
    for root in path.parents:
        try:
            index = json.loads((root / 'recording.json').read_text())
        except (OSError, ValueError):
            continue
        refs = [(name, lane, None) for name, lane in index.get('lanes', {}).items()]
        refs += [(name, ref, cid) for cid, contact in index.get('contacts', {}).items()
                 for name, ref in contact.get('lanes', {}).items()]
        for name, ref, cid in refs:
            if not ref.get('source') or (root / ref['source']).absolute().with_suffix('.wav') != path:
                continue
            rows = [row for row in index.get('segments', [])
                    if row.get('lane') == name and row.get('contact_id') == cid
                    and all(row.get(key) == ref.get(key) for key in ('source_id', 'index_id'))]
            rows += _abandoned(root, name, ref, cid, rows)
            return root, index, ref, sorted(rows, key=lambda r: r['actual'][0])
    return None


def _abandoned(root, name, ref, cid, rows):
    """Segments on disk the index never listed, once their session is gone, read as far as their journals vouch.

    The index lists a segment as it is sealed, so a session that dies leaves its
    open segment out, and a freshly sealed one too until its row is published.
    Each is named by its first sample. A segment found both staged and published
    is read once, under its published name.
    """
    family = Path(ref['source'])
    if _session_holds(root):
        return []
    directory = root / family.parent
    listed = {Path(row['source']).with_suffix('').name for row in rows}
    stem = re.escape(family.stem) + '(?:-l' + name.encode().hex() + ')?'
    pattern = re.compile(r'(\.?)(' + stem + r'-\d{8}T\d{4}Z-s(\d{20}))(\.pending)?\.(wav|flac)')
    try:
        names = [entry.name for entry in os.scandir(directory)]
    except OSError:
        return []
    chosen = {}
    # Published before staged, and a WAV before the FLAC storage is replacing it with.
    for match in sorted(filter(None, map(pattern.fullmatch, names)),
                        key=lambda m: (bool(m[4]), m[5] == 'flac')):
        if match[2] not in listed:
            chosen.setdefault(match[2], match)
    found = []
    for _, match in sorted(chosen.items()):
        try:
            with open_segment(directory / match[0]) as stream:
                state = ('unindexed' if not isinstance(stream, _Unsealed) else
                         'partial' if stream.partial else 'unsealed')
                rate, frames = stream_info(stream)
        except (OSError, ValueError):
            continue
        if not frames and state != 'partial':
            continue
        first = int(match[3])
        row = dict(source=str(family.parent / match[0]), lane=name, rate=rate, samples=frames,
                   actual=[first, first + frames], state=state,
                   source_id=ref.get('source_id'), index_id=ref.get('index_id'))
        if cid is not None:
            row['contact_id'] = cid
        found.append(row)
    return found


def intervals(path, *, start=None, stop=None):
    """Expected absolute half-open bounds and paths, without reading PCM."""
    policy = _policy(path)
    if policy is not None and policy[3]:
        root, _, _, rows = policy
        return [(tuple(row['actual']), stored(root / row['source'])) for row in rows
                if (start is None or row['actual'][1]>start) and (stop is None or row['actual'][0]<stop)]
    offsets = offset_segments(path)
    if offsets is not None:
        capacity = (metadata(path) or {}).get('segment_samples')
        return [((first, first + audio_info(part)[1]), part) for first, part in offsets.items()
                if (stop is None or first<stop) and
                (start is None or capacity is None or first+capacity>start)]
    parts, capacity = indexed(path)
    result, end = [], 0
    for i, part in parts.items():
        first = i * capacity if capacity is not None else end
        if capacity is not None and ((stop is not None and first>=stop)
                                     or (start is not None and first+capacity<=start)):
            continue
        if capacity is None:
            try:
                side = json.loads(Path(part).with_suffix('.json').read_text())
                # A window saved off the stream's clock records its end as null.
                if side.get('start_stream_sample') is not None:
                    first = side['start_stream_sample']
                elif side.get('end_stream_sample') is not None and 'samples' in side:
                    first = side['end_stream_sample'] - side['samples']
            except (OSError, ValueError):
                pass
        end = first + audio_info(part)[1]
        result.append(((first, end), part))
    return result


def status(path):
    """Policy availability and expected coverage survive moved audio files."""
    policy = _policy(path)
    if policy is None:
        try:
            spans = intervals(path)
            count = sum(hi - lo for (lo, hi), _ in spans)
            return dict(state='available', actual=[spans[0][0][0], spans[-1][0][1]],
                        expected_samples=count, available_samples=count,
                        segments=[dict(source=str(p), actual=list(bounds)) for bounds, p in spans])
        except (OSError, ValueError):
            return dict(state='unavailable', actual=None, expected_samples=None,
                        available_samples=0, segments=[])
    root, index, ref, rows = policy
    available_samples, segments = 0, []
    for row in rows:
        item = dict(row)
        try:
            rate, frames = audio_info(root / row['source'])
            # A segment its writer still fills only grows past what the index recorded.
            grown = row.get('state') == 'unsealed' and frames > row['samples']
            if rate != row['rate'] or (frames != row['samples'] and not grown):
                raise ValueError('Recording length or rate mismatch')
            item['available'] = True
            available_samples += row['samples']
        except (OSError, ValueError):
            item['available'] = False
        segments.append(item)
    actual = ref.get('actual', [ref.get('origin'), ref.get('position')])
    expected = sum(r['samples'] for r in rows)
    state = ('disabled' if index.get('policy') == 'off' else
             'unavailable' if ref.get('state') in ('failed', 'disabled') else
             'contact-only' if index.get('policy') == 'contacts' and 'kind' not in ref else
             'unavailable' if available_samples < expected else
             'pending' if not rows or any(r.get('state') != 'finalized' for r in rows) else
             'available')
    return dict(state=state, actual=actual, expected_samples=expected,
                available_samples=available_samples, gaps=ref.get('gaps', []), segments=segments)


def indexed(path, capacity=3600 * 48000):
    """Return segment indices without closing holes; legacy files use index zero."""
    return _indexed(path, capacity)[:2]


def _indexed(path, capacity):
    """`indexed`, and whether the session index's rows chose the segments."""
    path = Path(path)
    policy = _policy(path)
    if policy is not None and policy[3]:
        root, _, ref, rows = policy
        side = metadata(path) or {}
        capacity = side.get('segment_samples', capacity * ref['rate'] // 48000)
        return {i: stored(root / row['source']) for i, row in enumerate(rows)}, capacity, True
    legacy = stored(path)
    if legacy.is_file():
        return {0: legacy}, None, False
    side = metadata(path)
    if side is None:
        return {0: legacy}, None, False
    offsets = offset_segments(path)
    if offsets is not None:
        return dict(enumerate(offsets.values())), side.get('segment_samples', capacity), False
    pattern = re.compile(re.escape(path.stem) + r'-(\d{8}T\d{4}Z)\.(wav|flac)')
    found = {path.parent / Path(name).with_suffix('.wav').name for name in side['segments']}
    capacity = side.get('segment_samples', capacity)
    start = datetime.fromisoformat(side['started_utc'].replace('Z', '+00:00'))
    rate = side.get('samplerate') or audio_info(min(found))[0]
    result = {}
    for part in sorted(found):
        match = pattern.fullmatch(part.name)
        if match is None:
            raise ValueError('Recording sidecar names an invalid segment')
        stamp = datetime.strptime(match[1], '%Y%m%dT%H%MZ').replace(tzinfo=timezone.utc)
        # Names have minute precision; the recording epoch can include seconds.
        index = round((stamp.timestamp() - int(start.timestamp() // 60) * 60) * rate / capacity)
        expected = datetime.fromtimestamp(start.timestamp() + index * capacity / rate, timezone.utc)
        if index < 0 or expected.strftime('%Y%m%dT%H%MZ') != pattern.fullmatch(part.name)[1] or index in result:
            raise ValueError('Recording segments have inconsistent timestamps')
        result[index] = stored(part)
    return result, capacity, False


def segments(path, capacity=3600 * 48000):
    parts, capacity, rows = _indexed(path, capacity)
    # The index's rows name a dead session's staged segments, which the family sidecar cannot.
    offsets = None if rows else offset_segments(path)
    if offsets is not None:
        end = rate = None
        for first, part in offsets.items():
            current_rate, frames = audio_info(part)
            if end is not None and (first != end or rate != current_rate):
                raise ValueError('Contact recording is not yet completely written (gap or rate change)')
            end, rate = first + frames, current_rate
    if capacity is not None and offsets is None:
        if set(parts) != set(range(max(parts) + 1)):
            raise ValueError('Contact recording is not yet completely written (missing segment)')
        rate = end = None
        for index, part in parts.items():
            try:
                current_rate, frames = audio_info(part)
            except FileNotFoundError:
                raise ValueError('Contact recording is not yet completely written (missing segment)') from None
            if rate is not None and current_rate != rate:
                raise ValueError('Recording segments have different sample rates')
            rate = current_rate
            # A segment named by its first sample may end short of capacity; it must meet the next one.
            first = sample_offset(part)
            if first is not None:
                if end is not None and first != end:
                    raise ValueError('Contact recording is not yet completely written (gap or rate change)')
                end = first + frames
            elif index < max(parts) and frames != capacity:
                raise ValueError('Contact recording is not yet completely written (short segment)')
    return [parts[index] for index in sorted(parts)]


def refuse_occupied(path):
    path = Path(path)
    pattern = re.compile(r'\.?' + re.escape(path.stem) + r'-\d{8}T\d{4}Z(?:-s\d{20})?(?:\.pending)?\.(wav|flac)')
    if any(p.exists() or p.is_symlink() for p in (path, path.with_suffix('.flac'))) or (
            path.parent.exists() and any(pattern.fullmatch(p.name) for p in path.parent.iterdir())):
        raise FileExistsError(f'Recording family already exists: {path}')



def size_bytes(path):
    total = 0
    for part in segments(path):
        with open_segment(part) as stream:
            total += os.fstat(stream.fileno()).st_size
    return total


def available(path):
    try:
        path = base(path)
        policy = _policy(path)
        if policy is not None and (policy[1].get('policy') == 'off'
                                   or policy[2].get('state') in ('disabled', 'failed')):
            return False
        parts = [p for _, p in intervals(path)] if policy is not None and policy[3] else segments(path)
        for part in parts:
            with open_segment(part):
                pass
        return True
    except (OSError, ValueError):
        return False


if __name__ == '__main__':
    import sys
    sys.exit(0 if available(sys.argv[1]) else 1)
