# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Captures on disk. **The writer never normalises.**

`shrike/session.py` used to scale every file it wrote to 0.8 peak. A capture that
came off the codec with 9.60% of its samples against the rail then measured 0.00%
railed when read back, so the one fault that makes a recording undecodable no
matter what the far end did is invisible in a normalised file. A
normalising writer does not lose accuracy, it loses *the* measurement — the level
a capture had is a property of the receive chain, and once divided out it is not
recoverable from anything.

So: samples go to disk as they arrive, clipped to int16 full scale and no more,
and a JSON sidecar lands beside every file before the WAV is written. The sidecar
is unconditional because the decision "this one does not need levels" is the
decision that produced the corpus of files nobody can grade. It carries
`normalised_on_write` as a positive statement rather than by omission: the corpus
holds files from both eras and a reader has to be able to tell which it has.

Railed is measured against full scale, never against the capture's own peak, and
`core.levels` owns that threshold. Reading is the same job in reverse: full scale
is 32768, so a sample written at the rail reads back at the rail.

`write` is for a capture already in hand; `CaptureRecorder` is the same
convention for one that arrives a block at a time and outlives the memory to hold
it. Both live here so a recording from any stack in this tree grades the same.

Continuous recordings use one hour of native-rate samples per segment,
avoiding multi-GB RIFF files and bounding open writer state to one segment.
The base path names the recording; only its timestamped segments exist on disk.

Everything here works in WAV; at rest a recording is FLAC. `store` turns a closed
WAV into a FLAC that decodes back to the same bytes, header and all, and deletes
the WAV only once that is proven. `source` opens one file in either form;
`segments` resolves a recording and `read` concatenates it.
"""
from __future__ import annotations

import atexit
import errno
from contextlib import contextmanager, nullcontext
from functools import partial
import hashlib
import io
import json
import logging
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
import zlib
from math import gcd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hfhost.recordings import _EXTENT, _JOURNAL, Extents, _hold, extents, journal_path, live  # noqa: F401 -- re-exported for existing importers

from . import levels
from .capture_identity import _absolute

log = logging.getLogger(__name__)
SEGMENT_SAMPLES = 3600 * 48000
#: How long an exit waits for an interrupted `store`, which first ends the hash it is in.
STORE_STOP_S = 5
_HEADER = struct.Struct('<4sI4s4sIHHIIHH4sI')


def _header(rate, frames):
    """The 44-byte header of a mono int16 WAV holding `frames`."""
    return _HEADER.pack(b'RIFF', 36 + 2 * frames, b'WAVE', b'fmt ', 16, 1, 1, rate, 2 * rate, 2, 16,
                        b'data', 2 * frames)


def _write_json(path: Path, facts: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', suffix='.partial', delete=False) as out:
            temporary = Path(out.name)
            json.dump(facts, out, indent=2)
            out.write('\n')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recording_base(path: str | Path) -> Path:
    from hfhost.recordings import base
    return base(path)


def segments(path: str | Path) -> list[Path]:
    """Stored segments on their original timebase; incomplete interiors raise."""
    from hfhost.recordings import segments as resolve
    return resolve(path, SEGMENT_SAMPLES)


def stored(path: str | Path) -> Path:
    from hfhost.recordings import stored as resolve
    return resolve(path)


@contextmanager
def opened_source(path, *, deadline=None):
    """One file in WAV form, held open across storage replacement."""
    from hfhost.recordings import open_segment
    from .capture_identity import validate_artifact
    with open_segment(_absolute(path)) as stream:
        validate_artifact(Path(stream.name))
        with decoded(stream, deadline=deadline) as out:
            yield out


def decoded(stream, *, deadline=None):
    """An open WAV or FLAC as the WAV it was written as."""
    from hfhost.recordings import wave_source
    decode = _flac if deadline is None else partial(_flac, deadline=deadline)
    return wave_source(stream, decode=lambda encoded, out:
                       decode('-d', '--keep-foreign-metadata-if-present', '-o', out, encoded))


def source(path: str | Path):
    """What to hand `wave.open` or `wavfile.read` for one file; never concatenates segments.

    A WAV on disk comes back as its open file, so it is read in place and
    survives storage replacing it; a stored one as the original WAV's bytes.
    """
    from hfhost.recordings import open_segment
    from .capture_identity import validate_artifact
    stream = open_segment(_absolute(path))
    validate_artifact(Path(stream.name))
    if Path(stream.name).suffix != '.flac':
        return stream
    with stream, decoded(stream) as out:
        return io.BytesIO(out.read())


def read_pcm(path):
    from hfhost.recordings import require_frames
    with opened_source(path) as stream, wave.open(stream, 'rb') as audio:
        raw = audio.readframes(audio.getnframes())
        require_frames(len(raw) // (audio.getnchannels() * audio.getsampwidth()),
                       audio.getnframes(), stream.name)
        return audio.getparams(), raw


def pcm_frames(path, block):
    from hfhost.recordings import require_frames
    with opened_source(path) as stream, wave.open(stream, 'rb') as audio:
        received = 0
        while raw := audio.readframes(block):
            received += len(raw)
            yield audio.getparams(), raw
        require_frames(received // (audio.getnchannels() * audio.getsampwidth()),
                       audio.getnframes(), stream.name)


def store(path: str | Path, *, ownership=None, stop=None) -> dict:
    """Keep the closed WAV at `path` as FLAC, byte for byte, and delete the WAV.

    Returns sidecar fields: `wav`, the name of the file now holding the
    recording, and `sha256`, the original WAV's, which the FLAC decodes back
    to. Anything short of a verified round trip leaves the WAV in place and
    says why under `kept`. Never raises: this runs as recorders close, and a
    recording is worth more than its compression. An event given as `stop` ends
    the work early when set, which is no fault: whoever set it stores the WAV next.
    """
    path = Path(path)
    if ownership is not None:
        ownership.audio.check()
        if _absolute(path) != _absolute(ownership.audio.path):
            raise ValueError('Recording ownership path differs')
    flac = path.with_suffix(".flac")
    part = path.with_suffix(".flac.part") if ownership is None else None
    flac_tool = _flac if stop is None else partial(_flac, stop=stop)
    try:
        facts = {"wav": path.name, "sha256": _sha256(path)}
    except OSError as exc:
        return _kept({"wav": path.name}, f"unreadable: {exc}")
    try:
        wave.open(str(path)).close()
    except (wave.Error, EOFError) as exc:
        return _kept(facts, f"not integer PCM, the only kind FLAC holds ({exc})")
    try:
        if ownership is not None:
            part, reserved = ownership.container.temporary()
            reserved.close()
        flac_tool("-5", "--keep-foreign-metadata", "-o", part, path)
        with tempfile.TemporaryDirectory() as tmp:
            back = Path(tmp) / path.name
            flac_tool("-d", "--keep-foreign-metadata", "-o", back, part)
            if _sha256(back) != facts["sha256"]:
                return _kept(facts, "the FLAC does not decode back to this WAV")
        if ownership is None:
            part.replace(flac)
        else:
            if _sha256(path) != facts['sha256']:
                return _kept(facts, 'the owned WAV changed during compression')
            facts['container_sha256'] = _sha256(part)
            facts['container_artifact_id'] = ownership.container.record['artifact_id']
            from .capture_identity import audio_metadata
            prior = audio_metadata(path)
            ownership.sidecar.update({k: v for k, v in prior.items()
                                      if k not in ownership.audio.record and
                                      k not in ('metadata_version', 'previous_sha256')} |
                                     facts | {'wav': flac.name})
            ownership.container.publish_file(part)
        path.unlink()
    except OSError as exc:
        if stop is not None and stop.is_set():
            return facts | {"kept": "interrupted"}
        return _kept(facts, str(exc))
    finally:
        if part is not None:
            part.unlink(missing_ok=True)
    return facts | {"wav": flac.name}


def store_into(sidecar: Path, path: Path, *, stop=None) -> bool:
    """`store` one closed segment and name the result in its recording's sidecar.
    False when `stop` ended it first, the WAV then whole and still to be stored."""
    facts = store(path, stop=stop)
    if 'kept' in facts and stop is not None and stop.is_set():
        return False
    _name_stored(sidecar, path, facts)
    return True


def _name_stored(sidecar: Path, path: Path, facts: dict) -> None:
    try:
        side = json.loads(sidecar.read_text())
        named = {path.name: facts['wav']}
        side['segments'] = [named.get(name, name) for name in side['segments']]
        side['wav'] = named.get(side['wav'], side['wav'])
        if len(side['segments']) == 1:
            side |= facts
        _write_json(sidecar, side)
    except (OSError, ValueError, KeyError) as exc:
        log.warning("%s: sidecar not updated: %s", sidecar.name, exc)


def _claim_stores(sidecar: Path, wait: float = 0):
    """The open lock of the one process storing this recording's segments, or None.

    A recorder that stores behind its close holds it from its first sample, so
    a free lock beside unstored segments means their owner is gone.
    """
    path, end = sidecar.with_suffix('.store.lock'), time.monotonic() + wait
    while True:
        lock = path.open('ab')
        try:
            _hold(lock)
            # The last owner removes the file, perhaps between our open and our lock.
            if os.path.samestat(os.fstat(lock.fileno()), path.stat()):
                return lock
        except FileNotFoundError:
            pass
        except BlockingIOError:
            if time.monotonic() >= end:
                lock.close()
                return None
            time.sleep(.1)
        lock.close()


def _release_stores(lock) -> None:
    path = Path(lock.name)
    if os.name != 'nt':
        path.unlink(missing_ok=True)
        lock.close()
        return
    lock.close()
    try:
        path.unlink(missing_ok=True)    # Windows removes no open file: the next owner's stays.
    except PermissionError:
        pass


def _finish_stores(sidecar: Path, *, stop=None) -> bool:
    """Store what a claimed recording still names as WAV. False when `stop` ended it."""
    try:
        side = json.loads(sidecar.read_text())
        paths = [sidecar.with_name(name) for name in side['segments']]
    except (OSError, ValueError, KeyError) as exc:
        log.warning("%s: segments not stored: %s", sidecar.name, exc)
        return True
    for path in paths:
        path.with_suffix('.flac.part').unlink(missing_ok=True)
        if path.suffix != '.wav' or 'kept' in side:
            continue
        flac = path.with_suffix('.flac')
        if path.is_file():
            if not store_into(sidecar, path, stop=stop):
                return False
        elif flac.is_file():        # stored, and stopped before the sidecar said so
            with opened_source(flac) as original:
                sha = hashlib.file_digest(original, 'sha256').hexdigest()
            _name_stored(sidecar, path, {'wav': flac.name, 'sha256': sha})
    return True


def finish_stores(root: Path, pattern: str, wait: float = 0) -> None:
    """Finish the stores under `root` whose owner is gone; `pattern` matches their sidecars."""
    for sidecar in sorted(Path(root).glob(pattern)):
        beside = sidecar.parent
        if not any((*beside.glob(sidecar.stem + '*.wav'), *beside.glob(sidecar.stem + '*.flac.part'))):
            continue
        try:
            if (lock := _claim_stores(sidecar, wait)) is None:
                continue
            try:
                _finish_stores(sidecar)
            finally:
                _release_stores(lock)
        except (OSError, ValueError) as exc:
            log.warning("%s: segments not stored: %s", sidecar, exc)


def store_behind(sidecar: Path, log_path: Path, lock) -> None:
    """Store closed segments without holding up their recorder's owner.

    An hour of audio takes longer to compress than a session may take to close.
    The WAVs and their sidecar are complete already, so a thread does it, and a
    process that exits first leaves the rest to a child that outlives it.
    `lock` is the recorder's claim, released once everything is stored.
    """
    stop, stored_all = threading.Event(), threading.Event()

    def run():
        if _finish_stores(sidecar, stop=stop):
            stored_all.set()
            _release_stores(lock)
            atexit.unregister(hand_over)

    def hand_over():
        stop.set()
        worker.join(STORE_STOP_S)
        if not stored_all.is_set():
            if not worker.is_alive():
                lock.close()
            store_detached(sidecar.parent, sidecar.name, log_path, exiting=True)

    worker = threading.Thread(target=run, name='capture-store', daemon=True)
    atexit.register(hand_over)
    worker.start()


def resume_stores(root: Path, pattern: str) -> None:
    """At a start: finish, in a low-priority child, stores an earlier process left."""
    root = Path(root)
    wavs = pattern.removesuffix('.json') + '*'
    if _flac_exe() and any(next(root.glob(wavs + kind), None) for kind in ('.wav', '.flac.part')):
        try:
            store_detached(root, pattern, root / 'store.log')
        except OSError as exc:
            log.warning("earlier recordings stay WAV for now: %s", exc)


# A child started beside a live audio stream inherits what this process shares with
# its own children, the rig claim among it, and lets go of it before anything else.
_STORE = ("import os, sys; os.closerange(3, 1024); "
          "hasattr(os, 'setsid') and os.getpgrp() != os.getpid() and os.setsid(); "
          "import time; from pathlib import Path; "
          "from hfmodem.core.childproc import lower_priority; from hfmodem.core.wav import finish_stores; "
          "lower_priority(19); root, pattern, wait = sys.argv[1:]; "
          "print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), root, pattern, flush=True); "
          "finish_stores(Path(root), pattern, float(wait))")


def store_detached(root: Path, pattern: str, log_path: Path, *, exiting=False) -> None:
    """`finish_stores` in a child that outlives this process, waiting for an exiting one's claims."""
    package = str(Path(__file__).resolve().parents[2])
    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, (package, os.environ.get("PYTHONPATH"))))}
    command = [sys.executable, "-c", _STORE, str(root), pattern, str(60 if exiting else 0)]
    with Path(log_path).open("ab") as out:
        streams = dict(stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env)
        if os.name == 'nt':
            _detach_windows(command, exiting, streams)
        else:
            # close_fds=False without a new session is what permits posix_spawn: see `_flac`.
            subprocess.Popen(command, start_new_session=exiting, close_fds=exiting, **streams)


_NO_WINDOW, _NEW_GROUP, _BREAKAWAY = 0x08000000, 0x00000200, 0x01000000
_LAUNCH = ("import subprocess, sys; subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, "
           f"stdout=sys.stdout, stderr=sys.stderr, creationflags={_NO_WINDOW | _NEW_GROUP})")


def _detach_windows(command, exiting, streams):
    """Outside the console, the launcher's Job and the launcher's child tree.

    The launcher ends every descendant it can trace through living parents, so a
    short-lived parent starts the store and is gone before this returns. A Job
    that lets nothing leave ends the store with the chat: at an exit it is then
    left whole for the next start, and at a start it runs as an ordinary child.
    """
    try:
        subprocess.run([sys.executable, "-I", "-S", "-c", _LAUNCH, *command], timeout=10,
                       creationflags=_NO_WINDOW | _NEW_GROUP | _BREAKAWAY, **streams)
    except PermissionError:
        if not exiting:
            subprocess.Popen(command, creationflags=_NO_WINDOW | _NEW_GROUP, **streams)


def _flac_exe() -> str | None:
    from hfhost.executables import executable_path      # brings ssl, which a reader of WAV does without
    return executable_path("flac")


def _plain(arg) -> str:
    r"""`arg` without the `\\?\` form of a Windows path, which flac cannot open."""
    arg = str(arg)
    if arg.startswith('\\\\?\\UNC\\'):
        return '\\\\' + arg[8:]
    return arg.removeprefix('\\\\?\\')


def _flac(*args, stop=None, deadline=None) -> None:
    if not (exe := _flac_exe()):
        raise OSError("no `flac` on PATH to store or read FLAC recordings")
    # On POSIX, the absolute path and close_fds=False enable posix_spawn
    # without forking a process holding a live audio stream.
    with subprocess.Popen([exe, "-s", "-f", *map(_plain, args)], close_fds=os.name == "nt",
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as run:
        while True:
            try:
                timeout = None if stop is None else .1
                if deadline is not None:
                    timeout = max(0., deadline - time.monotonic())
                _, said = run.communicate(timeout=timeout)
                break
            except subprocess.TimeoutExpired:
                if deadline is not None:
                    run.kill()
                    raise TimeoutError from None
                if stop.is_set():
                    run.kill()
    if run.returncode:
        raise OSError(f"flac {' '.join(map(str, args))}: {said.strip()}")


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _kept(facts: dict, why: str) -> dict:
    log.warning("%s stays WAV: %s", facts["wav"], why)
    return facts | {"kept": why}


def analysis_bounds(path):
    """The absolute sample bounds a whole-source analysis reads, known before its PCM is allocated."""
    from hfhost.recordings import intervals
    spans = intervals(path)
    return spans[0][0][0], spans[-1][0][1]


def read(path: str | Path, target_fs: int | None = None, *, start=None, stop=None) -> np.ndarray:
    """First channel of a WAV as float in [-1, 1], resampled to `target_fs` if given.

    Read through scipy rather than the `wave` module, which handles PCM only and
    raises `unknown format: 3` on WAVE_FORMAT_IEEE_FLOAT. That is not an exotic
    corner: 192 of the 196 recordings in the PACTOR off-air captures are float, so
    every entry point that reached audio through `wave` silently saw four files
    where there were 196, and the corpus's longest run of real PACTOR-1 packets
    sat unread the whole time.
    """
    if start is None and stop is None:
        chunks = []
        rate = None
        for segment in segments(path):
            fs, x = _read_one(segment)
            if rate is not None and rate != fs:
                raise ValueError('Recording segments have different sample rates')
            rate = fs
            chunks.append(x)
        x = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        if target_fs and rate != target_fs:
            from scipy.signal import resample_poly
            g = gcd(int(rate), int(target_fs))
            x = resample_poly(x, target_fs // g, rate // g)
        return x
    chunks = []
    rate = None
    from hfhost.recordings import intervals
    spans = intervals(path, start=start, stop=stop)
    if not spans:
        raise ValueError('Recording interval unavailable')
    first = spans[0][0][0] if start is None else start
    last = spans[-1][0][1] if stop is None else stop
    if last < first:
        raise ValueError('Invalid recording interval')
    end = first
    for (lo, hi), segment in spans:
        a, b = max(first, lo), min(last, hi)
        if a >= b:
            continue
        if a != end:
            raise ValueError('Recording gap or missing interval')
        fs, x = _read_one(segment, start=a - lo, stop=b - lo)
        if rate is not None and rate != fs:
            raise ValueError('Recording segments have different sample rates')
        rate = fs
        chunks.append(x)
        end = b
    if end != last:
        raise ValueError('Recording interval unavailable')
    x = np.concatenate(chunks) if len(chunks) > 1 else chunks[0] if chunks else np.empty(0)
    if target_fs and rate != target_fs:
        from scipy.signal import resample_poly
        g = gcd(int(rate), int(target_fs))
        x = resample_poly(x, target_fs // g, rate // g)
    return x


def _read_one(path, *, start=None, stop=None):
    from scipy.io import wavfile
    from hfhost.recordings import require_frames, stream_info
    with opened_source(path) as stream:
        is_riff = stream.read(4) == b'RIFF'
        stream.seek(0)
        promised = stream_info(stream)[1] if is_riff else None
        if start is not None or stop is not None:
            raw_stream = _selected_wave(stream, start or 0, stop)
            fs, raw = wavfile.read(raw_stream)
        else:
            fs, raw = wavfile.read(stream, mmap=Path(stream.name).suffix == '.wav')
        if promised is not None and start is None and stop is None:
            require_frames(len(raw), promised, stream.name)
    a = np.asarray(raw)
    if a.ndim > 1:
        a = a[:, 0]
    if np.issubdtype(a.dtype, np.unsignedinteger):
        # 8-bit WAV is unsigned with the midpoint as silence, so scaling without
        # removing it leaves a ~0.5 DC pedestal. A noncoherent tone detector
        # survives that; anything that squares the samples to estimate an SNR
        # reports the pedestal instead of the signal.
        half = (np.iinfo(a.dtype).max + 1) / 2
        x = (a.astype(np.float64) - half) / half
    elif np.issubdtype(a.dtype, np.integer):
        x = a.astype(np.float64) / -np.iinfo(a.dtype).min
    else:
        x = a.astype(np.float64)
    return fs, x


def _selected_wave(stream, start, stop):
    """Select RIFF data bytes before scipy allocates or converts samples."""
    import struct
    header = stream.read(12)
    if header[:4] != b'RIFF' or header[8:] != b'WAVE':
        raise ValueError('Invalid WAV header')
    fmt = None
    while chunk := stream.read(8):
        tag, size = struct.unpack('<4sI', chunk)
        if tag == b'fmt ':
            fmt = stream.read(size)
            if size & 1:
                stream.read(1)
        elif tag == b'data' and fmt is not None:
            align = struct.unpack_from('<H', fmt, 12)[0]
            end = size // align if stop is None else stop
            if not 0 <= start <= end <= size // align:
                raise ValueError('Recording interval unavailable')
            stream.seek(start * align, 1)
            data = stream.read((end - start) * align)
            if len(data) != (end - start) * align:
                raise ValueError('Recording ended early')
            body = (b'WAVEfmt ' + struct.pack('<I', len(fmt)) + fmt + b'\0' * (len(fmt) & 1)
                    + b'data' + struct.pack('<I', len(data)) + data + b'\0' * (len(data) & 1))
            return io.BytesIO(b'RIFF' + struct.pack('<I', len(body)) + body)
        else:
            stream.seek(size + (size & 1), 1)
    raise ValueError('Incomplete WAV header')


def write(path: str | Path, audio: np.ndarray, fs: int, *,
          channels: int = 1, ownership=None, **facts) -> dict:
    """Write mono float samples as int16 PCM at `fs`, and the sidecar beside them.

    `fs` is required. A WAV writer with a default rate is how a 12 kHz capture
    ends up labelled 48 kHz, and nothing downstream can tell.

    `facts` join the sidecar as they are given — `xruns`, `source`, whatever the
    caller knows and the samples do not say. The returned dict is what was
    written, for a caller that wants to log it.
    """
    path = Path(path)
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    side = _sidecar(path, x, fs, channels) | facts
    # Before the WAV, so a writer that dies mid-file still leaves the levels: the
    # audio without them is a recording nobody can grade, and the sidecar without
    # the audio at least says what was there.
    if ownership is None:
        _write_json(path.with_suffix('.json'), side)
    else:
        if _absolute(path) != _absolute(ownership.audio.path):
            raise ValueError('Recording ownership path differs')
        if path.exists() or path.is_symlink():
            raise FileExistsError('Owned recording already exists')
        ownership.sidecar.update(side | {'capture_state': 'partial'})

    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1).reshape(-1)
    temporary = None
    sink = None
    if ownership is not None:
        temporary, sink = ownership.audio.temporary()
    try:
        with wave.open(str(path) if sink is None else sink, "wb") as w:
            w.setnchannels(channels)
            w.setsampwidth(2)
            w.setframerate(fs)
            w.writeframes(pcm.tobytes())
    finally:
        if sink is not None:
            sink.close()
    if ownership is not None:
        ownership.audio.publish_file(temporary)
        return ownership.sidecar.update(side | {'capture_state': 'finalized', 'sha256': _sha256(path)})
    return side


def _sidecar(path: Path, x: np.ndarray, fs: int, channels: int) -> dict:
    peak_dbfs = levels.peak_dbfs(x)
    rms = float(np.sqrt(x @ x / x.size)) if x.size else 0.0
    return {
        "wav": path.name,
        "samplerate": int(fs),
        "channels": int(channels),
        "samples": int(x.size),
        "duration_s": round(x.size / fs, 3),
        "peak": round(float(np.abs(x).max()) if x.size else 0.0, 6),
        # `null` for digital silence, which is -inf dBFS and is a real reading. A
        # floor like -120 would be a plausible-looking number for a measurement
        # that was not made, and JSON cannot carry the honest one.
        "peak_dbfs": round(peak_dbfs, 2) if np.isfinite(peak_dbfs) else None,
        "rms_dbfs": round(20 * np.log10(rms), 2) if rms > 0 else None,
        "railed_pct": round(levels.railed_ppm(x) / 1e4, 4),
        "normalised_on_write": False,
    }


def sealed(path):
    """True when a WAV's header sizes agree with its length, as its writer left them at seal."""
    with Path(path).open('rb') as stream:
        head = stream.read(_HEADER.size)
        size = stream.seek(0, os.SEEK_END)
    if len(head) < _HEADER.size:
        return False
    riff, total, kind, fmt, *_, data, length = _HEADER.unpack(head)
    return (riff, kind, fmt, data) == (b'RIFF', b'WAVE', b'fmt ', b'data') and (
        total, length) == (size - 8, size - _HEADER.size)


def repair(path, rate, frames):
    """Give a crashed segment the header for its first `frames` samples, and nothing after them.

    The repair is a copy that replaces the segment atomically; the segment as
    found stays beside it, linked as `<stem>.crashed.wav`, whose path returns.
    """
    path = Path(path)
    kept = path.with_name(path.stem + '.crashed.wav')
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.partial')
    try:
        with path.open('rb') as source, temporary.open('xb') as out:
            out.write(_header(rate, frames))
            source.seek(_HEADER.size)
            remaining = 2 * frames
            while remaining:
                data = source.read(min(remaining, 1 << 20))
                if not data:
                    raise ValueError(f'{path}: shorter than its verified samples')
                out.write(data)
                remaining -= len(data)
            out.flush()
            os.fsync(out.fileno())
        if not kept.exists():
            os.link(path, kept)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    if os.name != 'nt':
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    return kept


class _Pcm:
    """Mono int16 PCM appended after a header whose sizes are written once, at seal.

    Nothing rewrites bytes already written while the segment grows, so a crash
    tears no committed audio; until seal the header promises no samples. Samples
    wait in memory for `flush`, which writes them, with the header the first
    time, in one write: a drainer pass costs each segment one write however its
    runs are cut. `frames` counts the samples in the file. The handle is
    unbuffered, so no failed write is left in a buffer to land later.
    """

    def __init__(self, handle, rate):
        self.handle, self.rate, self.frames, self._end = handle, rate, 0, 0
        self._pending, self._pending_frames = [_header(rate, 0)], 0

    def writeframes(self, data):
        self._pending.append(data)
        self._pending_frames += len(data) // 2

    def flush(self):
        if not self._pending_frames:
            return
        data, frames = b''.join(self._pending), self._pending_frames
        # Dropped whether or not the write lands: a failed segment is sealed, never retried.
        self._pending, self._pending_frames = [], 0
        try:
            self._write(data)
        except BaseException:
            # A torn write is cut back, so the sealed header counts every byte after it.
            self.handle.truncate(self._end)
            raise
        self._end += len(data)
        self.frames += frames

    def close(self):
        self.flush()
        self.handle.seek(0)
        self._write(_header(self.rate, self.frames))

    def _write(self, data):
        data = memoryview(data)
        while data:
            written = self.handle.write(data)
            if not written:
                raise OSError(errno.EIO, 'short write')
            data = data[written:]


class SegmentedWriter:
    """Mono int16 PCM on a session timebase; `closed` owns segment disposition.

    A sample-clock writer journals its real-audio runs beside each segment.
    `listing`, when given, publishes the segment list in place of `publication`;
    `sealing(path, seal)`, when given, takes a closed segment's header write and
    close, handed over once every sample has reached the file. `writing()` is a
    context each disk write of a sample-clock segment runs in.
    """

    def __init__(self, path, *, rate, closed, ownership=None, defer_finalize=False,
                 publication=None, listing=None, sealing=None, started=None, report=None,
                 sample_clock=False, sample_stem=None, writing=nullcontext):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rate = rate
        self.segment_samples = max(1, SEGMENT_SAMPLES * rate // 48000)
        self._defer_finalize = defer_finalize
        self._publication = publication
        self._listing = listing or publication
        self._sealing = sealing
        self._writing = writing if sample_clock else nullcontext
        self._report = report
        self._staged = {}
        if rate <= 0 or self.segment_samples <= 0:
            raise ValueError('Recording rate and segment capacity must be positive')
        self.started = int(ownership.started if ownership is not None else
                           time.time() if started is None else started)
        self.samples = 0
        self._occupied = 0
        self._sample_index = 0
        self.sample_clock = sample_clock
        self.sample_stem = sample_stem or self.path.stem
        self.position = None
        self.error = None
        self.paths = []
        self._unwritten = set()
        self.owners = {}
        self._ownership = ownership
        self._closed_segment = closed
        self._wav = self._handle = self._journal = None
        self._extent = None
        self._extents = bytearray()
        self._index = None
        self._finished = False
        from hfhost.recordings import refuse_occupied
        refuse_occupied(self.path)
        self._failed_index = None
        self._tickets = {}
        self._admission_lock = threading.RLock()
        if not sample_clock:
            self._open(0)

    def sample_path(self, first):
        stamp = time.strftime('%Y%m%dT%H%MZ', time.gmtime(self.started))
        return self.path.with_name(f'{self.sample_stem}-{stamp}-s{first:020d}.wav')

    def set_position(self, first):
        if self.position is not None and first != self.position:
            self.seal()
        self.position = first

    def seal(self):
        """Close the current segment while preserving the next source position."""
        try:
            self._finish()
        finally:
            if self.sample_clock and self._occupied:
                self._sample_index += 1
                self._occupied = 0

    def make_room(self, count):
        """Seal now if `count` more samples would overflow the open segment, so they start the next one."""
        if self._occupied and self._occupied + count > self.segment_samples:
            self.seal()

    def layout(self, count):
        """Planned segments as (index, path, within, count) on the source clock."""
        within = self._occupied
        index = self._sample_index
        position = self.position
        path = self.paths[-1] if self._wav is not None else self.sample_path(position - within)
        while count > 0:
            size = min(count, self.segment_samples - within)
            yield index, path, within, size
            count -= size
            position += size
            index, within, path = index + 1, 0, self.sample_path(position)

    def _open(self, index):
        stamp = time.strftime('%Y%m%dT%H%MZ', time.gmtime(
            self.started + index * self.segment_samples / self.rate))
        path = self.path.with_name(f'{self.path.stem}-{stamp}.wav')
        if self.sample_clock:
            path = self.sample_path(self.position)
        owner = None
        physical = path
        if self._ownership is not None:
            if self._publication is None:
                owner = self._reserve_owner(index)
                self._owner_opened(owner, path)
            else:
                ticket = self._tickets.get(index)
                if index or self.sample_clock:
                    physical = path.with_name('.' + path.stem + '.pending.wav')
                    self._staged[path] = physical
                def prepare():
                    owner = self._reserve_owner(index, ticket)
                    self.owners[path] = owner
                    self._owner_opened(owner, path)
                self._publication(prepare)
        journal = None
        with self._writing():
            if self.sample_clock:
                journal = journal_path(physical).open('xb') if owner is None else owner.journal.open()
            try:
                if journal is not None:
                    _hold(journal)
                buffering = 0 if self.sample_clock else -1
                handle = (physical.open('xb', buffering=buffering) if owner is None
                          else owner.audio.open(buffering=buffering))
            except BaseException:
                if journal is not None:
                    journal.close()
                raise
        self._segment_failed = False
        self._listed = False
        self._written = 0
        self._occupied = 0
        self.paths.append(path)
        self.owners.setdefault(path, owner)
        self._handle, self._journal = handle, journal
        if self.sample_clock:
            self._wav = _Pcm(handle, self.rate)
        else:
            self._wav = wave.open(handle, 'wb')
            self._wav.setnchannels(1)
            self._wav.setsampwidth(2)
            self._wav.setframerate(self.rate)
            self._wav.writeframes(b'')
        handle.flush()
        self._payload = _HEADER.size if self.sample_clock else handle.tell()
        if journal is not None:
            with self._writing():
                journal.write(_JOURNAL.pack(b'HFXT', 1, 1, self.rate, 2, self._payload))
                journal.flush()
        with self._admission_lock:
            self._index = index
            self._tickets.pop(index, None)
        if not self.sample_clock:
            self._publish_segments()

    def _reserve_owner(self, index, ticket=None):
        if index == 0 and not self.sample_clock:
            from .capture_identity import Recording
            self._ownership.audio.check()
            return Recording(self._ownership.audio, self._ownership.container,
                             self._ownership.sidecar.segment(self._ownership.audio))
        return (ticket or self._tickets[index]).reserve()

    def _owner_opened(self, owner, path):
        owner.sidecar.update({'wav': path.name, 'samplerate': self.rate,
                              'channels': 1, 'samples': 0, 'capture_state': 'ongoing',
                              'recording_artifact_id': self._ownership.audio.record['artifact_id']})

    def _publish_segments(self):
        facts = {
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(self.started)),
            'samplerate': self.rate, 'segment_samples': self.segment_samples,
            'samples': self.samples}
        paths = tuple(p for p in self.paths if p not in self._unwritten)
        def publish():
            segments = []
            for path in paths:
                try:
                    path = stored(path)
                except Exception:
                    pass
                segments.append(path.name)
            facts['segments'] = segments
            if self._ownership is None:
                _write_json(self.path.with_suffix('.json'), facts)
            else:
                self._ownership.sidecar.update(facts)
        if self._listing is None:
            publish()
        else:
            self._listing(publish)

    @property
    def stored_paths(self):
        paths = []
        for path in self.paths:
            try:
                path = stored(path)
            except Exception:
                pass
            paths.append(path)
        return paths

    def _finish(self):
        if self._wav is None:
            return
        path = self.paths[-1]
        error = None
        if self.sample_clock:
            try:
                self._flush_pcm()
            except Exception as exc:
                error = exc
        writer, self._wav = self._wav, None
        handle, self._handle = self._handle, None
        # A write may let other threads in (`writing`), so none runs between
        # the hand-off and `closed` recording the segment the hand-off names.
        if self._journal is not None:
            journal, self._journal = self._journal, None
            try:
                with journal:
                    self._write_extents(journal)
            except Exception as exc:
                error = error or exc
            finally:
                self._extent = None
                self._extents.clear()

        def seal():
            try:
                writer.close()
            finally:
                handle.close()
        try:
            if self._sealing is None:
                seal()
            else:
                handle.flush()
                self._sealing(path, seal)
        except Exception as exc:
            error = exc
            try:
                handle.close()
            except Exception:
                pass
        samples, failed = self._written, bool(error or self._segment_failed)
        def publish():
            if self._ownership is None:
                return
            owner = self.owners[path]
            if owner is None:
                raise ValueError('Recording segment ownership is unavailable')
            if path in self._staged:
                # The journal first: a published WAV always has the runs that say which samples are audio.
                if owner.journal is not None:
                    owner.journal.publish_file(journal_path(self._staged[path]))
                owner.audio.publish_file(self._staged[path])
            owner.sidecar.update({'wav': path.name, 'samplerate': self.rate,
                                  'channels': 1, 'samples': samples,
                                  'capture_state': ('partial' if failed else
                                                    'storing' if self._defer_finalize else 'finalized'),
                                  'recording_artifact_id': self._ownership.audio.record['artifact_id'],
                                  **({} if self._defer_finalize else {'sha256': _sha256(path)})})
        try:
            if self._publication is None:
                publish()
            else:
                self._publication(publish)
        except Exception as exc:
            error = error or exc
        if error is not None:
            self._report_failure(error, self._index)
        if self.sample_clock and not self._listed:
            # No sample ever reached the file: the index records the segment, the listing never names it.
            self._unwritten.add(path)
        try:
            self._closed_segment(path)
            self._publish_segments()
        except Exception as exc:
            error = error or exc
        if error is not None:
            self._report_failure(error, self._index)
            raise error

    def _report_failure(self, error, index):
        report = self._failed_index != index or self.error is None
        self._failed_index = index
        self.error = self.error or error
        self._segment_failed = True
        if report:
            try:
                message = f'Recording {self.path}: {type(error).__name__}: {error}'
                if self._report is None:
                    print(message, file=sys.stderr, flush=True)
                else:
                    self._report(message)
            except Exception:
                pass

    def write_converted(self, frame, convert):
        before = self.samples
        try:
            self.writeframes(convert(frame))
        except Exception as error:
            remaining = len(frame) - (self.samples - before)
            if remaining > 0:
                self.abandon(remaining, error)
            raise

    def abandon(self, samples, error):
        """A frame that could not become PCM still occupied session time."""
        while samples:
            index, within = divmod(self.samples, self.segment_samples)
            count = min(samples, self.segment_samples - within)
            self._report_failure(error, index)
            self.samples += count
            samples -= count
            if self.samples % self.segment_samples == 0:
                try:
                    self._finish()
                except Exception:
                    pass

    def writeframes(self, pcm):
        self._frames(pcm, audio=True)

    def fill(self, pcm):
        """Silence standing in for lost samples: written, never journaled as audio."""
        self._frames(pcm, audio=False)

    def _frames(self, pcm, *, audio):
        if self._finished:
            raise ValueError('Segmented writer is closed')
        pcm = memoryview(pcm)
        if len(pcm) % 2:
            raise ValueError('Mono int16 PCM requires whole samples')
        error = None
        offset = 0
        while offset < len(pcm):
            if self.sample_clock:
                index, _, within, _ = next(self.layout((len(pcm) - offset) // 2))
            else:
                index, within = divmod(self.samples, self.segment_samples)
            count = min((len(pcm) - offset) // 2, self.segment_samples - within)
            try:
                if self._failed_index != index:
                    opened = self._wav is None or self._index != index
                    if opened:
                        self._finish()
                        self._open(index)
                    at = self._payload + 2 * self._written
                    data = pcm[offset:offset + count * 2]
                    self._wav.writeframes(data)
                    if self._journal is not None and audio:
                        self._extend(self.position, data, at)
                    self._written += count
            except Exception as exc:
                error = error or exc
                self._segment_failed = True
                self._report_failure(exc, index)
            finally:
                # Lost bytes still occupied session time, including when a disk
                # failure occurs halfway through a callback crossing a boundary.
                self.samples += count
                if self.sample_clock:
                    self.position += count
                    self._occupied += count
                offset += count * 2
            if within + count == self.segment_samples:
                try:
                    self.seal()
                except Exception as exc:
                    error = error or exc
        if error is not None:
            self.error = self.error or error
            raise error

    def queue_through(self, samples):
        with self._admission_lock:
            self._queue_through(samples)

    def _queue_through(self, samples):
        if self._ownership is None:
            return
        from .capture_identity import QueuedSegment
        if self.sample_clock:
            for index, path, _, _ in self.layout(samples - self.samples):
                if index not in self._tickets and path not in self.owners:
                    self._tickets[index] = QueuedSegment.queue(self._ownership, path, journal=True)
            return
        for index in range(1, (samples - 1) // self.segment_samples + 1):
            if index in self._tickets or index <= (self._index or 0):
                continue
            stamp = time.strftime('%Y%m%dT%H%MZ', time.gmtime(
                self.started + index * self.segment_samples / self.rate))
            path = self.path.with_name(f'{self.path.stem}-{stamp}.wav')
            self._tickets[index] = QueuedSegment.queue(self._ownership, path)

    def _extend(self, first, data, at):
        with self._admission_lock:
            extent = self._extent
            if extent is not None and extent[0] + extent[1] == first and extent[2] + 2 * extent[1] == at:
                extent[1] += len(data) // 2
                extent[3] = zlib.crc32(data, extent[3])
                return
            self._cut()
            self._extent = [first, len(data) // 2, at, zlib.crc32(data)]

    def _cut(self):
        if self._extent is not None:
            self._extents += _EXTENT.pack(*self._extent)
            self._extent = None

    def _write_extents(self, journal):
        # Only after the PCM they describe has reached the file. Only the
        # drainer flushes a sample-clock writer, whose pending samples depend on
        # it; the lock covers an owner flushing any other writer from its thread.
        with self._admission_lock:
            self._cut()
            runs = bytes(self._extents)
            self._extents.clear()
        if runs:
            with self._writing():
                journal.write(runs)
                journal.flush()

    def flush(self):
        """PCM, then the journal runs that describe it, out to the OS."""
        if self.sample_clock:
            if self._wav is not None:
                self._flush_pcm()
        elif self._handle is not None:
            self._handle.flush()
        if self._journal is not None:
            try:
                self._write_extents(self._journal)
            except Exception as exc:
                # The runs may be torn in the journal: the segment is partial, and no later write repeats them.
                with self._admission_lock:
                    self._extent = None
                    self._extents.clear()
                self._report_failure(exc, self._index)
                raise

    def _flush_pcm(self):
        try:
            with self._writing():
                self._wav.flush()
        except Exception as exc:
            # The journal never names samples the file does not hold.
            with self._admission_lock:
                self._extent = None
                self._extents.clear()
            self._written = self._wav.frames
            self._report_failure(exc, self._index)
            raise
        if not self._listed and self._wav.frames:
            # Listed once its header is in the file.
            self._listed = True
            self._publish_segments()

    def close(self):
        if not self._finished:
            self._finished = True
            self._finish()


class CaptureRecorder:
    """Everything the sound card delivered, unbroken, to segmented WAVs.

    Unbroken **includes the intervals we were keyed**, which every receive path
    here discards. The audio there is worthless — the receiver is muted — but the
    elapsed time is not, and neither is whatever a peer sent underneath it. A
    recording with the keyed stretches cut out has no timebase: a detection
    logged at a sample index cannot be located in it afterwards, and two receive
    windows either side of a transmission cannot be joined. It is also the
    specific confusion such a recording has to be able to settle. A run of
    undecoded "bursts" at a fixed offset after each of our transmissions looks
    like a station answering on a cadence, and reads instead as our own PTT cycle
    once the transmissions are visible in the same file at their true spacing.

    `push` is the sound-card callback and only queues; the bytes are written by
    `drain`, on a thread of the owner's choosing and one drainer at a time — an
    owner with a pump thread stops it before `close`; close waits for any drain
    already in progress. A file write inside a PortAudio callback is a capture
    dropout, and a dropout in the receive stream is a frame nobody can prove was missed.

    SAMPLE k OF THE FILE IS SAMPLE k OF WHAT WAS PUSHED, so a recorder armed
    before its stream starts carries the card's own index and every sample index
    the session logs is an offset into it. `facts` is what the owner knows and
    the samples do not — the index it started at, what the stream lost — and it
    joins the sidecar at `close`. Every such count is a one-way reading: non-zero
    says the indices moved off the air, zero says only that nothing reached the
    counter. The driver's xruns miss blocks a starved interpreter never accepted;
    `_LiveInput.lost` catches those and misses anything dropped upstream of the
    converter's own timestamps. `tools/clock_shortfall.py` reads the sessions
    recorded before either count existed.

    With `store_behind`, `close` returns once the WAVs and sidecar are complete
    and their FLACs are made afterwards.

    `rate` is required, for this module's reason: a writer with a default rate is
    how a 12 kHz capture ends up labelled 48 kHz. 48 kHz mono int16 costs 5.8 MB
    a minute, and the bound on a recording is the session it belongs to — there
    is deliberately no second one, because a cap that stops a recorder
    mid-session truncates exactly the thing it was taken to measure.

    A process killed outright leaves completed segments and the current WAV
    valid to its last `drain`, because
    `wave` patches the header behind every `writeframes` and seeking there
    flushes what is under it. What is missing then is the final sidecar, and its
    absent measurements (or an owned sidecar still marked ongoing) are the signal: a file
    without final measurements is a file nobody can grade, which
    is this module's rule, and here it says the recording stopped rather than
    ended.
    """

    def __init__(self, path, *, rate: int, source: str = "", ownership=None, store_behind=False) -> None:
        if store_behind and ownership is not None:
            raise ValueError('An owned recording is stored before it closes')
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.facts: dict = {}
        self._behind = store_behind
        self._claim = _claim_stores(self.path.with_suffix('.json')) if store_behind else None
        self._store_stop = threading.Event()
        self._rate = rate
        self._source = source
        self._ownership = ownership
        self._component = 'stream-' + ownership.audio.record['artifact_id'] if ownership else None
        if ownership is not None:
            if ownership.base is None:
                raise ValueError('Continuous recording requires real segment reservations')
            ownership.audio.writer.update_status(state='ongoing', pending=1, component=self._component)
        if ownership is not None:
            if _absolute(self.path) != _absolute(ownership.base or ownership.audio.path):
                raise ValueError('Recording ownership path differs')
            if self.path.exists() or self.path.is_symlink():
                raise FileExistsError('Owned continuous recording already exists')
        self._stores = ThreadPoolExecutor(max_workers=1, thread_name_prefix='capture-store')
        self._pending = []
        self._store_results = {}
        self._left = False
        self._drain_lock = threading.RLock()
        self._closing = False
        self._closing_failed = False
        self._wav = SegmentedWriter(self.path, rate=rate, closed=self._store_segment,
                                    ownership=ownership)
        self._out = self._wav
        if ownership is not None:
            ownership.sidecar.update({'wav': self._out.paths[0].name, 'samplerate': rate,
                                      'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                                   time.gmtime(self._out.started)),
                                      'channels': 1, 'samples': 0,
                                      'segment_samples': self._out.segment_samples,
                                      'segments': [self._out.paths[0].name],
                                      'capture_state': 'ongoing'})
        self._q: list[np.ndarray] = []
        self._lock = self._out._admission_lock
        self._push_error = None
        self._t0 = self._out.started
        self._queued_samples = 0
        self._n = self._railed = 0
        self._peak = self._sumsq = 0.0

    @property
    def seconds(self) -> float:
        return self._n / self._rate

    def _store_segment(self, path):
        if self._closing_failed:
            return
        if self._store_stop.is_set():        # closing: `store_behind` has it
            self._left = True
            return
        self._pending.append((path, self._stores.submit(self._store_one, path)))

    def _store_one(self, path):
        if self._store_stop.is_set():
            return
        owner = self._out.owners[path]
        facts = store(path, ownership=owner, stop=self._store_stop if self._behind else None)
        if 'kept' in facts and self._store_stop.is_set():
            return
        if owner is not None and 'kept' in facts:
            from .capture_identity import audio_metadata
            prior = audio_metadata(path)
            owner.sidecar.update({k: v for k, v in prior.items()
                                  if k not in owner.audio.record and
                                  k not in ('metadata_version', 'previous_sha256')} | facts)
        self._store_results[path] = facts

    def push(self, block: np.ndarray) -> None:
        """The sound-card callback. Queue only."""
        try:
            with self._lock:
                if self._closing:
                    return
                try:
                    self._out.queue_through(self._queued_samples + block.size)
                except Exception as error:
                    self._push_error = self._push_error or error
                self._q.append(block)
                self._queued_samples += block.size
        except Exception as error:
            self._push_error = self._push_error or error

    def drain(self) -> None:
        with self._drain_lock:
            self._drain()

    def _drain(self):
        with self._lock:
            blocks, self._q = self._q, []
        if self._wav is None:                    # a pump thread that outlived `close`
            return
        error = self._push_error
        if blocks:
            # Each write patches the header, so a drain writes its blocks as one.
            joined = np.concatenate(blocks)
            self._n += joined.size
            try:
                self._wav.write_converted(joined, self._convert)
            except Exception as exc:
                error = error or exc
        if error is not None:
            raise error

    def _convert(self, block):
        block = np.asarray(block, dtype=np.float32)
        a = np.abs(block.astype(np.float64))
        self._peak = max(self._peak, float(a.max(initial=0.0)))
        self._sumsq += float(a @ a)
        self._railed += int(np.count_nonzero(a >= levels.RAIL))
        return np.clip(np.round(block * 32768.0), -32768, 32767).astype('<i2').tobytes()

    def close(self) -> None:
        with self._drain_lock:
            with self._lock:
                self._closing = True
            self._close_locked()

    def _close_locked(self):
        if self._wav is None:
            return
        try:
            self._close()
        except BaseException:
            if self._ownership is not None:
                writer = self._ownership.audio.writer
                writer._status['failed'] = True
                try:
                    writer.update_status(
                        state='partial', written=sum(stored(p).is_file() for p in self._out.paths), partial=1,
                        component=self._component)
                except BaseException as trouble:
                    # Preserve the original recording failure; durable ongoing
                    # metadata remains conservative if the journal itself failed.
                    writer._status['journal_error'] = type(trouble).__name__
            raise
        else:
            if self._ownership is not None:
                self._ownership.audio.writer.update_status(state='finalized', written=len(self._out.paths), component=self._component)


    def _close(self) -> None:
        """Flush, close the WAV, and leave the sidecar — even if the flush fails.

        The sidecar is what states how long the file is, so a final write that
        failed without one would leave a short recording nothing can tell is
        short. It goes in the `finally` for that reason, and the failure is
        raised over the top of it for the owner to report.

        A recording that closed cleanly is then stored as FLAC, and the sidecar
        rewritten to name the file it ended up in. The first write stands until
        then, so an owner killed while the FLAC is made still leaves a graded WAV.
        """
        if self._wav is None:                    # teardown can reach here twice
            return
        error = None
        try:
            self.drain()
            if self._out.error is not None:
                raise self._out.error
            self._write_sidecar(False)
        except BaseException as exc:
            error = exc
        self._closing_failed = error is not None and self._out.error is None
        if error is not None:
            self._out._segment_failed = True
        if self._behind:
            self._store_stop.set()
        try:
            self._wav.close()
        except BaseException as exc:
            error = error or exc
        finally:
            self._wav = None
        self._stores.shutdown(wait=True)
        for _, pending in self._pending:
            try:
                pending.result()
            except BaseException as exc:
                error = error or exc
        try:
            self._write_sidecar(error is None)
        except BaseException as exc:
            error = error or exc
        if self._claim is not None:
            if self._left or any(path not in self._store_results for path, _ in self._pending):
                store_behind(self.path.with_suffix('.json'), self.path.with_suffix('.store.log'), self._claim)
            else:
                _release_stores(self._claim)
        if error is not None:
            raise error

    def _write_sidecar(self, completed):
        facts = self._sidecar()
        if len(self._out.paths) == 1 and self._ownership is None:
            facts |= self._store_results.get(self._out.paths[0], {})
        if self._ownership is None:
            _write_json(self.path.with_suffix('.json'), facts)
        else:
            self._ownership.sidecar.update(facts | {
                'capture_state': 'finalized' if completed else 'partial'})

    def _sidecar(self) -> dict:
        rms = (self._sumsq / self._n) ** 0.5 if self._n else 0.0
        return {
            "wav": stored(self._out.paths[0]).name,
            "segment_samples": self._out.segment_samples,
            "segments": [stored(p).name for p in self._out.paths],
            "source": self._source,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._t0)),
            "samplerate": self._rate,
            "channels": 1,
            "samples": self._n,
            "duration_s": round(self.seconds, 3),
            "peak": round(self._peak, 6),
            # `null` for digital silence: -inf dBFS is the honest reading and JSON
            # cannot carry it, where a floor like -120 would look like a measurement.
            "peak_dbfs": round(20 * np.log10(self._peak), 2) if self._peak > 0 else None,
            "rms_dbfs": round(20 * np.log10(rms), 2) if rms > 0 else None,
            "railed_pct": round(100.0 * self._railed / self._n, 4) if self._n else 0.0,
            "normalised_on_write": False,
        } | self.facts
