# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The report file: a zip of named parts and a manifest that vouches for them.

docs/REPORT.md describes the format. A report comes from a stranger, so reading
one takes nothing on trust: only the part names below exist, each part is
written under this module's own name for it, and every size is counted as the
bytes arrive rather than believed from a header.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import wave
import zipfile

FORMAT, VERSION = 'hfmodem-contact-report', 1
MANIFEST = 'manifest.json'
MB = 1 << 20
#: Every part a version 1 report may hold, and the most bytes each may unpack to.
PARTS = {
    'report.txt': 1 * MB, 'contact.json': 4 * MB, 'settings.json': 1 * MB, 'computer.json': 1 * MB,
    'timing.json': 4 * MB, 'log.txt': 8 * MB, 'events.jsonl': 8 * MB,
    **{f'audio/{name}.{kind}': 256 * MB for name in ('received', 'sent') for kind in ('flac', 'wav')},
}
#: The longest recording opened, at whatever rate it was made; far past any contact.
LONGEST_S = 2 * 3600
RATES = (8000, 192000)


DAMAGED = 'the file is damaged, or is not a contact report'


class BadReport(ValueError):
    """The file is not a report this version can open safely."""


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(target, folder, names, manifest):
    """Zip `names` from `folder` with their manifest; the finished file appears whole or not at all."""
    target = Path(target)
    rows = [dict(name=name, size=(folder / name).stat().st_size, sha256=digest(folder / name)) for name in names]
    manifest = dict(format=FORMAT, version=VERSION, **manifest, parts=rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f'.{target.name}.{os.getpid()}')
    try:
        with zipfile.ZipFile(partial, 'x', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(MANIFEST, json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
            for name in names:
                archive.write(folder / name, name, compress_type=(
                    zipfile.ZIP_STORED if name.endswith('.flac') else zipfile.ZIP_DEFLATED))
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _bounded(archive, info, limit):
    """The entry's bytes in blocks, refused at the first one past `limit`."""
    count, stream = 0, None
    try:
        stream = archive.open(info)
        while True:
            # A decompressor meets a stranger's bytes here, and has its own error for each way they can be wrong.
            try:
                block = stream.read(1 << 16)
            except Exception:
                raise BadReport(DAMAGED) from None
            if not block:
                return
            count += len(block)
            if count > limit:
                raise BadReport(f'{info.filename} unpacks to more than {limit // MB} MB')
            yield block
    finally:
        if stream is not None:
            stream.close()


def _manifest(archive, entries):
    if MANIFEST not in entries:
        raise BadReport('not a contact report: it has no manifest')
    try:
        manifest = json.loads(b''.join(_bounded(archive, entries[MANIFEST], MB)))
    except (ValueError, RecursionError) as error:
        if isinstance(error, BadReport):
            raise
        raise BadReport('the manifest is not readable') from None
    if not isinstance(manifest, dict) or manifest.get('format') != FORMAT:
        raise BadReport('not a contact report')
    if manifest.get('version') != VERSION:
        raise BadReport(f'report format {str(manifest.get("version"))[:20]!r}; this hfmodem reads version '
                        f'{VERSION}, so a newer one may be needed')
    return manifest


def _table(archive):
    """The entries by name, once every name is one a report may have."""
    entries = {}
    infos = archive.infolist()
    if len(infos) > len(PARTS) + 1:
        raise BadReport('the file holds more entries than a report has parts')
    for info in infos:
        name = info.orig_filename
        if name != MANIFEST and name not in PARTS:
            raise BadReport(f'{ascii(name)[:80]} is not a part of a report')
        if name in entries:
            raise BadReport(f'{name} appears twice')
        if info.flag_bits & 1:
            raise BadReport('the file is encrypted')
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise BadReport(DAMAGED)
        entries[name] = info
    if any({f'audio/{name}.flac', f'audio/{name}.wav'} <= set(entries) for name in ('received', 'sent')):
        raise BadReport('the same recording appears twice')
    return entries


def _promised(manifest, entries):
    rows = manifest.get('parts')
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise BadReport('the manifest lists no parts')
    promised = {row.get('name') if isinstance(row.get('name'), str) else None: row for row in rows}
    if len(promised) != len(rows) or set(promised) != set(entries) - {MANIFEST}:
        raise BadReport('the parts do not match the manifest')
    return promised


def unpack(source, folder):
    """Check `source` and write its parts, recordings decoded, under the new directory `folder`.

    Returns the manifest and `{'received': (wav, rate, samples), ...}`. What each recording says of
    itself is checked before anything is written, and what it really holds before `folder` exists:
    a report that fails any check leaves nothing behind.
    """
    folder = Path(folder)
    source = Path(source)
    source.open('rb').close()
    try:
        archive = zipfile.ZipFile(source)
    except Exception:
        raise BadReport(DAMAGED) from None
    with archive:
        entries = _table(archive)
        manifest = _manifest(archive, entries)
        promised = _promised(manifest, entries)
        recordings = [name for name in promised if name.startswith('audio/')]
        for name in recordings:
            _header(next(_bounded(archive, entries[name], PARTS[name]), b''), name)
        folder.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(prefix=f'.{folder.name}-', dir=folder.parent))
        try:
            for name in promised:
                target = staged / name
                target.parent.mkdir(exist_ok=True)
                sha, size = hashlib.sha256(), 0
                with target.open('xb') as out:
                    for block in _bounded(archive, entries[name], PARTS[name]):
                        out.write(block)
                        sha.update(block)
                        size += len(block)
                if (size, sha.hexdigest()) != (promised[name].get('size'), promised[name].get('sha256')):
                    raise BadReport(f'{name} does not match its checksum; the file is damaged')
            decoded = {}
            for name in recordings:
                wav, rate, samples = decode(staged / name)
                decoded[wav.stem] = folder / 'audio' / wav.name, rate, samples
            (staged / MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            staged.rename(folder)
        finally:
            shutil.rmtree(staged, ignore_errors=True)
    return manifest, decoded


def _allowed(rate, channels, bits, samples, name):
    if (channels, bits) != (1, 16) or not RATES[0] <= rate <= RATES[1]:
        raise BadReport(f'{name}: expected one 16-bit channel')
    if samples > LONGEST_S * rate:
        raise BadReport(f'{name} is longer than two hours')


def _header(head, name):
    """The rate a recording claims, refused where its own first bytes already rule it out."""
    if name.endswith('.wav'):
        try:
            with wave.open(io.BytesIO(head), 'rb') as audio:
                rate = audio.getframerate()
                _allowed(rate, audio.getnchannels(), audio.getsampwidth() * 8, audio.getnframes(), name)
                return rate
        except (wave.Error, EOFError, struct.error):
            raise BadReport(f'{name} is not a WAV recording') from None
    if len(head) < 42 or head[:4] != b'fLaC' or head[4] & 0x7f:
        raise BadReport(f'{name} is not a FLAC recording')
    packed = int.from_bytes(head[18:26], 'big')
    rate = packed >> 44
    _allowed(rate, (packed >> 41 & 7) + 1, (packed >> 36 & 31) + 1, packed & (1 << 36) - 1, name)
    return rate


def decode(path):
    """A recording as a WAV beside it, its rate, and the samples really there."""
    path = Path(path)
    with path.open('rb') as stream:
        rate = _header(stream.read(1 << 16), path.name)
    if path.suffix == '.wav':
        samples = 0
        with wave.open(str(path), 'rb') as audio:
            while block := audio.readframes(1 << 16):
                samples += len(block) // 2
            if samples != audio.getnframes():
                raise BadReport(f'{path.name} is cut short')
        return path, rate, samples
    from hfhost.executables import executable_path
    try:
        flac = executable_path('flac', required=True)
    except (OSError, RuntimeError):
        raise BadReport('its recording is FLAC; install the flac program and try again') from None
    command = [flac, '-d', '-s', '-c', '--force-raw-format', '--endian=little', '--sign=signed', str(path)]
    target = path.with_suffix('.wav')
    samples = 0
    with (subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as run,
          wave.open(str(target), 'wb') as out):
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        # Counted as it arrives: the header's own length may be a lie.
        while block := run.stdout.read(1 << 18):
            samples += len(block) // 2
            if samples > LONGEST_S * rate:
                run.kill()
                raise BadReport(f'{path.name} is longer than two hours')
            out.writeframes(block)
    if run.returncode or not samples:
        raise BadReport(f'{path.name} does not decode')
    return target, rate, samples
