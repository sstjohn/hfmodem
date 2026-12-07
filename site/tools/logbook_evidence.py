# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Portable frame evidence and display spectra, independent of private inputs."""
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import re
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2] / 'site/logbook-evidence'
MAX_TOTAL_BYTES = 40_000_000
MAX_FILE_BYTES = 5_000_000
_temporary = tempfile.TemporaryDirectory(prefix='hfmodem-public-evidence-')
MEMBER = re.compile(r'(?:manifest|events|spectrum-strip)\.json|data/(?:symbols-[\w.-]+|waterfall-\d+)\.json(?:\.gz)?')


def binding(entry):
    """Bind observations to the selected session and original input hashes."""
    record = entry.get('source_recording', {})
    return dict(id=entry['id'], session_id=entry['session_id'], mode=entry['mode'],
                peer=entry['peer'], started_utc=entry['started_utc'],
                recording_sha256=record.get('sha256', record.get('source_sha256')),
                transcript_sha256=entry.get('transcript_sha256'))


@lru_cache(maxsize=1)
def index():
    path = ROOT / 'index.json'
    return json.loads(path.read_text()) if path.is_file() else {'schema': 1, 'entries': {}}


@lru_cache(maxsize=None)
def unpack(entry_id, digest):
    archive = ROOT / (entry_id + '.zip')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError('Published evidence archive changed: ' + entry_id)
    target = Path(_temporary.name) / (entry_id + '-' + digest)
    if target.is_dir():
        return target
    pending = Path(tempfile.mkdtemp(dir=_temporary.name, prefix='unpack-'))
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(set(names)) or not {'manifest.json', 'events.json'} <= set(names):
            raise ValueError('Incomplete or duplicate evidence members')
        for name in names:
            if not MEMBER.fullmatch(name):
                raise ValueError('Invalid evidence member: ' + name)
            raw = source.read(name)
            json.loads(raw)  # Every member is selected derived JSON, never audio/logs.
            path = pending / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0) if name.endswith('.gz') else raw)
    pending.rename(target)
    return target


def staged(entry):
    item = index()['entries'].get(entry['id'])
    if item is None:
        return None
    if item['binding'] != binding(entry):
        raise ValueError('Published evidence input binding changed: ' + entry['id'])
    return unpack(entry['id'], item['sha256'])
