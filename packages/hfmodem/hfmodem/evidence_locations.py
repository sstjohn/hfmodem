# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Resolve public evidence citations using the operator's unshipped local map.

IDs identify storage citations, not content. Input hashes remain hashes of the
original bytes. A map is never needed to build the public site from its snapshots.
"""
from __future__ import annotations

import json
from functools import lru_cache
import os
from pathlib import Path
import re

TREE = Path(__file__).resolve().parents[3]
_CITATION = re.compile(r'(?:^|/)data/evidence/([0-9a-f]{64})(?:/(.*))?$')


class UnmappedEvidence(FileNotFoundError):
    """The operator has not supplied a location for this evidence ID."""


@lru_cache(maxsize=4)
def _load_map(path: Path, modified: int, size: int):
    return json.loads(path.read_text())


def resolve(value: str | Path, root: Path | None = None, *, map_file: Path | None = None) -> Path:
    """Resolve a citation (including a line suffix or directory child).

    Ordinary paths retain their existing root-relative meaning. Neutral IDs
    require an explicit local mapping; no basename search or guessed file is used.
    """
    text = re.sub(r':\d+(?:-\d+)?$', '', str(value)).rstrip('/')
    match = _CITATION.search(text)
    if not match:
        path = Path(value)
        return (root / path) if root is not None else path
    ident, tail = match.groups()
    if map_file is None:
        data = os.environ.get('HFMODEM_DATA_DIR')
        directory = Path(data).expanduser() if data else (root or TREE) / 'operator-data'
        map_file = directory / 'evidence-map.json'
        if not data and not map_file.is_file() and root is not None:
            map_file = TREE / 'operator-data/evidence-map.json'
    try:
        stat = map_file.stat()
        document = _load_map(map_file, stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        raise UnmappedEvidence(f'Unmapped evidence ID {ident}: local map missing: {map_file}') from None
    if document.get('schema') != 1 or not isinstance(document.get('entries'), dict):
        raise ValueError(f'Invalid evidence map: {map_file}')
    row = document['entries'].get(ident)
    if row is None:
        raise UnmappedEvidence(f'Unmapped evidence ID {ident} in {map_file}')
    path = Path(row['location']).expanduser()
    if not path.is_absolute():
        path = map_file.parent / path
    if tail and tail.startswith('/'):
        raise ValueError(f'Invalid evidence child path for {ident}')
    parts = Path(tail or '').parts
    leaf = row.get('leaf', '')
    if leaf:
        if not parts or parts[0] != leaf:
            raise ValueError(f'Evidence basename does not match map for {ident}')
        parts = parts[1:]
    if any(part in ('.', '..') for part in parts):
        raise ValueError(f'Invalid evidence child path for {ident}')
    return path.joinpath(*parts)
