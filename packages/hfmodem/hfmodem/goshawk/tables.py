# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Data2G pilot phases and point sets."""
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

RECORDINGS = Path(__file__).with_name('assets')
BUILT = Path(__file__).with_name('tables.json')


@cache
def load():
    if BUILT.is_file():
        return json.loads(BUILT.read_bytes())

    from hfmodem.core.paths import cache_dir
    from .measure import recover

    key = sha256(b'Data2G tables v1')
    for path in sorted(RECORDINGS.glob('*.flac')):
        key.update(path.name.encode())
        key.update(path.read_bytes())
    target = cache_dir() / 'data2g' / key.hexdigest() / 'tables.json'
    try:
        tables = json.loads(target.read_bytes())
        digest = tables.pop('checksum')
        if digest == sha256(json.dumps(tables).encode()).hexdigest():
            return tables
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass

    tables = recover(RECORDINGS)
    digest = sha256(json.dumps(tables).encode()).hexdigest()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile('w', dir=target.parent, delete_on_close=False) as f:
            json.dump(dict(tables, checksum=digest), f)
            f.close()
            Path(f.name).replace(target)
    except OSError:
        pass
    return tables
