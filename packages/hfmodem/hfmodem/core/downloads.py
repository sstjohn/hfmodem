# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Files other stations send us, saved under names they chose."""
import os
from pathlib import Path
import tempfile
import unicodedata

_MAX_NAME = 255


def _unsafe(c):
    return c in '/\\:<>|' or unicodedata.category(c).startswith('C')


def is_flat(name):
    """Whether a name is a plain file name that every system can hold."""
    return (0 < len(name.encode('utf-8', 'replace')) <= _MAX_NAME and name == name.strip()
            and not name.endswith('.') and not any(map(_unsafe, name)))


def flat(name):
    """The nearest plain file name, for a link that would send a refused file again."""
    name = name.replace('\\', '/').rsplit('/', 1)[-1]
    name = ''.join('_' if _unsafe(c) else c for c in name).strip().rstrip('. ')
    stem, dot, end = name.rpartition('.')
    end = dot + end if stem and len(end) < 16 else ''
    room = _MAX_NAME - len(end.encode())
    return name[:len(name) - len(end)].encode()[:room].decode(errors='ignore').rstrip('. ') + end or 'file'


def save_file(root, name, data):
    """Publish only a completed file, in a unique locally generated directory."""
    if not is_flat(name):
        raise ValueError('Unsafe file name')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='bbs-', dir=root))
    temporary = directory / ('.partial-download' if name == '.partial' else '.partial')
    destination = directory / name
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
