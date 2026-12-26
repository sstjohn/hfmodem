# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Files another project publishes, fetched once at a fixed revision into the operator's data."""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from hfmodem.core.paths import installed_data

HOW = 'console data init'
_LIMIT = 64 << 20


def data_root() -> Path:
    named = os.environ.get('HFMODEM_DATA_DIR')
    if named:
        return Path(named).expanduser()
    checkout = Path(__file__).resolve().parents[4] / 'operator-data'
    return checkout if checkout.is_dir() else installed_data()


@dataclass(frozen=True)
class PublicFile:
    """`url` holds `{revision}` where the revision goes; `sha256` is of the whole file."""
    name: str
    url: str
    revision: str
    sha256: str
    licence: str

    def __post_init__(self) -> None:
        if not self.url.startswith('https://') or '{revision}' not in self.url:
            raise ValueError(f'{self.name}: the address is https and names its revision')

    def path(self, root: Path | None = None) -> Path:
        return (root or data_root()) / 'public-data' / self.sha256[:16] / self.name

    def read(self, root: Path | None = None) -> bytes | None:
        """The file if it was fetched and is still whole."""
        try:
            data = self.path(root).read_bytes()
        except OSError:
            return None
        return data if hashlib.sha256(data).hexdigest() == self.sha256 else None

    def fetch(self, root: Path | None = None) -> Path:
        """Download the file unless it is already here; keep nothing that fails its hash."""
        path = self.path(root)
        if self.read(root) is not None:
            return path
        with urlopen(self.url.format(revision=self.revision), timeout=60) as reply:
            data = reply.read(_LIMIT + 1)
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f'{self.name}: the download is not the file expected, and was not kept')
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(handle, 'wb') as out:
                out.write(data)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return path
