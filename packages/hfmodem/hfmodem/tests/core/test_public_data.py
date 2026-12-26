# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import hashlib
import io

import pytest

from hfmodem.core import public_data

DATA = b'words\n'


def published(monkeypatch, data):
    asked = []
    monkeypatch.setattr(public_data, 'urlopen', lambda url, timeout: asked.append(url) or io.BytesIO(data))
    return asked


FILE = public_data.PublicFile('words.txt', 'https://example.org/{revision}/words.txt', 'abc',
                              hashlib.sha256(DATA).hexdigest(), 'CC0-1.0')


def test_a_file_is_fetched_once_and_read_back(monkeypatch, tmp_path):
    asked = published(monkeypatch, DATA)
    assert FILE.read(tmp_path) is None
    FILE.fetch(tmp_path)
    FILE.fetch(tmp_path)
    assert asked == ['https://example.org/abc/words.txt'] and FILE.read(tmp_path) == DATA


def test_a_file_that_fails_its_hash_is_neither_kept_nor_read(monkeypatch, tmp_path):
    published(monkeypatch, b'something else')
    with pytest.raises(ValueError, match='not kept'):
        FILE.fetch(tmp_path)
    assert not [p for p in tmp_path.rglob('*') if p.is_file()]
    published(monkeypatch, DATA)
    path = FILE.fetch(tmp_path)
    path.write_bytes(DATA[:-1])
    assert FILE.read(tmp_path) is None
