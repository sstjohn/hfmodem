# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF binary LDPC graphs."""
from hashlib import sha256
import json

import numpy as np
import pytest

from hfmodem.core import paths
from hfmodem.kahu import fec, tables


def test_ldpc_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'cache_dir', lambda: tmp_path)
    monkeypatch.setattr(tables, 'PACKAGED', tmp_path / 'missing')
    tables._load.cache_clear()
    data = fec.tables()
    assert json.loads((tmp_path / 'kahu' / 'tables.json').read_bytes()) == data
    assert data is fec.tables()
    lengths = list(map(len, data['BASE']))
    assert len(lengths) == 50
    assert sum(lengths) == 217
    for size in (16, 90):
        shifts = data[f'SHIFT_{size}']
        assert list(map(len, shifts)) == lengths
        assert all(0 <= shift < size for row in shifts for shift in row)
    raw = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    assert sha256(raw).hexdigest() == 'd390dd77ed169f36cb27bfb4204ef410eeb23b1d8091a1a4788c02986de1e737'


@pytest.mark.parametrize('size', [16, 90])
def test_punctured_round_trip(size):
    code = fec.binary_code(size)
    bits = np.random.default_rng(42).integers(2, size=16*size, dtype=np.uint8)
    sent = code.encode(bits)
    assert sent.shape == (64*size,)
    assert np.array_equal(code.decode(1.0 - 2.0 * sent), bits)


def test_disk_cache(tmp_path, monkeypatch):
    data = fec.tables()
    path = tmp_path / 'tables.json'
    path.write_text(json.dumps(dict(data, SHIFT_90=[])))
    monkeypatch.setattr(tables, 'generate', lambda: (data, {}))
    assert tables._read_or_generate(path) == data
    monkeypatch.setattr(tables, 'generate', lambda: pytest.fail('expected a cache hit'))
    assert tables._read_or_generate(path) == data


def test_packaged_tables_and_fallback(tmp_path, monkeypatch):
    data = fec.tables()
    packaged = tmp_path / 'assets/tables.json'
    cache = tmp_path / 'kahu/tables.json'
    cache.parent.mkdir()
    cache.write_text(json.dumps(data))
    tables.package(packaged, cache)
    assert packaged.read_bytes() == json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    monkeypatch.setattr(tables, 'PACKAGED', packaged)
    monkeypatch.setattr(paths, 'cache_dir', lambda: tmp_path)
    monkeypatch.setattr(tables, 'generate', lambda: pytest.fail('unexpected generation'))
    tables._load.cache_clear()
    assert fec.tables() == data
    packaged.write_text(json.dumps(dict(data, BASE=[])))
    tables._load.cache_clear()
    assert fec.tables() == data
    with pytest.raises(ValueError, match='digest mismatch'):
        tables.package(tmp_path / 'wheel.json', packaged)


def test_no_compiler(monkeypatch, tmp_path):
    monkeypatch.setenv('CC', 'no-ion-compiler')
    with pytest.raises(tables.NoCompiler, match='release wheel or a C11 compiler'):
        tables._read_or_generate(tmp_path / 'missing')
