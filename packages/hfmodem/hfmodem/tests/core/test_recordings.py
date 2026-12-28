# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recordings that ship with the program, and tables kept from them."""
import json
from pathlib import Path

import pytest

import hfmodem
from hfmodem.core import paths
from hfmodem.core.recordings import flac, kept

SHIPPED = Path(hfmodem.__file__).parent


@pytest.mark.parametrize('name, rate, length', [
    ('caracara/assets/walking.flac', 8000, 158720), ('osprey/assets/t1/frame-01.flac', 4000, 52480),
    ('goshawk/assets/pilot-1200.flac', 8000, 2464), ('goshawk/assets/set-a.flac', 8000, 58912)])
def test_the_shipped_recordings_are_read_and_damage_is_noticed(name, rate, length):
    data = (SHIPPED / name).read_bytes()
    assert flac(data)[0] == rate and len(flac(data)[1]) == length
    for at in (20, 45, len(data) // 2):
        spoiled = bytearray(data)
        spoiled[at] ^= 4
        with pytest.raises(ValueError):
            flac(spoiled)
    for cut in (0, 30, 44, 50, len(data) // 2, len(data) - 5):
        with pytest.raises(ValueError):
            flac(data[:cut])


def test_a_table_is_worked_out_once(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'cache_dir', lambda: tmp_path)
    worked = []

    def work():
        worked.append(1)
        return [1, 2]

    def verified(table):
        if table != [1, 2]:
            raise ValueError('not the table')
        return table

    assert kept('a/b.json', verified, work) == kept('a/b.json', verified, work) == [1, 2] and len(worked) == 1
    (tmp_path / 'a/b.json').write_text('[1]')
    assert kept('a/b.json', verified, work) == [1, 2] and len(worked) == 2
    assert json.loads((tmp_path / 'a/b.json').read_text()) == [1, 2]
    (tmp_path / 'file').write_text('')
    assert kept('file/b.json', verified, work) == [1, 2]
    with pytest.raises(ValueError, match='not the table'):
        kept('c.json', verified, lambda: [3])
