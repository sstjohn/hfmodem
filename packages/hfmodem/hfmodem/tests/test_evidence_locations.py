# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Neutral citations select exact operator-mapped inputs, or report absence."""
import json

import pytest
from hfmodem.evidence_locations import resolve, UnmappedEvidence
from hfmodem.tests.evidence import require_input

ID = 'a' * 64
CITATION = 'data/evidence/' + ID


@pytest.mark.parametrize('isolated_outputs', [False, True])
def test_optional_and_required_inputs_use_worktree_origin_map(tmp_path, monkeypatch, isolated_outputs):
    from hfmodem.tests import evidence

    source, _ = mapping(tmp_path)
    monkeypatch.setattr(evidence, 'RECORD', tmp_path)
    monkeypatch.delenv('HFMODEM_DATA_DIR', raising=False)
    if isolated_outputs:
        monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'outputs'))
    citation = CITATION + '/record.log'
    assert evidence.optional_path(citation) == source
    assert evidence.require_input(citation) == source


def test_explicit_map_directory_overrides_worktree_origin(tmp_path, monkeypatch):
    from hfmodem.tests import evidence

    source, map_file = mapping(tmp_path)
    monkeypatch.setattr(evidence, 'RECORD', tmp_path / 'unrelated')
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(map_file.parent))
    assert evidence.optional_path(CITATION + '/record.log') == source


def mapping(tmp_path, *, leaf='record.log'):
    source = tmp_path / 'private-input' / (leaf or 'session')
    source.parent.mkdir()
    if leaf:
        source.write_bytes(b'original recording bytes\r\n')
    else:
        source.mkdir()
        (source / 'child.log').write_text('child')
    path = tmp_path / 'operator-data/evidence-map.json'
    path.parent.mkdir()
    path.write_text(json.dumps(dict(schema=1, entries={ID:dict(location=str(source), leaf=leaf)})))
    return source, path


def test_original_bytes_and_line_suffix(tmp_path):
    source, path = mapping(tmp_path)
    got = resolve(CITATION + '/record.log:12-19', map_file=path)
    assert got == source
    assert got.read_bytes() == b'original recording bytes\r\n'
    assert resolve('ordinary.txt', tmp_path) == tmp_path / 'ordinary.txt'


def test_directory_children_and_relocated_data_root(tmp_path, monkeypatch):
    source, path = mapping(tmp_path, leaf='')
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(path.parent))
    assert resolve(CITATION + '/child.log').read_text() == 'child'
    assert require_input(CITATION + '/child.log') == source / 'child.log'
    assert resolve(tmp_path / CITATION / 'child.log') == source / 'child.log'
    for suffix in ('/../elsewhere', '//elsewhere'):
        with pytest.raises(ValueError, match='child path'):
            resolve(CITATION + suffix)


def test_missing_map_and_missing_id_are_explicit(tmp_path):
    with pytest.raises(UnmappedEvidence, match=ID):
        resolve(CITATION, map_file=tmp_path / 'absent.json')
    _, path = mapping(tmp_path)
    with pytest.raises(UnmappedEvidence, match='b' * 64):
        resolve('data/evidence/' + 'b' * 64, map_file=path)
    with pytest.raises(ValueError, match='basename'):
        resolve(CITATION + '/wrong.log', map_file=path)


def test_optional_evidence_skips_unmapped_only(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    with pytest.raises(pytest.skip.Exception, match='Unmapped evidence ID'):
        require_input(CITATION)
    (tmp_path / 'evidence-map.json').write_text('{invalid')
    with pytest.raises(json.JSONDecodeError):
        require_input(CITATION)
