# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import hashlib
import json
from pathlib import Path
import runpy

import pytest

from hfmodem.tests import evidence


@pytest.mark.parametrize('name', ['p3_established_stall_1205', 'p3_tail_ff_1205'])
@pytest.mark.parametrize('missing', [False, True])
def test_private_p3_replay_skips_only_absent_input(monkeypatch, name, missing):
    module = Path(__file__).parents[1] / 'shrike' / f'test_{name}.py'
    fixture = module.parent / 'fixtures' / (name.replace('_', '-') + '.json')
    stat, read_text = Path.stat, Path.read_text

    def input_stat(path, *args, **kwargs):
        if path == fixture:
            if missing:
                raise FileNotFoundError(2, 'missing replay input', str(path))
            return stat(module, *args, **kwargs)
        return stat(path, *args, **kwargs)

    def input_text(path, *args, **kwargs):
        if path == fixture:
            return '{broken metadata'
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', input_stat)
    monkeypatch.setattr(Path, 'read_text', input_text)
    outcome = pytest.skip.Exception if missing else json.JSONDecodeError
    with pytest.raises(outcome) as caught:
        runpy.run_path(str(module))
    if missing:
        assert caught.value.allow_module_level
        assert str(fixture) in str(caught.value)


def test_public_operator_tools_do_not_require_private_recording_counts(tmp_path):
    for name in ("tools", ".git", "working"):
        (tmp_path / name).mkdir()
    assert evidence._sweep_floor(tmp_path) == (250, 10)
    (tmp_path / "publish").mkdir()
    (tmp_path / "publish" / "manifest.toml").write_text("# development source")
    assert evidence._sweep_floor(tmp_path) == (500, 20)


@pytest.mark.parametrize("private_root", [None, "TREE", "RECORD"])
def test_absent_evidence_group_uses_source_contract_not_git(tmp_path, monkeypatch, private_root):
    for name in ("tools", ".git", "working"):
        (tmp_path / name).mkdir()
    origin = tmp_path / "origin"
    origin.mkdir()
    monkeypatch.setattr(evidence, "TREE", tmp_path)
    monkeypatch.setattr(evidence, "RECORD", origin)
    if private_root:
        marker = getattr(evidence, private_root) / "publish" / "manifest.toml"
        marker.parent.mkdir()
        marker.write_text("# development source")
    expected_floor = (500, 20) if private_root else (250, 10)
    assert evidence._sweep_floor(tmp_path, origin) == expected_floor
    outcome = AssertionError if private_root else pytest.skip.Exception
    message = "Missing evidence manifest" if private_root else "MISSING DISTRIBUTED EVIDENCE"
    with pytest.raises(outcome, match=message):
        evidence.checked_record(tmp_path / "clip.flac", tmp_path / "provenance.json")


@pytest.mark.parametrize("damage", ["orphan", "missing", "hash", "ambiguous"])
def test_present_public_evidence_keeps_integrity_failures(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(evidence, "TREE", tmp_path)
    monkeypatch.setattr(evidence, "RECORD", tmp_path)
    path = tmp_path / "clip.flac"
    data = b"pinned recording"
    row = dict(file=path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest = tmp_path / "provenance.json"
    if damage != "orphan":
        manifest.write_text(json.dumps({"files": [row] * (2 if damage == "ambiguous" else 1)}))
    if damage != "missing":
        path.write_bytes(data if damage != "hash" else b"Pinned recording")
    message = {"orphan": "Missing evidence manifest", "missing": "Missing tracked evidence",
               "hash": "SHA-256 mismatch", "ambiguous": "exactly one row"}[damage]
    with pytest.raises(AssertionError, match=message):
        evidence.checked_record(path, manifest)
