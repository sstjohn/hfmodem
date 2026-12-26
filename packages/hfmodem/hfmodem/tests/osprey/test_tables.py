# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hashlib import sha256
import json

import pytest

from hfmodem.osprey import tables


def test_defaults():
    default = tables.Tables()
    assert len(default.get("T1")) == 16
    assert set(default.get("T2")) == {9720, 10800}
    assert sha256(bytes(default.get("T4"))).hexdigest() == (
        "7e1e90baf52b56a85f9606d297da4d5ace4e118d1d9beba746a50ef279197288")
    assert sha256(bytes(sum(default.get("T5"), ()))).hexdigest() == (
        "17e16b5e149b19d3fcf930f3420c426cd41c41c615f8691aa10dfccd0eb25e85")


def test_mfsk_recovery(tmp_path, monkeypatch):
    from hfmodem.core import paths
    from hfmodem.osprey import t1
    from hfmodem.osprey.coding import code

    monkeypatch.setattr(paths, "cache_dir", lambda: tmp_path)
    target = tmp_path / "osprey/T1.json"
    target.parent.mkdir()
    target.write_text("[]")
    graph = code(1600, 800, tables.Tables())
    lines = "\n".join(" ".join(map(str, row)) for row in graph.rows)
    assert sha256(lines.encode()).hexdigest() == (
        "961fed48c08b26512745755757b42d4f08dc1666f0bfe5ab9e491abfe7136d43")
    rows = json.loads(target.read_bytes())
    assert len(rows) == 16 and sum(map(len, rows)) == 89

    monkeypatch.setattr(t1, "RECORDINGS", tmp_path)
    assert tables.Tables().get("T1") == tables.groups(rows, 800)
    monkeypatch.setattr(t1, "BUILT", target)
    monkeypatch.setattr(paths, "cache_dir", lambda: pytest.fail("wheel accessed cache"))
    assert tables.Tables().get("T1") == tables.groups(rows, 800)
    rows[0][0] = next(i for i in range(800) if i not in rows[0])
    target.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="digest mismatch"):
        tables.Tables().get("T1")


def test_mfsk_recordings(tmp_path):
    from hfmodem.osprey import t1

    files = sorted(t1.RECORDINGS.glob("*.flac"))
    assert sum(p.stat().st_size for p in files) < 600_000
    for i, path in enumerate(files[:-1]):
        (tmp_path / f"{i}.flac").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="expected 18 .*found 17"):
        t1.recover(tmp_path)

    data = bytearray(files[-1].read_bytes())
    data[len(data)//2] ^= 1
    (tmp_path / "bad.flac").write_bytes(data)
    with pytest.raises(ValueError, match="bad.flac: damaged"):
        t1.recover(tmp_path)
    for path in tmp_path.glob("*.flac"):
        path.write_bytes(files[0].read_bytes())
    with pytest.raises(ValueError, match="do not determine T1"):
        t1.recover(tmp_path)


def test_mfsk_frame_check():
    import numpy as np

    from hfmodem.osprey import t1
    from hfmodem.osprey.sequences import gray, permutation

    pcm = t1.samples(next(t1.RECORDINGS.glob("*.flac")).read_bytes())
    t1.frame(pcm)
    index = permutation(1600)[:5]
    bit = np.flatnonzero(index < 800)[0]
    tone = abs(np.fft.rfft(pcm[4, 16:144], 256)[127:63:-2]).argmax()
    changed = np.argsort(gray(32))[gray(32)[tone] ^ (16 >> bit)]
    pcm[4] = np.rint(90*np.cos(2*np.pi*(127-2*changed)*np.arange(160)/256))
    with pytest.raises(ValueError, match="frame check failed"):
        t1.frame(pcm)
