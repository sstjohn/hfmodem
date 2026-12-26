# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from hfmodem.osprey import coding


@pytest.mark.parametrize("n,k,digest", [
    (768, 256, "d937069368d68051d5e806a9cd13b2e7faefbbc0d0f40b8c746e47df387b474f"),
    (2048, 1024, "e51ef1e00991414eb249ad6f20620482ac98bceed650a35552509f6e5c707759"),
    (8192, 4096, "c66f282bb9b02b4df8979544e736fa348afe04877a6ddeb027e2fb4c4adf75e9"),
    (648, 128, "35db6e02774ba49a1a02c6f4a83ffaf867303d4cc8e0fda1ba79f00d112cace8"),
    (2172, 1080, "c288db99811dcccaff73f1effa3866a9171d2abbe9c0579144fc176c392bff69"),
    (3072, 2048, "2e2f4b0da01452ece6741007bb35e52d4fdf558e4936c560c8c0e1133fbbc5ed"),
    (3072, 1536, "f860a7fb92857387c6a7e8c886ade6b49cddd2b272fce39b7577fda569375ea8"),
    (16200, 9720, "0aa0ad97c09c6a0f84e8aa517a58c4896d3830d0632e84aad0c9187f4321de00"),
    (16200, 10800, "f6b5ada542f0fc7314938341cc90e796fd57bf86eff6d4339a9ec88087430cc3"),
    (1600, 800, "961fed48c08b26512745755757b42d4f08dc1666f0bfe5ab9e491abfe7136d43"),
])
def test_graph(n, k, digest):
    graph = coding.code(n, k)
    lines = "\n".join(" ".join(map(str, row)) for row in graph.rows)
    assert hashlib.sha256(lines.encode()).hexdigest() == digest
    info = np.random.default_rng(k).integers(2, size=k-8, dtype=np.uint8)
    soft = 1. - 2*graph.encode(info)
    soft[::39] *= -.2
    assert graph.decode(soft) == np.packbits(info).tobytes()


def test_graph_commands(tmp_path, monkeypatch):
    target = coding._cache_path()
    package = tmp_path / coding.BUILT.name
    (tmp_path / "hfmodem.py").write_text("raise ImportError('hfmodem is not installed')")
    env = dict(os.environ, PYTHONPATH=str(tmp_path) + os.pathsep + os.environ["PYTHONPATH"])
    subprocess.run([sys.executable, "-m", "osprey.coding", str(package)],
                   cwd=Path(coding.__file__).parents[1], env=env, check=True)
    assert coding._read(package) and not target.exists()
    command = [sys.executable, "-m", "hfmodem.osprey.coding"]
    subprocess.run(command, check=True)
    assert target.read_bytes() == package.read_bytes()
    before = target.stat().st_mtime_ns
    subprocess.run(command, check=True)
    assert target.stat().st_mtime_ns == before

    monkeypatch.setattr(coding, "_GENERATOR", b"x"*32)
    assert coding._cache_path() != target
    assert not coding._read(package)
