# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Explicit harness selftests; outside default pytest collection."""
import json
import subprocess
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

import paths as p
import run as h
import interop_sessions as s


def test_peer_free_stale_receipt_is_refused(monkeypatch, tmp_path):
    receipt = tmp_path / 'build.json'
    receipt.write_text(json.dumps({'peer_commit': 'f' * 40}))
    monkeypatch.setattr(p, 'RECEIPT', receipt)
    monkeypatch.setattr(p, 'validate_checkout', lambda path, expected: expected)
    with pytest.raises(RuntimeError, match='absent or stale'):
        p.validate()


@pytest.fixture
def real_peer():
    p.validate()


@pytest.mark.usefixtures('real_peer')
def test_real_adapter_serves_the_host_interface_and_refuses_bad_requests(tmp_path):
    args = SimpleNamespace(registered=False, compression='OFF')
    lines = []
    with ExitStack() as resources:
        peer = h.OPENNMS.open(args, 2300, lines.append, 'N1CALL', 'N0CALL', tmp_path / 'peer.log', resources)
        replies = [line for line in lines if not line.startswith('BUSY ')]
        assert replies[0].startswith('VERSION ') and replies[1:5] == ['OK'] * 4
        out = peer.exchange(np.zeros(4 * s.BLOCK), 0)
        assert out.shape == (4 * s.BLOCK,) and not out.any()
        peer.command('bw2300')
        assert lines[-1] == 'WRONG'
    broken = subprocess.run([str(p.PROBE), 'station', '2300', 'N1CALL', 'false'], input=b'STEP 100\n',
                            capture_output=True, timeout=30)
    assert broken.returncode == 2 and b'multiple of 480' in broken.stderr


@pytest.mark.usefixtures('real_peer')
def test_real_control_session_delivers_both_ways(tmp_path):
    args = h.parse_args(['control', '--bw', '2300', '--caller', 'a', '--bytes', '64', '--out', str(tmp_path / 'r')])
    args.out.mkdir()
    row = s.run_case(args, 2300, 'a', h.OPENNMS, h.OPENNMS)
    assert row['ok'] and row['outcome'] == 'pass', row.get('error')
    assert row['received']['a']['received_length'] == row['received']['b']['received_length'] == 64
