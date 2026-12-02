# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Regeneration owns the server process, including failed startup and probes."""

import subprocess
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from creance import regenerate_golden as regen


@pytest.fixture
def server(monkeypatch):
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(regen, "free_ports", lambda n: [12345, 12346])
    monkeypatch.setattr(regen.subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(regen, "probe", Mock(return_value=True))
    return proc


def test_server_uses_module_and_paired_host_ports(server):
    with regen.loopback_server() as ports:
        assert ports == (12345, 12346)
        regen.subprocess.Popen.assert_called_once()
        assert regen.subprocess.Popen.call_args.args[0] == [
            regen.MODEM_PY, "-m", "hfmodem.kestrel.host.run_server",
            "--cmd-port", "12345", "--data-port", "12346",
            "--iamalive-interval", "2", "--quiet",
        ]
        regen.probe.assert_called_once_with("127.0.0.1", *ports, 1.0)
        server.terminate.assert_not_called()
    server.terminate.assert_called_once()
    server.wait.assert_called_once_with(timeout=5)


def test_failed_probes_still_reap_server(server):
    with pytest.raises(ValueError, match="probe failed"):
        with regen.loopback_server():
            raise ValueError("probe failed")
    server.terminate.assert_called_once()
    server.wait.assert_called_once_with(timeout=5)


def test_startup_exit_is_reported_and_reaped(server):
    server.poll.return_value = 1
    with pytest.raises(RuntimeError, match="loopback server exited"):
        with regen.loopback_server():
            pytest.fail("dead server must not be used")
    regen.probe.assert_not_called()
    server.wait.assert_called_once_with(timeout=5)


def test_startup_timeout_is_reaped(server, monkeypatch):
    regen.probe.return_value = False
    monkeypatch.setattr(regen, "time", SimpleNamespace(
        monotonic=Mock(side_effect=[0, 61])))
    with pytest.raises(RuntimeError, match="never started listening"):
        with regen.loopback_server():
            pytest.fail("unready server must not be used")
    server.terminate.assert_called_once()
    server.wait.assert_called_once_with(timeout=5)


def test_forced_shutdown_blocks_golden_write(server, monkeypatch):
    server.wait.side_effect = [subprocess.TimeoutExpired("server", 5), 0]
    monkeypatch.setattr(regen.conf, "run_single", Mock(return_value=[]))
    monkeypatch.setattr(regen, "ModemClient", Mock())
    monkeypatch.setattr(regen, "write_golden", Mock())
    with pytest.raises(RuntimeError, match="required killing"):
        regen.main(["--overwrite"])
    server.kill.assert_called_once()
    assert server.wait.call_count == 2
    regen.write_golden.assert_not_called()


def test_subprocess_regeneration_reproduces_committed_golden(tmp_path):
    package = tmp_path / "creance"
    shutil.copytree(Path(regen.__file__).parent, package,
                    ignore=shutil.ignore_patterns("__pycache__"))
    golden = package / "golden_loopback.py"
    original = golden.read_bytes()

    result = subprocess.run(
        [sys.executable, "-m", "creance.regenerate_golden", "--overwrite"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
    assert golden.read_bytes() == original
