# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""rig.py against a fake rigctld."""

import os
import socket
import threading
from types import SimpleNamespace

import pytest

from hfhost import rig as rig_module
from hfhost.config import RigConfig
from hfhost.rig import Rig, RigError


@pytest.fixture(autouse=True)
def platform(monkeypatch):
    """The wire protocol is platform-neutral; Windows key-up has its own test."""
    monkeypatch.setattr(rig_module, "os", SimpleNamespace(**{**vars(os), "name": "posix"}),
                        raising=False)


class FakeRigctld:
    """Accepts one client at a time, records commands, replies per script."""

    def __init__(self, replies=None):
        self.replies = dict(replies or {})
        self.commands: list[str] = []
        self._srv = socket.socket()
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(2)
        self.port = self._srv.getsockname()[1]
        self._running = True
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while self._running:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            with conn:
                buf = b""
                while self._running:
                    try:
                        chunk = conn.recv(4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        cmd = raw.decode().strip()
                        self.commands.append(cmd)
                        reply = self.replies.get(cmd.split()[0], "RPRT 0")
                        conn.sendall(reply.encode() + b"\n")

    def stop(self):
        self._running = False
        self._srv.close()


@pytest.fixture
def rigctld():
    server = FakeRigctld()
    yield server
    server.stop()


def test_cat_and_ptt(rigctld):
    with Rig(host="127.0.0.1", port=rigctld.port) as rig:
        rig.set_freq(14_105_000)
        rig.set_mode("usb", 2700)
        rig.ptt(True)
        rig.ptt(False)
    assert rigctld.commands == ["F 14105000", "M USB 2700", "T 1", "T 0"]


def test_windows_refuses_key_up_without_native_protection(rigctld, monkeypatch):
    monkeypatch.setattr(rig_module, "os", SimpleNamespace(**{**vars(os), "name": "nt"}),
                        raising=False)
    with Rig(host="127.0.0.1", port=rigctld.port) as rig:
        with pytest.raises(RigError, match="native deadman"):
            rig.ptt(True)
        rig.ptt(False)
    assert rigctld.commands == ["T 0"]


def test_config_supplies_host_and_port(rigctld):
    rig = Rig(RigConfig(host="127.0.0.1", port=rigctld.port))
    try:
        rig.ptt(True)
    finally:
        rig.close()
    assert rigctld.commands == ["T 1"]
    assert rig not in rig_module._keyed_rigs


@pytest.mark.parametrize('text', ['fm', r'\get_freq', 'F 7100000\nT 0', 'F 7100000\rT 0'])
def test_posix_command_preserves_trunk_wire_grammar(monkeypatch, text):
    rig = Rig()
    sent = []
    rig._sock = SimpleNamespace(sendall=sent.append, close=lambda: None)
    monkeypatch.setattr(rig, '_readline', lambda: 'RPRT 0')
    try:
        assert rig.command(text) == 'RPRT 0'
    finally:
        rig.close()
    assert sent == [text.encode() + b'\n']


def test_posix_ptt_off_preserves_trunk_reply_contract(monkeypatch):
    rig = Rig()
    sent = []
    rig._sock = SimpleNamespace(sendall=sent.append, close=lambda: None)
    monkeypatch.setattr(rig, '_readline', lambda: '')
    try:
        rig.ptt(False)
    finally:
        rig.close()
    assert sent == [b'T 0\n']


def test_error_reply_raises_and_drops_the_socket():
    server = FakeRigctld({"T": "RPRT -1"})
    try:
        rig = Rig(host="127.0.0.1", port=server.port)
        with pytest.raises(RigError, match="RPRT -1"):
            rig.ptt(True)
        rig.set_freq(7_100_000)          # reconnects transparently
        rig.close()
    finally:
        server.stop()
    assert server.commands == ["T 1", "F 7100000"]


def test_unreachable_rigctld():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    with pytest.raises(RigError):
        Rig(host="127.0.0.1", port=port).ptt(False)


@pytest.mark.parametrize('prefix', ['', ' \t', '+', ';', '|', ',', '!', ' + \t\\'])
@pytest.mark.parametrize('command', ['T 1', 'T1', 'T 2', 'T 3', 'T', 'set_ptt 1', r'\set_ptt 1'])
@pytest.mark.parametrize('owner', [False, True])
def test_windows_raw_ptt_settings_refused_before_transport(monkeypatch, prefix, command, owner):
    monkeypatch.setattr(rig_module, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt'}))
    rig = Rig()
    if owner:
        rig._ptt_off = SimpleNamespace(command=lambda *a, **k: pytest.fail('raw PTT reached owner'))
    monkeypatch.setattr(rig, '_connect', lambda: pytest.fail('raw PTT reached ordinary socket'))
    with pytest.raises(RigError, match=r'Rig\.ptt'):
        rig.command(prefix + command)


@pytest.mark.parametrize('text', ['F 7100000\nT 1', 'F 7100000\rT 1', '+F 7100000\n\\set_ptt 1'])
def test_windows_raw_command_cannot_hide_ptt_in_second_line(monkeypatch, text):
    monkeypatch.setattr(rig_module, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt'}))
    rig = Rig()
    monkeypatch.setattr(rig, '_connect', lambda: pytest.fail('multiple commands reached socket'))
    with pytest.raises(RigError, match='single line'):
        rig.command(text)


@pytest.mark.parametrize('lead', ['f ', 'fm', 'F 7100000 ', r'\get_freq ', 'M RTTY 0 f '])
@pytest.mark.parametrize('setter', ['T 1', 'T1', 'T 2', 'T 3', r'\set_ptt 1', 'set_ptt 1'])
@pytest.mark.parametrize('prefix', ['', '+', ';', '|', '+;', ' \t'])
def test_windows_raw_ptt_in_later_command_refused(monkeypatch, lead, setter, prefix):
    monkeypatch.setattr(rig_module, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt'}))
    rig = Rig()
    monkeypatch.setattr(rig, '_connect', lambda: pytest.fail('multi-command PTT reached socket'))
    with pytest.raises(RigError, match=r'Rig\.ptt'):
        rig.command(lead + prefix + setter)


@pytest.mark.parametrize('text', ['f', 'm', 't', 'F 7100000', 'M USB 2700', 'M RTTY 0', 'M AMTOR 0'])
def test_windows_non_ptt_commands_keep_argument_boundaries(monkeypatch, text):
    monkeypatch.setattr(rig_module, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt'}))
    rig = Rig()
    sent = []
    rig._sock = SimpleNamespace(sendall=sent.append)
    monkeypatch.setattr(rig, '_readline', lambda: 'RPRT 0')
    assert rig.command(text) == 'RPRT 0'
    assert sent == [text.encode() + b'\n']


@pytest.mark.parametrize('text', ['MZ? T1', 'MZ? +T1', 'F7100000',
                                'M ' + 'x' * 510 + 'T1 0', r'\unknown f T1'])
def test_windows_ambiguous_argument_grammar_is_refused(monkeypatch, text):
    monkeypatch.setattr(rig_module, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt'}))
    rig = Rig()
    monkeypatch.setattr(rig, '_connect', lambda: pytest.fail('ambiguous grammar reached socket'))
    with pytest.raises(RigError, match=r'Rig\.ptt'):
        rig.command(text)


@pytest.mark.parametrize('text', [
    'f T 1', 'M ?x T01', ';T 1', '+T 1', r'\set_ptt 1', '|T 1',
    'T 0', 'fm', 'f m', ';f', '|m', r'+\get_freq', r'\set_mode RTTY 0',
    'M ?x 0', 'M USB ?x', 'M USB 0T01', 'F ?x', 'F 7100000T01',
    'F -1', 'F 0', 'F 1e6', 'M USB -1', 'M USB 0 extra', '',
    ' f', 'f ', 'F  7100000', 'M USB 0\tT01', 'M ÜSB 0',
])
@pytest.mark.parametrize('owner', [False, True])
def test_windows_command_allowlist_refuses_every_other_form(monkeypatch, text, owner):
    monkeypatch.setattr(rig_module, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt'}))
    rig = Rig()
    if owner:
        rig._ptt_off = SimpleNamespace(command=lambda *a, **k: pytest.fail('raw command reached PTT owner'))
    monkeypatch.setattr(rig, '_connect', lambda: pytest.fail('unvalidated command reached socket'))
    # Even a caller-supplied key hook cannot authorize a raw PTT command.
    with pytest.raises(RigError, match=r'Rig\.ptt'):
        rig.command(text, _key_send=lambda *a: pytest.fail('raw key hook ran'))
