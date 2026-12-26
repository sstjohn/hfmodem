# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Optional real application gates; fixtures use no rig, physical audio or CMS.

These accelerated logical/virtual-waveform exchanges have no realtime deadline
assertion and deliberately carry no wall_clock marker.
"""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import pytest

from hfmodem.operator.pat import crc_status
from hfmodem.tests import hermetic
from hfmodem.tests.evidence import TREE

HARNESS = TREE / 'tools/compatibility/verify_pat_mail.py'
SENTINEL = 'Pat-secret-sentinel-1127'
pytestmark = pytest.mark.posix_only('Real Pat requires Unix local modem fixtures')


def admit(argv, env):
    if hermetic.guard is not None:
        hermetic.guard.admit(argv, env)


def linux_network_namespace():
    host_namespace = os.environ.get('HFMODEM_TEST_HOST_NETNS')
    try:
        initial_namespace = os.readlink('/proc/1/ns/net')
    except OSError:
        initial_namespace = None
    references = [ns for ns in (host_namespace, initial_namespace) if ns]
    if not references:
        pytest.skip('cannot prove a private network namespace: set HFMODEM_TEST_HOST_NETNS '
                    'to readlink /proc/self/ns/net recorded before unshare')
    if ({name for _, name in socket.if_nameindex()} != {'lo'}
            or os.readlink('/proc/self/ns/net') in references):
        pytest.skip('run real Pat tests in a private loopback-only network namespace')
    return host_namespace


@pytest.fixture
def real_mail(tmp_path):
    def run(method, variant='stock', *, coalesced=False):
        if not HARNESS.is_file():
            pytest.skip('the real Pat harness is not in this source tree')
        variable = f'HFMODEM_TEST_PAT_{variant.upper()}'
        selected = os.environ.get(variable) or ('pat' if variant == 'stock' else 'pat-crc-fixed')
        binary = shutil.which(selected)
        if binary is None:
            pytest.skip(f'no real {variant} Pat binary; set {variable}')
        binary = str(Path(binary).resolve())
        pins = json.loads(HARNESS.with_name('pat_versions.json').read_text())
        source = os.environ.get('HFMODEM_TEST_PAT_SOURCE')
        if not source or not Path(source, 'go.mod').is_file():
            pytest.skip(f"set HFMODEM_TEST_PAT_SOURCE to clean Pat source at {', '.join(pins)}")
        if sys.platform == 'darwin':
            if not Path('/usr/bin/sandbox-exec').exists():
                pytest.skip('real Pat fixture requires sandbox-exec')
        elif sys.platform == 'linux':
            host_namespace = linux_network_namespace()
        else:
            pytest.skip('real Pat harness supports macOS or isolated Linux')
        go = shutil.which('go')
        if go is None:
            pytest.skip('Go is required to build the local FBB helper from current source')
        go = str(Path(go).resolve())
        git = shutil.which('git')
        if git is None:
            pytest.skip('Git is required to verify the Pat source baseline')
        git = str(Path(git).resolve())
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(filter(None, [env.get('PYTHONPATH'), *sys.path]))
        # Go must use cached dependencies; running this gate never fetches code.
        env.update(GOPROXY='off', GOSUMDB='off', GOTOOLCHAIN='local')
        password = tmp_path / 'password'
        password.write_text(SENTINEL + '\n')
        password.chmod(0o600)
        env.pop('WINLINK_PASSWORD', None)
        env.update(WINLINK_PASSWORD_FILE=str(password), PAT_MYCALL='N0BAD')
        peer = (tmp_path / 'pat-mail-peer').resolve()
        build = [go, 'build', '-o', str(peer), str(TREE / 'tools/compatibility/pat_mail_peer.go')]
        admit(build, env)
        result = subprocess.run(build, cwd=source, env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        for argv in ([go, 'version', '-m', binary], [git, 'rev-parse', 'HEAD'],
                     [git, 'diff', '--name-only', 'HEAD'],
                     [git, 'ls-files', '--others', '--exclude-standard'],
                     [str(peer), 'prepare'], [str(peer), 'serve'], [str(peer), 'verify']):
            admit(argv, env)
        if sys.platform == 'darwin':
            admit([str(Path('/usr/bin/sandbox-exec').resolve()), '-p'], env)
        else:
            admit([binary, '--config'], env)
        receipt = tmp_path / 'receipt.json'
        command = [sys.executable, str(HARNESS), '--pat', binary, '--peer', str(peer),
                   '--pat-source', source, '--output', str(receipt), '--method', method,
                   '--timeout', '60' if coalesced and variant == 'stock' else '300',
                   '--operator-config']
        if coalesced:
            command.append('--ptc-coalesced')
        if sys.platform == 'linux':
            command.append('--isolated-network-namespace')
            if host_namespace:
                command.extend(['--host-network-namespace', host_namespace])
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=390)
        assert receipt.exists(), result.stdout + result.stderr
        evidence = json.loads(receipt.read_text())
        pin = pins[evidence['pat_version']]['revision']
        assert evidence['pat_source_head'] == pin
        assert f'vcs.revision={pin}' in evidence['pat_build']
        if method == 'pactor' and sys.platform == 'darwin':
            assert crc_status(evidence['pat_build']) == ('known affected' if variant == 'stock' else 'patched')
            warning = 'stock Pat cannot open the PTY on macOS'
            assert (warning in result.stderr) == (variant == 'stock')
        assert evidence['credential_launch_clean'] and evidence['credential_output_clean']
        assert SENTINEL not in result.stdout + result.stderr + receipt.read_text()
        assert SENTINEL not in evidence['pat']['stdout'] + evidence['pat']['stderr']
        assert all(evidence.get(key) for key in
                   ('pat_reaped', 'peer_reaped', 'server_retired', 'air_retired'))
        root = Path(evidence['owned_root'])
        assert not (root / 'config/pat/config.json').exists()
        assert not (root / 'pat.log').exists() and not (root / 'events.json').exists()
        for path in root.rglob('*'):
            if path.is_file():
                assert SENTINEL.encode() not in path.read_bytes()
        return result, evidence
    return run


def stock_dial_blocked(evidence, variant):
    return variant == 'stock' and (sys.platform == 'darwin' or evidence['pat_version'] == 'v1.1.0')


def assert_stock_dial_failure(result, evidence):
    assert result.returncode != 0 and not evidence.get('pass')
    assert evidence['pat']['exit_code'] != 0
    assert not evidence.get('mailbox_round_trip')
    if sys.platform == 'linux':
        assert crc_status(evidence['pat_build']) == 'known affected'
        assert 'Unsupported URL scheme' in evidence['pat']['stderr']
        assert not any(event[0] == 'connected' for event in evidence['peer_modem_events'])
        return
    assert ('pactor initialization failed: invalid serial port: operating system error: '
            'inappropriate ioctl for device') in evidence['pat']['stderr']
    assert 'stock Pat cannot open the PTY on macOS' in result.stderr
    assert 'contrib/pat/build-pat.sh' in result.stderr


@pytest.mark.parametrize('method,variant', [('pactor', 'stock'), ('pactor', 'patched'), ('ardop', 'stock')])
def test_real_pat_operator_config_authentication_and_exact_mail(real_mail, method, variant):
    result, evidence = real_mail(method, variant)
    if method == 'pactor' and stock_dial_blocked(evidence, variant):
        assert_stock_dial_failure(result, evidence)
        return
    peer = json.loads(evidence['peer']['stdout'])
    assert peer['exchange_complete'] and peer['secure_login_validated']
    counts = evidence['host_accounting']
    assert counts['accepted'] == counts['confirmed'] > 0 and counts['discarded'] == 0
    if (sys.platform == 'linux' and method == 'pactor' and variant == 'stock'
            and evidence['pat']['exit_code'] != 0):
        # WHY: stock Pat's upstream ptc-go v2.2.4 disconnect race strands the final FQ.
        assert crc_status(evidence['pat_build']) == 'known affected'
        assert result.returncode != 0 and not evidence.get('pass')
        assert 'connection lost' in evidence['pat']['stderr']
        assert evidence['peer']['exit_code'] == 0 and not evidence['air_failure']
        assert evidence['error'] == "RuntimeError('Pat process failed; inspect application transcript')"
        events = evidence['ptc_host_events']
        fq = next(i for i, event in enumerate(events)
                  if event['event'] == 'host_receive' and event['state'] == 'CONNECTED'
                  and event['tail_hex'].endswith('46510d'))
        tail = events[fq + 1:]
        assert any(event['event'] == 'host_poll' and event['command'] == 'L'
                   and event['state'] == 'LISTENING' and event['rx_bytes'] >= 3
                   for event in tail)
        assert not any(event['event'] == 'host_poll' and event['command'] in ('G', 'G3')
                       for event in tail)
        assert tail[-1]['event'] == 'attachment_lost' and tail[-1]['rx_bytes'] >= 3
        return
    assert result.returncode == 0 and evidence.get('pass'), evidence.get('error')
    messages = evidence['mailbox_round_trip']
    assert sorted(message['attachment_bytes'] for message in messages) == [4096, 8193]
    assert all(message['byte_exact'] for message in messages)


@pytest.mark.parametrize('variant', ['stock', 'patched'])
def test_real_pat_pactor_coalesced_crc_frames(real_mail, variant):
    result, evidence = real_mail('pactor', variant, coalesced=True)
    if stock_dial_blocked(evidence, variant):
        assert_stock_dial_failure(result, evidence)
        return
    assert any(event['event'] == 'coalesced_reply' for event in evidence['ptc_host_events'])
    assert any(event[0] == 'connected' for event in evidence['peer_modem_events'])
    if variant == 'stock':
        # This named negative gate must expose the stock consumer's data-poll
        # loss, after connection, rather than bless any startup/config failure.
        assert crc_status(evidence['pat_build']) == 'known affected'
        assert result.returncode != 0 and not evidence.get('pass')
        assert evidence['pat']['exit_code'] != 0
        assert not evidence.get('mailbox_round_trip')
    else:
        assert result.returncode == 0 and evidence.get('pass'), evidence.get('error')
        assert json.loads(evidence['peer']['stdout'])['secure_login_validated']
        assert all(message['byte_exact'] for message in evidence['mailbox_round_trip'])


@pytest.mark.parametrize('host,initial,current,interfaces,allowed', [
    (None, None, 'net:[2]', ['lo'], False),
    ('net:[1]', None, 'net:[1]', ['lo'], False),
    ('net:[1]', None, 'net:[2]', ['lo'], True),
    (None, 'net:[1]', 'net:[2]', ['lo'], True),
    ('net:[1]', 'net:[2]', 'net:[2]', ['lo'], False),
    ('net:[1]', 'net:[3]', 'net:[1]', ['lo'], False),
    ('net:[1]', 'net:[3]', 'net:[2]', ['lo'], True),
    ('net:[1]', None, 'net:[2]', ['lo', 'eth0'], False),
])
def test_linux_real_gate_requires_namespace_evidence(monkeypatch, host, initial,
                                                    current, interfaces, allowed):
    if host is None:
        monkeypatch.delenv('HFMODEM_TEST_HOST_NETNS', raising=False)
    else:
        monkeypatch.setenv('HFMODEM_TEST_HOST_NETNS', host)
    readlink = os.readlink
    def namespace(path, *args, **kwargs):
        if str(path) == '/proc/1/ns/net':
            if initial is None:
                raise PermissionError(path)
            return initial
        if str(path) == '/proc/self/ns/net':
            return current
        return readlink(path, *args, **kwargs)
    monkeypatch.setattr(os, 'readlink', namespace)
    monkeypatch.setattr(socket, 'if_nameindex', lambda: list(enumerate(interfaces)))
    if allowed:
        assert linux_network_namespace() == host
    else:
        reason = ('HFMODEM_TEST_HOST_NETNS' if host is None and initial is None
                  else 'private loopback-only network namespace')
        with pytest.raises(pytest.skip.Exception, match=reason):
            linux_network_namespace()
