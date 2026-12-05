# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Peer-free station protocol, source selection and build receipt checks."""
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import paths as p
import prepare as setup
from interop_pair import Xara


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / 'remote'
    root.mkdir()
    git(root, 'init', '-q')
    (root / 'source').write_text('station\n')
    git(root, 'add', 'source')
    git(root, '-c', 'user.name=Interop', '-c', 'user.email=interop@example.invalid',
        'commit', '-qm', 'station')
    git(root, 'tag', 'v-test')
    monkeypatch.setattr(setup, 'CACHE', tmp_path / 'cache')
    monkeypatch.delenv('HFMODEM_INTEROP_XARA_STREISAND', raising=False)
    return root, git(root, 'rev-parse', 'HEAD')


@pytest.mark.parametrize('requested', ['hash', 'v-test', 'HEAD'])
def test_peer_free_setup_resolves_and_verifies_source(source, requested):
    root, commit = source
    ref = commit if requested == 'hash' else requested
    chosen = setup.fetch_xara(str(root), ref)
    assert chosen['xara_commit'] == commit
    assert chosen['source_url'] == str(root) and chosen['requested_ref'] == ref
    assert git(chosen['xara_root'], 'rev-parse', 'HEAD') == commit
    assert not git(chosen['xara_root'], 'status', '--porcelain')


def test_peer_free_dirty_checkout_is_never_reset(source, monkeypatch):
    root, commit = source
    (root / 'source').write_text('local edit\n')
    monkeypatch.setenv('HFMODEM_INTEROP_XARA_STREISAND', str(root))
    with pytest.raises(RuntimeError, match='refusing to reset'):
        setup.fetch_xara(str(root), commit)
    assert (root / 'source').read_text() == 'local edit\n'


def test_peer_free_full_sha_mismatch_is_refused(source, monkeypatch):
    root, commit = source
    monkeypatch.setattr(setup, 'git', lambda *args: 'f' * 40)
    with pytest.raises(RuntimeError, match='requested full SHA'):
        setup.fetch_xara(str(root), commit)


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    probe, record = tmp_path / 'probe', tmp_path / 'build.json'
    probe.write_bytes(b'adapter')
    monkeypatch.setattr(p, 'PROBE', probe)
    monkeypatch.setattr(p, 'RECEIPT', record)
    monkeypatch.setattr(p, 'validate_checkout', lambda path, expected: expected)
    value = dict(harness_root=str(p.HERE), xara_root=str(p.XARA), xara_commit=p.PIN,
                 requested_ref=p.PIN, source_url=p.XARA_URL, rust_version=p.RUST_VERSION,
                 profile=p.PROFILE, probe_path=str(probe), probe_sha256=p.sha256(probe),
                 build_inputs=p.build_inputs())
    record.write_text(json.dumps(value))
    return record, value


@pytest.mark.parametrize('field', ['profile', 'rust_version', 'build_inputs', 'probe_sha256',
                                  'harness_root', 'xara_root', 'probe_path', 'source_url'])
def test_peer_free_receipt_changes_require_setup(receipt, field):
    record, value = receipt
    p.validate()
    value[field] = ''
    record.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match='absent or stale'):
        p.validate()


def test_peer_free_bad_receipt_and_changed_binary_are_refused(receipt):
    record, _ = receipt
    p.PROBE.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='absent or stale'):
        p.validate()
    record.write_text('{')
    with pytest.raises(RuntimeError, match='absent or stale'):
        p.validate()


@pytest.mark.parametrize('failed', [False, True])
def test_peer_free_setup_uses_locked_build_and_activates_only_success(tmp_path, monkeypatch, failed):
    cache, record = tmp_path / 'cache', tmp_path / 'build.json'
    cache.mkdir()
    record.write_text('previous receipt')
    chosen = dict(xara_root=str(tmp_path / 'source'), xara_commit=p.PIN,
                  requested_ref=p.PIN, source_url=p.XARA_URL)
    monkeypatch.setattr(setup, 'CACHE', cache)
    monkeypatch.setattr(setup, 'RECEIPT', record)
    monkeypatch.setattr(setup, 'fetch_xara', lambda *args: chosen)
    monkeypatch.setattr(setup, 'prepare_toolchain', lambda env: tmp_path / 'cargo')
    monkeypatch.setattr(setup, 'validate_checkout', lambda *args: p.PIN)

    def build(argv, **kwargs):
        assert '--locked' in argv and '--release' in argv
        env = kwargs['env']
        assert env['CARGO_BUILD_JOBS'] == '1'
        assert env['HFMODEM_INTEROP_XARA_STREISAND'] == chosen['xara_root']
        if failed:
            raise subprocess.CalledProcessError(1, argv)
        binary = cache / 'target/release/kestrel-xara-streisand-probe'
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b'built')

    monkeypatch.setattr(setup.subprocess, 'run', build)
    assert setup.main([]) == int(failed)
    if failed:
        assert record.read_text() == 'previous receipt'
    else:
        result = json.loads(record.read_text())
        assert result['xara_commit'] == p.PIN and result['profile'] == 'legacy-hf'
        assert result['build_inputs'] == p.build_inputs()
        assert result['probe_sha256'] == p.sha256(result['probe_path'])


def test_peer_free_station_protocol_payload_and_close(tmp_path, monkeypatch):
    import interop_sessions as sessions
    real_popen = subprocess.Popen
    script = '''import sys, struct
r, w = sys.stdin.buffer, sys.stdout.buffer
for line in r:
    parts = line.decode().split()
    pcm = b''
    if parts[0] == 'STEP':
        pcm = r.read(int(parts[1])*8)
        events = 'STATE:Listening\\n'
    elif parts[0] == 'CONNECT': events = 'Host(Connected { peer: "N1CALL" })\\n'
    elif parts[0] == 'SEND': events = 'DATA:'+parts[1]+'\\n'
    elif parts[0] == 'DISCONNECT': events = 'Host(Disconnected)\\n'
    else: raise ValueError(parts)
    blob = events.encode()
    w.write(struct.pack('<I', len(blob))+blob+pcm)
    w.flush()
'''

    def launch(argv, **kwargs):
        assert argv == ['probe', 'station', '500', 'N0CALL', 'N1CALL', 'false', 'OFF']
        return real_popen([sys.executable, '-u', '-c', script], **kwargs)

    monkeypatch.setattr(sessions.subprocess, 'Popen', launch)
    trace = []
    peer = Xara('probe', SimpleNamespace(registered=False, compression='OFF'),
                500, trace.append, 'N0CALL', 'N1CALL', tmp_path / 'log')
    try:
        assert not peer.host_interface and not peer.connected()
        samples = np.linspace(-0.1, 0.1, 480)
        np.testing.assert_allclose(peer.exchange(samples, 0), samples, rtol=1e-12, atol=1e-12)
        assert trace == []
        peer.command('CONNECT')
        assert peer.connected()
        peer.command('SEND 000aff80')
        assert peer.got == bytes.fromhex('000aff80')
        peer.command('DISCONNECT')
        assert peer.disconnected()
    finally:
        peer.close()
    assert peer.process.poll() == 0
