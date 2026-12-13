# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Peer-free selftests of the shared air, cases and paths; every kit's selftest runs them."""
from pathlib import Path

import numpy as np
import pytest

import interop_kit as k
import interop_sessions as s


@pytest.mark.parametrize('xdg', ['unset', 'relative', 'absolute'])
def test_peer_free_default_cache_is_external_and_namespaced(monkeypatch, tmp_path, xdg):
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    if xdg != 'unset':
        monkeypatch.setenv('XDG_CACHE_HOME', 'cache' if xdg == 'relative' else str(tmp_path))
    base = tmp_path if xdg == 'absolute' else Path.home() / '.cache'
    one, two = k.default_cache('peer', tmp_path / 'one'), k.default_cache('peer', tmp_path / 'two')
    assert one.parent == two.parent == base / 'hfmodem' / 'peer-interop'
    assert one != two and not one.is_relative_to(k.INTEROP)


def test_peer_free_an_explicit_cache_keeps_kits_apart(monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_INTEROP_CACHE', str(tmp_path))
    assert k.cache('one') == tmp_path.resolve() / 'one' != k.cache('two')


def test_peer_free_cable_delays_every_block_by_fifty_ms():
    cable, sent = s.Cable(), []
    heard = []
    for i in range(12):
        block = np.full(s.BLOCK, float(i + 1))
        sent.append(block)
        heard.append(cable.next_block())
        cable.process(block)
    assert s.CABLE == 2400 and all(not x.any() for x in heard[:5])
    assert all((x == y).all() for x, y in zip(heard[5:], sent))


def test_peer_free_timeline_transmissions_are_serial_and_keep_their_place():
    t = s.Timeline()
    t.n = 100
    t.emit(np.ones(700))
    t.emit(np.full(100, 2.))
    out = np.concatenate([t.output(0, 480), t.output(480, 480)])
    assert (out[:100] == 0).all() and (out[100:800] == 1).all() and (out[800:900] == 2).all()
    assert t.clock() == 1000 + 900 / 48000


def test_peer_free_payloads_and_prefix_checks():
    pa, pb = s.payloads(100, ('Kestrel', 'SPEEDBIRD'))
    assert len(pa) == len(pb) == 100 and pa != pb and pa.startswith(b'Hello SPEEDBIRD from Kestrel')
    s.check_prefix(bytearray(pa[:40]), pa)
    for wrong in (pa[:39] + b'?', pa + b'x'):
        with pytest.raises(s.DeliveryError):
            s.check_prefix(bytearray(wrong), pa)


def test_peer_free_classification():
    assert s.classify(None, 'post-close', True, None) == 'pass'
    assert s.classify(s.DeliveryError('x'), 'connect', False, None) == 'no-connect'
    assert s.classify(s.DeliveryError('x'), 'a-to-b', True, None) == 'transfer-timeout'
    assert s.classify(s.DeliveryError('cleanly disconnected'), 'a-to-b', True, None) == 'early-disconnect'
    assert s.classify(s.DeliveryError('x'), 'disconnect', True, None) == 'missing-orderly-close'
    assert s.classify(TimeoutError(), 'a-to-b', True, None) == 'invalid'
    assert s.classify(s.DeliveryError('x'), 'a-to-b', True, 'b') == 'corruption'


def test_peer_free_host_checks_and_levels():
    lines = ['OK', 'PENDING', 'CONNECTED N0CALL N1CALL 2300', 'BUFFER 89', 'BUFFER 0',
             'BITRATE (4)  175 bps RX', 'BITRATE (6)  363 bps RX', 'BITRATE (5)  270 bps TX', 'DISCONNECTED']
    good = s.host_checks(lines, caller='N0CALL', answerer='N1CALL', bw=2300, answering=True, sent=True)
    assert good['ok'] and all(v is not False for v in good['checks'].values())
    bad = s.host_checks(lines[2:] + ['WRONG', 'DISCONNECTED'], caller='N1CALL', answerer='N0CALL',
                        bw=2300, answering=True, sent=True)['checks']
    assert not any(bad[k] for k in ('connected_line', 'pending_before_connected', 'one_disconnected', 'no_wrong'))
    assert s.levels(lines) == {'tx': dict(highest=5, final=5), 'rx': dict(highest=6, final=6)}


def test_peer_free_an_idle_poll_without_an_answer_is_counted():
    log = '\n'.join(['    10.000   tx c50 f2 Idle', '    11.000   rx c51 f2 hits 9', '    20.000   tx c50 f2 Idle',
                     '    22.000   tx c50 f2 Idle', '    23.000   tx L3x1 Idle'])
    assert s.unanswered_idles(log) == [20.0]


def test_peer_free_callers_name_the_stations_or_their_sides():
    peer = s.Station('Peer', 'peer', None)
    assert s.callers(s.KESTREL, peer) == ('kestrel', 'peer') and s.callers(peer, peer) == ('a', 'b')


@pytest.mark.parametrize('argv', [['control', '--caller', 'kestrel'], ['session', '--caller', 'a'],
                                  ['session', '--idle', '-1'], ['session', '--application-gap', '-1'],
                                  ['session', '--bytes', '0']])
def test_peer_free_parser_rejects_invalid_cases(argv):
    kinds = {'session': ('kestrel', 'peer'), 'control': ('a', 'b'), 'host': ()}
    with pytest.raises(SystemExit):
        s.checked(s.parser('', kinds, ['kestrel', 'peer', 'a', 'b']), kinds, [*argv, '--out', '/nonexistent/x'])


@pytest.mark.parametrize('a,b', [(a, b) for a in ('kestrel', 'speedbird', 'opennms', 'xara', 'xara-streisand')
                                for b in ('kestrel', 'speedbird', 'opennms', 'xara', 'xara-streisand') if a != b])
def test_peer_free_every_ordered_pair_selects_only_its_stations(monkeypatch, tmp_path, a, b):
    from types import SimpleNamespace
    import interop_pair as pair

    loaded, validated, cases, factories = [], [], [], []

    def load(name):
        loaded.append(name)
        return SimpleNamespace(KIT=name, HERE=tmp_path, PROBE=tmp_path / name,
                               validate=lambda: validated.append(name),
                               validate_probe=lambda: validated.append(name),
                               station_env=lambda: {}, station_argv=lambda *args: [])

    original = s.peer_station

    def peer_station(name, label, kit, **options):
        factories.append((label, options))
        return original(name, label, kit, **options)

    def run_case(args, bw, caller, station_a, station_b):
        assert (station_a.label, station_b.label) == (a, b)
        if {'xara', 'xara-streisand'} & {a, b}:
            # Exercise the Xara factory's launcher without starting a process.
            from contextlib import ExitStack
            station = station_a if a in ('xara', 'xara-streisand') else station_b
            with ExitStack() as resources:
                assert station.open(args, bw, None, 'A', 'B', tmp_path / 'log', resources) is endpoint
        cases.append((bw, caller))
        return {'ok': True}

    endpoint = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(pair, 'Xara', lambda *args: endpoint)
    monkeypatch.setattr(pair, 'load_kit', load)
    monkeypatch.setattr(s, 'peer_station', peer_station)
    monkeypatch.setattr(s, 'provenance', lambda kits: {})
    monkeypatch.setattr(s, 'run_case', run_case)
    monkeypatch.setattr(s, 'summary', lambda *args: None)
    assert pair.main(['pair', '--a', a, '--b', b, '--out', str(tmp_path / 'out')]) == 0
    expected = [label for label in (a, b) if label != 'kestrel']
    assert loaded == validated == expected
    assert cases == [(bw, caller) for bw in (500, 2300, 2750) for caller in (a, b)]
    for label, options in factories:
        if label == 'speedbird':
            assert options['timeout'] == 600 and callable(options['env'])
        else:
            assert label == 'opennms' and options == {}


@pytest.mark.parametrize('argv', [[], ['--a', 'xara'], ['--b', 'opennms'],
                                  ['--a', 'xara', '--b', 'xara'],
                                  ['--a', 'openslot', '--b', 'kestrel'],
                                  ['--a', 'opennms', '--b', 'xara', '--caller', 'speedbird'],
                                  ['--a', 'opennms', '--b', 'xara', '--caller', 'a'],
                                  ['--a', 'opennms', '--b', 'xara', '--bw', '100'],
                                  ['--a', 'opennms', '--b', 'xara', '--bytes', '0']])
def test_peer_free_pair_rejects_invalid_arguments(argv):
    import interop_pair as pair
    with pytest.raises(SystemExit) as error:
        pair.parse_args(['pair', *argv, '--out', '/nonexistent/pair'])
    assert error.value.code == 2


@pytest.mark.parametrize('a,b', [('speedbird', 'opennms'), ('opennms', 'xara'), ('xara', 'kestrel'), ('xara-streisand', 'xara')])
def test_peer_free_per_kit_pair_alias_and_explicit_caller(a, b):
    import interop_pair as pair
    args = pair.parse_args(['pair', '--with', b, '--caller', b, '--caller', b,
                            '--bw', '500', '--bw', '500', '--out', '/nonexistent/pair'], default_a=a)
    assert (args.a, args.b, args.caller, args.bw) == (a, b, [b], [500])


@pytest.mark.parametrize('kit', ['', 'speedbird', 'opennms', 'xara', 'xara-streisand'])
def test_peer_free_pair_shell_entry_delegates_before_peer_validation(kit):
    import os
    import subprocess
    import sys

    env = dict(os.environ, HFMODEM_INTEROP_PYTHON=sys.executable)
    result = subprocess.run(['bash', str(k.INTEROP / kit / 'check.sh'), 'pair', '--help'],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--a' in result.stdout and '--b' in result.stdout and '--with' in result.stdout
    result = subprocess.run(['bash', str(k.INTEROP / kit / 'check.sh'), 'pair', '--a', 'opennms',
                             '--b', 'xara', '--caller', 'speedbird', '--out', '/nonexistent/pair'],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 2 and 'pair callers are opennms and xara' in result.stderr


@pytest.mark.parametrize('mismatch', [False, True])
def test_peer_free_installed_resolution_and_provenance(tmp_path, mismatch):
    import hashlib
    import json
    import os
    import subprocess
    import sys

    # An isolated install fixture must not depend on the caller's editable
    # installs or PYTHONPATH, which may refer to different checkout versions.
    for name in ('hfmodem', 'hfhost', 'creance'):
        package = tmp_path / name
        package.mkdir()
        version = '0.0.2' if mismatch and name == 'hfmodem' else '0.0.1'
        (package / '__init__.py').write_text(f'__version__ = "{version}"\n')
        metadata = tmp_path / f'{name}-0.0.1.dist-info'
        metadata.mkdir()
        (metadata / 'METADATA').write_text(f'Name: {name}\nVersion: 0.0.1\n')
    env = dict(os.environ)
    env.pop('HFMODEM_TREE', None)
    env.pop('HFMODEM_INTEROP_ROOT', None)
    script = f"""
import sys
sys.path[:0] = {[str(tmp_path), str(k.INTEROP)]!r}
import json
import interop_kit as k
k.validate_kestrel_imports()
assert k.ROOT is None
print(json.dumps(k.kestrel_provenance()))
"""
    result = subprocess.run([sys.executable, '-I', '-c', script], cwd=tmp_path,
                            env=env, capture_output=True, text=True)
    if mismatch:
        assert result.returncode != 0
        assert 'hfmodem runtime version disagrees with installed package metadata' in result.stderr
        return
    assert result.returncode == 0, result.stderr
    got = json.loads(result.stdout)
    assert got['kestrel_source_kind'] == 'installed'
    assert got['kestrel_source_root'] is got['kestrel_commit'] is None
    identity = got['kestrel_source_identity']
    assert identity['package_versions'] == dict.fromkeys(('hfmodem', 'hfhost', 'creance'), '0.0.1')
    assert len(identity['sha256']) == 64
    assert identity['files'] == {f'{name}/__init__.py': hashlib.sha256(
        (tmp_path / name / '__init__.py').read_bytes()).hexdigest() for name in identity['package_versions']}
    assert identity['package_origins'] == {name: str(tmp_path / name) for name in identity['package_versions']}


@pytest.mark.parametrize('entry', ['', 'xara', 'xara-streisand', 'opennms', 'speedbird', 'openslot'])
@pytest.mark.parametrize('layout,override,expected', [
    ('checkout', False, 'checkout'), ('checkout', True, 'override'),
    ('no-venv', False, 'path'), ('no-packages', False, 'path'),
    ('standalone', False, 'path'), ('standalone', True, 'override'),
])
def test_peer_free_shell_selects_only_its_checkout_environment(tmp_path, entry, layout, override, expected):
    import os
    import shutil
    import subprocess

    root = tmp_path / 'checkout'
    interop = root / ('standalone' if layout == 'standalone' else 'tools/interop')
    here = interop / entry
    here.mkdir(parents=True)
    shutil.copyfile(k.INTEROP / entry / 'check.sh', here / 'check.sh')
    if layout != 'no-packages':
        package = root / 'packages/hfmodem'
        package.mkdir(parents=True)
        (package / 'pyproject.toml').write_text('[project]\nname = "hfmodem"\n')

    def interpreter(path, label):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\nprintf "%s\\n" "' + label + '"\n')
        path.chmod(0o755)

    if layout != 'no-venv':
        interpreter(root / '.venv/bin/python', 'checkout')
    interpreter(tmp_path / 'bin/python3', 'path')
    interpreter(tmp_path / 'override', 'override')
    env = dict(os.environ, PATH=str(tmp_path / 'bin') + os.pathsep + os.environ.get('PATH', ''))
    env.pop('HFMODEM_INTEROP_PYTHON', None)
    if override:
        env['HFMODEM_INTEROP_PYTHON'] = str(tmp_path / 'override')
    got = subprocess.run(['bash', str(here / 'check.sh'), '--help'], cwd=tmp_path,
                         env=env, capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    assert got.stdout.strip() == expected


@pytest.mark.parametrize('entry', ['', 'xara', 'xara-streisand', 'opennms', 'speedbird', 'openslot'])
def test_peer_free_shell_worktree_uses_its_own_then_shared_venv(tmp_path, entry):
    import os
    import shutil
    import subprocess

    main, worktree = tmp_path / 'main', tmp_path / 'worktree'
    main.mkdir()
    def git(*args):
        subprocess.run(['git', '-C', str(main), *args], check=True, capture_output=True)
    git('init')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
        'commit', '--allow-empty', '-m', 'fixture')
    git('worktree', 'add', '--detach', str(worktree))
    here = worktree / 'tools/interop' / entry
    here.mkdir(parents=True)
    shutil.copyfile(k.INTEROP / entry / 'check.sh', here / 'check.sh')
    package = worktree / 'packages/hfmodem'
    package.mkdir(parents=True)
    (package / 'pyproject.toml').write_text('[project]\nname = "hfmodem"\n')
    env = dict(os.environ)
    env.pop('HFMODEM_INTEROP_PYTHON', None)
    for root, label in ((main, 'shared'), (worktree, 'own')):
        python = root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\nprintf "%s\\n" "' + label + '"\n')
        python.chmod(0o755)
        got = subprocess.run(['bash', str(here / 'check.sh'), '--help'], cwd=tmp_path,
                             env=env, capture_output=True, text=True)
        assert got.returncode == 0, got.stderr
        assert got.stdout.strip() == label


@pytest.mark.parametrize('in_tree', [True, False])
def test_peer_free_cache_namespace_preserves_checkout_root(tmp_path, monkeypatch, in_tree):
    import hashlib
    import runpy
    import shutil

    root = tmp_path / 'checkout'
    here = root / 'tools/interop' if in_tree else root
    here.mkdir(parents=True)
    if in_tree:
        for name in ('hfmodem', 'hfhost', 'creance'):
            project = root / 'packages' / name
            project.mkdir(parents=True)
            (project / 'pyproject.toml').write_text('[project]\nversion = "0.3.2"\n')
    shutil.copyfile(k.INTEROP / 'interop_kit.py', here / 'interop_kit.py')
    shutil.copytree(k.INTEROP / 'xara', here / 'xara')
    for variable in ('HFMODEM_TREE', 'HFMODEM_INTEROP_ROOT', 'HFMODEM_INTEROP_CACHE'):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    isolated = runpy.run_path(str(here / 'interop_kit.py'))
    expected = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    assert isolated['REPOSITORY'] == root.resolve()
    assert isolated['cache']('xara').name == expected
    # The cache namespace follows the caller's checkout, including another tree.
    other = tmp_path / 'another-checkout'
    digest = hashlib.sha256(str(other.resolve()).encode()).hexdigest()[:16]
    assert isolated['default_cache']('xara', other).name == digest
    import os
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=str(here))
    got = subprocess.check_output([sys.executable, '-c', 'import paths; print(paths.CACHE)'],
                                  cwd=here / 'xara', env=env, text=True).strip()
    assert Path(got).name == expected


def test_peer_free_new_source_selector_takes_precedence(tmp_path, monkeypatch):
    import runpy
    monkeypatch.setenv('HFMODEM_TREE', str(tmp_path / 'new'))
    monkeypatch.setenv('HFMODEM_INTEROP_ROOT', str(tmp_path / 'old'))
    isolated = runpy.run_path(str(k.INTEROP / 'interop_kit.py'))
    assert isolated['ROOT'] == (tmp_path / 'new').resolve()
