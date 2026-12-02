# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station profile admission and recording, with no native tool launches."""
import base64
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from hfmodem.bbs.install import InstallError, Installer, main
from hfmodem.bbs.recipes import lord, lord_inputs, lord_operator, zork
from .test_install import make_recipe

GCC = 'cc (Debian 14.2.0-19) 14.2.0'
# Deliberately invented versions; only the conductor can record real pins.
GXX = 'c++ (Debian 14.2.0-19) 14.2.0'
LINUX = ('Linux x86_64', GCC, GXX, '/opt/node/bin/node', 'v24.99.1', '999', 'v12.99.1', '11.99.1')


def platform(monkeypatch, system, machine):
    monkeypatch.setattr(zork.platform, 'system', lambda: system)
    monkeypatch.setattr(zork.platform, 'machine', lambda: machine)


def fake_node(monkeypatch, profile):
    target, compiler, cxx_compiler, node, version, abi, gyp, npm = profile
    monkeypatch.setattr(lord, 'observe_compiler', lambda cwd: (target, compiler))
    headers = Path(node).parent.parent/'include/node'
    is_file, read_text = Path.is_file, Path.read_text
    monkeypatch.setattr(Path, 'is_file', lambda path: True if path.parent == headers else is_file(path))
    macros = ''.join(f'#define NODE_{part}_VERSION {number}\n' for part, number in
                     zip(('MAJOR', 'MINOR', 'PATCH'), version[1:].split('.')))
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **kw:
                        macros if path == headers/'node_version.h' else read_text(path, *a, **kw))
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        if argv == [lord.CXX, '--version']: return cxx_compiler+'\n'
        assert argv[0] == node
        if argv[1] == '-p': return version+';'+abi+'\n'
        npm_path, gyp_path = lord.node_tools(Path(node))
        assert argv[1] in (str(npm_path), str(gyp_path))
        return (gyp if argv[1] == str(gyp_path) else npm)+'\n'
    monkeypatch.setattr(lord, 'run_offline', run)
    return calls


def test_linux_zork_requires_reviewed_record_not_known_gcc_family(tmp_path, monkeypatch):
    platform(monkeypatch, 'Linux', 'x86_64')
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        return GCC+'\nCopyright fixture\n'
    monkeypatch.setattr(zork, 'run_offline', run)
    with pytest.raises(InstallError, match='no validated Zork toolchain'):
        zork.toolchain(tmp_path)
    assert zork.observe_toolchain(tmp_path) == ('Linux x86_64', GCC)
    monkeypatch.setattr(zork, 'TOOLCHAINS', zork.TOOLCHAINS | {('Linux x86_64', GCC)})
    assert zork.toolchain(tmp_path) == 'Linux x86_64; '+GCC
    assert all(argv == ['/usr/bin/cc', '--version'] for argv in calls)
    platform(monkeypatch, 'Linux', 'aarch64')
    with pytest.raises(InstallError): zork.toolchain(tmp_path)
    platform(monkeypatch, 'Linux', 'x86_64')
    monkeypatch.setattr(zork, 'run_offline', lambda *a, **kw: GCC+' drift')
    with pytest.raises(InstallError): zork.toolchain(tmp_path)


@pytest.mark.parametrize('compiler', [lord.CLANG, 'Apple clang version 21.0.0 (clang-2100.1.1.101)'])
def test_mac_lord_profiles_remain_exact(tmp_path, monkeypatch, compiler):
    platform(monkeypatch, 'Darwin', 'arm64')
    profile = ('macOS arm64', compiler, compiler, str(lord.NODE), 'v26.8.1', '147', 'v12.4.0', '11.19.0')
    calls = fake_node(monkeypatch, profile)
    assert lord.observe_toolchain(tmp_path) == profile
    if compiler != lord.CLANG:
        with pytest.raises(InstallError, match='reviewed profile'): lord.toolchain(tmp_path)
    else:
        assert lord.toolchain(tmp_path) == '; '.join((profile[0],
            f'CC={lord.CC}: {compiler}', f'CXX={lord.CXX}: {compiler}',
            str(lord.NODE), 'v26.8.1;147', *profile[6:]))
    assert [lord.CXX, '--version'] in calls
    assert all(argv[0] in (str(lord.NODE), lord.CXX) for argv in calls)


def test_linux_lord_requires_explicit_selection_and_review(tmp_path, monkeypatch):
    platform(monkeypatch, 'Linux', 'x86_64')
    calls = fake_node(monkeypatch, LINUX)
    with pytest.raises(InstallError, match='explicit --node'): lord.toolchain(tmp_path)
    assert not calls
    selection = {'node': Path(LINUX[3]), 'node_version': LINUX[4]}
    assert lord.observe_toolchain(tmp_path, **selection) == LINUX
    with pytest.raises(InstallError, match='reviewed profile'): lord.toolchain(tmp_path, **selection)
    monkeypatch.setattr(lord, 'TOOLCHAINS', lord.TOOLCHAINS | {LINUX})
    assert lord.toolchain(tmp_path, **selection).startswith('Linux x86_64; CC='+lord.CC+': '+GCC)
    assert any(argv[1] == '/opt/node/lib/node_modules/npm/node_modules/node-gyp/bin/node-gyp.js' for argv in calls)


@pytest.mark.parametrize('system,machine', [('Darwin', 'arm64'), ('Linux', 'x86_64')])
@pytest.mark.parametrize('field', range(8))
def test_lord_refuses_drift_in_every_profile_field(tmp_path, monkeypatch, system, machine, field):
    platform(monkeypatch, system, machine)
    profile = LINUX if system == 'Linux' else next(p for p in lord.TOOLCHAINS if p[0] == 'macOS arm64')
    monkeypatch.setattr(lord, 'TOOLCHAINS', frozenset({profile}))
    changed = list(profile)
    changed[field] += '-drift'
    monkeypatch.setattr(lord, 'observe_toolchain', lambda *a, **kw: tuple(changed))
    with pytest.raises(InstallError, match='reviewed profile'): lord.toolchain(tmp_path)


@pytest.mark.parametrize('node,version', [
    ('node', 'v24.1.0'), ('/opt/node/bin/node', '24.1.0'),
    ('/opt/node/bin/node', 'v24'), ('/opt/node/../bin/node', 'v24.1.0'),
    ('/opt/node/bin/other', 'v24.1.0'), (None, 'v24.1.0'), ('/opt/node/bin/node', None),
])
def test_lord_node_selection_is_explicit(node, version):
    with pytest.raises(InstallError): lord.node_selection(node, version)


@pytest.mark.parametrize('failure', ['version', 'missing_headers', 'wrong_headers'])
def test_node_observation_refuses_wrong_or_missing_local_headers(tmp_path, monkeypatch, failure):
    fake_node(monkeypatch, LINUX)
    if failure == 'missing_headers': monkeypatch.setattr(Path, 'is_file', lambda _: False)
    if failure == 'wrong_headers': monkeypatch.setattr(Path, 'read_text', lambda _: '#define NODE_MAJOR_VERSION 1\n')
    version = 'v24.0.0' if failure == 'version' else LINUX[4]
    with pytest.raises(InstallError):
        lord.observe_toolchain(tmp_path, node=Path(LINUX[3]), node_version=version)


@pytest.mark.parametrize('game', ['zork', 'lord'])
def test_record_toolchain_prints_candidate_without_acceptance_or_state(tmp_path, monkeypatch, capsys, game):
    module = zork if game == 'zork' else lord
    observed = LINUX[:2] if game == 'zork' else LINUX
    before = module.TOOLCHAINS
    monkeypatch.setattr(module, 'observe_toolchain', lambda *a, **kw: observed)
    monkeypatch.setattr(Installer, 'install', lambda *a, **kw: pytest.fail('recording attempted install'))
    root = tmp_path/'absent-state'
    args = ['--root', str(root), 'install', game, '--record-toolchain']
    if game == 'lord': args += ['--node', LINUX[3], '--node-version', LINUX[4]]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['allowlist_entry'] == list(observed)
    assert result['observed']['compiler'] == GCC
    if game == 'lord':
        assert result['observed']['cxx_compiler'] == GXX
        assert result['observed']['cc'] == lord.CC
        assert result['observed']['cxx'] == lord.CXX
    assert not result['allowlisted']
    assert 'Review and commit' in result['action']
    assert module.TOOLCHAINS == before
    assert not root.exists()


@pytest.mark.parametrize('arguments', [
    ['verify', 'lord', '--record-toolchain'], ['install', 'zork', '--node', LINUX[3], '--node-version', LINUX[4]],
    ['install', 'lord', '--node', LINUX[3]], ['install', 'lord', '--node-version', LINUX[4]],
    ['install', 'zork', '--record-toolchain', '--input', 'x=y'],
])
def test_toolchain_cli_refuses_misplaced_options(tmp_path, arguments):
    with pytest.raises(SystemExit) as error: main(['--root', str(tmp_path), *arguments])
    assert error.value.code == 2


@pytest.mark.parametrize('field', range(8))
def test_each_toolchain_field_changes_install_key_and_receipt(tmp_path, field):
    definition, supplied = make_recipe(tmp_path)
    installer = Installer(tmp_path/'state')
    profile = list(LINUX)
    first_identity = '; '.join(profile)
    first = installer.install(replace(definition, toolchain=lambda _: first_identity), supplied)
    profile[field] += '-changed'
    second_identity = '; '.join(profile)
    second = installer.install(replace(definition, toolchain=lambda _: second_identity), supplied)
    assert first != second
    assert installer.verify('fixture', first)['toolchain_profile'] == first_identity
    assert installer.verify('fixture', second)['toolchain_profile'] == second_identity


def test_linux_dependency_closure_requires_reviewed_pin(monkeypatch):
    monkeypatch.setattr(lord_inputs, 'LINUX_X64_ESBUILD', None)
    with pytest.raises(InstallError): lord_inputs.tarballs('Linux x86_64')
    candidate = ('node_modules/@esbuild/linux-x64', 'fixture', 'a'*64, 'sha512-fixture', 'MIT')
    monkeypatch.setattr(lord_inputs, 'LINUX_X64_ESBUILD', candidate)
    assert lord_inputs.tarballs('Linux x86_64') == (candidate, *lord_inputs.TARBALLS[1:])
    assert lord_inputs.tarballs('macOS arm64') == lord_inputs.TARBALLS
    with pytest.raises(InstallError): lord_inputs.tarballs('Linux aarch64')


@pytest.mark.parametrize('node,version', [(lord.NODE, 'v26.8.1'), (Path(LINUX[3]), LINUX[4])])
def test_offline_build_uses_selected_npm_gyp_and_own_header_prefix(tmp_path, monkeypatch, node, version):
    lock = b'{"packages": {}}'
    archive = tmp_path/'source.tar'
    with tarfile.open(archive, 'w') as handle:
        for name, data in [('package-lock.json', lock), ('LICENSE', b'fixture license')]:
            entry = tarfile.TarInfo('LORD.ts-'+lord.REVISION+'/'+name)
            entry.size = len(data)
            handle.addfile(entry, io.BytesIO(data))
    output = tmp_path/'output'
    output.mkdir()
    monkeypatch.setattr(lord, 'toolchain', lambda *a, **kw: 'fixture reviewed profile')
    monkeypatch.setattr(lord, 'LOCK_SHA256', hashlib.sha256(lock).hexdigest())
    monkeypatch.setattr(lord.lord_hook, 'apply', lambda _: None)
    calls = []
    npm, gyp = lord.node_tools(node)
    def run(argv, **kwargs):
        calls.append(argv)
        if argv[0] == '/usr/bin/env':
            assert argv[1:3] == ['CC='+lord.CC, 'CXX='+lord.CXX]
            argv = argv[3:]
        assert argv[0] == str(node)
        assert kwargs['path'] == (node.parent,)
        assert kwargs['timeout'] >= 120
        if argv[1] == str(npm):
            assert argv[2:4] == ['ci', '--omit=dev']
            assert '--offline' in argv and '--ignore-scripts' in argv
        else:
            assert argv[1:4] == [str(gyp), 'rebuild', '--release']
            assert '--nodedir='+str(node.parent.parent) in argv
            assert '-j1' in argv
            assert kwargs['cwd'].name == 'better-sqlite3'
            native = kwargs['cwd']/'build/Release/better_sqlite3.node'
            native.parent.mkdir(parents=True)
            native.write_bytes(b'fixture compiled module')
        return 'fixture offline build'
    monkeypatch.setattr(lord, 'run_offline', run)
    tools = lord.build(output, {'lord-source': archive}, node=node, node_version=version, dependencies=())
    assert len(calls) == 2
    assert tools['node'] == str(node) and tools['node_version'] == version
    assert tools['nodedir'] == str(node.parent.parent)
    assert tools['node_gyp_path'] == str(gyp)
    assert tools['cc'] == lord.CC and tools['cxx'] == lord.CXX
    lord.verify_tree(output)


def test_linux_recipe_passes_selection_through_operator_staging_and_smoke(tmp_path, monkeypatch):
    from hfmodem.bbs.recipes import lord_smoke
    from hfmodem.bbs.games.lord import LordAdapter, LordContext, LordFactory
    from hfmodem.bbs.model import Presentation
    platform(monkeypatch, 'Linux', 'x86_64')
    monkeypatch.setattr(lord, 'tarballs', lambda target: ())
    source = tmp_path/'source.tar'
    source.touch()
    selection = {'node': Path(LINUX[3]), 'node_version': LINUX[4]}
    definition, supplied = lord_operator.prepare(source, tmp_path/'cache', tmp_path, **selection)
    assert supplied == {'lord-source': source}
    assert definition.builder.keywords['node'] == selection['node']
    assert definition.toolchain.keywords == selection
    assert not definition.validated
    class Realm:
        def __init__(self, output, state, *, node): assert node == selection['node']
        def __enter__(self): return self
        def __exit__(self, *exc): pass
        def enter(self, *args): pass
        def fight(self): pass
        def stats(self): return 'persistent fixture stats'
        def quit(self): pass
    monkeypatch.setattr(lord_smoke, 'Realm', Realm)
    definition.smoke(tmp_path/'output', tmp_path/'smoke')
    context = LordContext('a'*32, 'local', 60, 900, False, Presentation(), True)
    adapter = LordFactory(tmp_path/'output', tmp_path/'world', node=selection['node']).for_session(context)
    assert isinstance(adapter, LordAdapter)
    assert adapter.argv[0] == LINUX[3]


@pytest.mark.parametrize('drift', [False, True])
def test_startup_rechecks_receipt_selection_and_passes_it_to_factory(tmp_path, monkeypatch, drift):
    from hfmodem.bbs.config import BBSConfig
    from hfmodem.bbs.games.registry import configured_games
    monkeypatch.setattr(Installer, 'inspect', lambda *a: {'active': 'fixture', 'enabled': True})
    monkeypatch.setattr(Installer, 'verify', lambda *a: {
        'profile': lord.PROFILE, 'validated': True, 'toolchain_profile': 'reviewed fixture',
        'toolchain': {'node': LINUX[3], 'node_version': LINUX[4]}})
    calls = []
    def toolchain(folder, **selection):
        calls.append(selection)
        return 'drift' if drift else 'reviewed fixture'
    monkeypatch.setattr(lord, 'toolchain', toolchain)
    games = configured_games(BBSConfig(state_root=tmp_path, games={'lord': {'enabled': True}}))
    assert calls == [{'node': Path(LINUX[3]), 'node_version': LINUX[4]}]
    if drift: assert games == {}
    else: assert games['lord'].node == Path(LINUX[3])


def test_linux_zork_keeps_hook_make_and_smoke(tmp_path, monkeypatch):
    platform(monkeypatch, 'Linux', 'x86_64')
    monkeypatch.setattr(zork, 'TOOLCHAINS', zork.TOOLCHAINS | {('Linux x86_64', GCC)})
    source = tmp_path/'source'/('frotz-'+zork.FROTZ_REVISION)
    source.mkdir(parents=True)
    (source/'COPYING').write_text('fixture license')
    inputs = {}
    for name in ('frotz-source', 'zork-story', 'zork-license'):
        inputs[name] = tmp_path/name
        inputs[name].write_text('fixture input')
    monkeypatch.setattr(zork, 'safe_extract', lambda *_: None)
    hooks = []
    monkeypatch.setattr(zork.frotz_hook, 'apply', lambda folder: hooks.append(folder))
    def run(argv, **kwargs):
        if argv == ['/usr/bin/cc', '--version']: return GCC+'\n'
        assert argv == ['/usr/bin/make', '-j1', 'dfrotz', 'SOUND=none', 'CC=/usr/bin/cc']
        assert kwargs['cwd'] == source
        (source/'dfrotz').write_bytes(b'fixture compiled runtime')
        return 'fixture build'
    monkeypatch.setattr(zork, 'run_offline', run)
    output = tmp_path/'output'
    output.mkdir()
    assert zork.build(output, inputs)['profile'] == 'Linux x86_64; '+GCC
    assert hooks == [source]
    assert zork.recipe().smoke is zork.smoke


@pytest.mark.parametrize('corruption', [None, 'archive', 'lock', 'cache'])
def test_record_linux_dependency_checks_source_lock_and_cache(tmp_path, monkeypatch, capsys, corruption):
    before = lord_inputs.LINUX_X64_ESBUILD
    data = b'fixture Linux esbuild tarball'
    integrity = 'sha512-'+base64.b64encode(hashlib.sha512(data).digest()).decode()
    key = 'node_modules/@esbuild/linux-x64'
    url = 'https://example.invalid/linux-x64.tgz'
    lock = json.dumps({'packages': {key: {'resolved': url, 'integrity': integrity}}}).encode()
    source = tmp_path/'lord.tar'
    with tarfile.open(source, 'w') as archive:
        entry = tarfile.TarInfo('LORD.ts-'+lord.REVISION+'/package-lock.json')
        entry.size = len(lock)
        archive.addfile(entry, io.BytesIO(lock))
    monkeypatch.setattr(lord_operator, 'SOURCE_SHA256', hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(lord_operator, 'LOCK_SHA256', hashlib.sha256(lock).hexdigest())
    cache = tmp_path/'cache'
    hashed = hashlib.sha512(data).hexdigest()
    blob = cache/'_cacache/content-v2/sha512'/hashed[:2]/hashed[2:4]/hashed[4:]
    blob.parent.mkdir(parents=True)
    blob.write_bytes(data)
    if corruption == 'archive': source.write_bytes(b'drift')
    elif corruption == 'lock': monkeypatch.setattr(lord_operator, 'LOCK_SHA256', '0'*64)
    elif corruption == 'cache': blob.write_bytes(b'drift')
    monkeypatch.setattr(lord, 'observe_toolchain', lambda *a, **kw: LINUX)
    args = ['--root', str(tmp_path/'state'), 'install', 'lord', '--record-toolchain',
            '--node', LINUX[3], '--node-version', LINUX[4], '--lord-source', str(source), '--npm-cache', str(cache)]
    if corruption:
        with pytest.raises(SystemExit) as error: main(args)
        assert error.value.code == 1
    else:
        assert main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['linux_esbuild'] == [key, url, hashlib.sha256(data).hexdigest(), integrity, 'MIT']
        assert lord_inputs.LINUX_X64_ESBUILD == before
    assert not (tmp_path/'state').exists()
