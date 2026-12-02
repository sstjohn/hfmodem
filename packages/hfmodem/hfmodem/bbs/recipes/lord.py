# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pinned, operator-acquired LORD.ts runtime; no game assets are distributed."""
import base64
from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat

from ..games.lord import NODE, PROFILE
from ..install import InstallError, PinnedInput, Recipe, digest, run_offline, safe_extract
from . import lord_hook
from .lord_inputs import TARBALLS, tarballs
from .zork import observe_toolchain as observe_compiler

REVISION = '1e3b30e0cf3b0d93af80d6c6833ba55b31705328'
SOURCE_SHA256 = 'e3bccae0cdab914ef6db1e2e36433b92784c500af40f2558f230c0a6b467826e'
LOCK_SHA256 = '5625d9466d6cf594e0b63f7fbce8fa65233f5c5521d3b388a5c710bfad0fc45f'
NPM = Path('/opt/homebrew/lib/node_modules/npm/bin/npm-cli.js')
CLANG = 'Apple clang version 21.0.0 (clang-2100.4.1.1)'
CC = '/usr/bin/cc'
CXX = '/usr/bin/c++'
TOOLCHAINS = frozenset({
    ('macOS arm64', CLANG, CLANG, str(NODE), 'v26.8.1', '147', 'v12.4.0', '11.19.0'),
    # shackbook: replace every None from --record-toolchain in a reviewed commit.
    ('Linux x86_64', None, None, '/opt/node/bin/node', None, None, None, None),
})
INPUTS = (PinnedInput('lord-source',SOURCE_SHA256,
    f'https://codeload.github.com/talisto/LORD.ts/tar.gz/{REVISION}',REVISION,
    'GPL-3.0; upstream assets operator-supplied, not redistributed'),) + tuple(
        PinnedInput(f'npm-{i:03d}',sha,url,integrity,license)
        for i,(_,url,sha,integrity,license) in enumerate(TARBALLS))


def node_selection(node=None, node_version=None):
    if node is None and node_version is None:
        if (platform.system(), platform.machine()) != ('Darwin', 'arm64'):
            raise InstallError('LORD requires explicit --node and --node-version on this platform')
        return NODE, 'v26.8.1'
    if (node is None or node_version is None or not Path(node).is_absolute()
            or '..' in Path(node).parts or Path(node).name != 'node'
            or Path(node).parent.name != 'bin'
            or not re.fullmatch(r'v[0-9]+\.[0-9]+\.[0-9]+', node_version)):
        raise InstallError('LORD requires an absolute bin/node path and exact vMAJOR.MINOR.PATCH version')
    return Path(node), node_version


def node_tools(node):
    npm = NPM if node == NODE else node.parent.parent/'lib/node_modules/npm/bin/npm-cli.js'
    return npm, npm.parent.parent/'node_modules/node-gyp/bin/node-gyp.js'


def observe_toolchain(cwd: Path, *, node=None, node_version=None) -> tuple[str, ...]:
    node, node_version = node_selection(node, node_version)
    target, compiler = observe_compiler(cwd)
    cxx_compiler = run_offline([CXX, '--version'], cwd=cwd).splitlines()[0]
    npm_path, gyp_path = node_tools(node)
    version, abi = run_offline([str(node),'-p','process.version+";"+process.versions.modules'],cwd=cwd).strip().split(';')
    if version != node_version or not abi.isdigit():
        raise InstallError('LORD Node version differs from the explicit selection')
    # node-gyp accepts the prefix and reads prefix/include/node. Missing headers
    # must fail here, rather than falling back to downloading a header archive.
    headers = node.parent.parent/'include/node'
    for name in ('node.h', 'node_version.h', 'common.gypi', 'config.gypi'):
        if not (headers/name).is_file():
            raise InstallError('LORD Node install is missing its own headers: '+str(headers/name))
    macros = dict(re.findall(r'^#define NODE_(MAJOR|MINOR|PATCH)_VERSION\s+(\d+)\s*$',
                             (headers/'node_version.h').read_text(), re.M))
    header_version = 'v'+'.'.join(macros.get(part, '') for part in ('MAJOR', 'MINOR', 'PATCH'))
    if header_version != version:
        raise InstallError('LORD Node headers differ from selected Node version')
    gyp = run_offline([str(node),str(gyp_path),'--version'],cwd=cwd).strip()
    npm = run_offline([str(node),str(npm_path),'--version'],cwd=cwd).strip()
    return target, compiler, cxx_compiler, str(node), version, abi, gyp, npm


def toolchain(cwd: Path, *, node=None, node_version=None) -> str:
    observed = observe_toolchain(cwd, node=node, node_version=node_version)
    if observed not in TOOLCHAINS:
        raise InstallError('LORD toolchain drift; reinstall with a reviewed profile')
    target, compiler, cxx_compiler, path, version, abi, gyp, npm = observed
    return '; '.join((target, f'CC={CC}: {compiler}', f'CXX={CXX}: {cxx_compiler}',
                      path, version+';'+abi, gyp, npm))


def _safe(path):
    for parent in (path,*path.parents):
        if parent.is_symlink():
            raise InstallError('runtime tree contains a symlink')


def _files(folder):
    _safe(folder)
    result = {}
    for path in sorted(folder.rglob('*')):
        _safe(path)
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise InstallError('runtime tree contains a special file')
        relative = path.relative_to(folder).as_posix()
        if relative not in ('lord-tree.json','receipt.json'):
            result[relative] = digest(path)
        if len(result)>40000:
            raise InstallError('runtime tree file bound')
    return result


def write_tree(folder: Path) -> None:
    (folder/'lord-tree.json').write_text(json.dumps(_files(folder),sort_keys=True,indent=2)+'\n')


def verify_tree(folder: Path) -> None:
    _safe(folder/'lord-tree.json')
    if (folder/'lord-tree.json').stat().st_size>8388608:
        raise InstallError('runtime manifest bound')
    def unique(pairs):
        result = {}
        for key,value in pairs:
            if key in result: raise InstallError('duplicate runtime path')
            result[key] = value
        return result
    manifest = json.loads((folder/'lord-tree.json').read_text(),object_pairs_hook=unique)
    if not isinstance(manifest,dict) or not manifest:
        raise InstallError('invalid runtime manifest')
    for name,sha in manifest.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or '..' in path.parts or '\\' in name or path.as_posix()!=name
                or name in ('lord-tree.json','receipt.json') or not isinstance(sha,str)
                or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha)):
            raise InstallError('unsafe runtime manifest entry')
    if manifest!=_files(folder):
        raise InstallError('installed runtime tree identity changed')


def build(output: Path, inputs: dict[str,Path], *, node=None, node_version=None, dependencies=None) -> dict:
    profile = toolchain(output) if node is None else toolchain(output, node=node, node_version=node_version)
    node, node_version = node_selection(node, node_version)
    npm_path, gyp_path = node_tools(node)
    dependencies = TARBALLS if dependencies is None else dependencies
    source_root = output.parent/'source'
    safe_extract(inputs['lord-source'],source_root)
    source = source_root/('LORD.ts-'+REVISION)
    if digest(source/'package-lock.json')!=LOCK_SHA256:
        raise InstallError('LORD npm lock drift')
    lock = json.loads((source/'package-lock.json').read_text())['packages']
    lord_hook.apply(source)
    cache = output.parent/'npm-cache'
    log = []
    def npm(*args):
        log.append(run_offline([str(node),str(npm_path),*map(str,args),'--cache',str(cache),
                    '--offline','--ignore-scripts','--no-audit','--no-fund'],
                    cwd=source,timeout=180,path=(node.parent,)))
    for i,(key,url,sha,integrity,_) in enumerate(dependencies):
        item = lock[key]
        data = inputs[f'npm-{i:03d}'].read_bytes()
        if (item.get('resolved')!=url or item.get('integrity')!=integrity
                or hashlib.sha256(data).hexdigest()!=sha
                or 'sha512-'+base64.b64encode(hashlib.sha512(data).digest()).decode()!=integrity):
            raise InstallError('LORD dependency integrity mismatch')
        # npm classifies extensionless local paths as directories, not tarballs.
        tarball = output.parent/f'npm-{i:03d}.tgz'
        tarball.write_bytes(data)
        npm('cache','add',tarball)
    npm('ci','--omit=dev')
    log.append(run_offline(['/usr/bin/env','CC='+CC,'CXX='+CXX,
        str(node),str(gyp_path),'rebuild','--release',
        '--nodedir='+str(node.parent.parent),'-j1'],
        cwd=source/'node_modules/better-sqlite3', timeout=180,path=(node.parent,)))
    native = source/'node_modules/better-sqlite3/build/Release/better_sqlite3.node'
    native_bytes = native.read_bytes()
    shutil.rmtree(native.parents[1])
    native.parent.mkdir(parents=True)
    native.write_bytes(native_bytes)
    links = {name:source/item['resolved'] for name,item in lock.items() if item.get('link')}
    for name,target in links.items():
        path = source/name
        if not path.is_symlink() or path.resolve()!=target.resolve() or not target.resolve().is_relative_to(source.resolve()):
            raise InstallError('unreviewed LORD workspace link')
        path.unlink()
        shutil.copytree(target,path,symlinks=True)
    for path in list(source.rglob('*')):
        if path.is_symlink():
            if path.parent.name!='.bin':
                raise InstallError('unreviewed runtime link')
            path.unlink()
    shutil.move(str(source),output/'tree')
    shutil.copyfile(output/'tree/LICENSE',output/'LICENSE')
    (output/'HF-LORD-HOOK.py').write_bytes(Path(lord_hook.__file__).read_bytes())
    (output/'build.log').write_text('\n'.join(log))
    write_tree(output)
    verify_tree(output)
    return {'profile':profile,'node':str(node),'node_version':node_version,
            'cc':CC,'cxx':CXX,
            'nodedir':str(node.parent.parent),'node_gyp_path':str(gyp_path),
            'scripts':['better-sqlite3 node-gyp rebuild --release -j1']}


def smoke(output: Path,state: Path, *, node=NODE) -> None:
    from .lord_smoke import Realm
    with Realm(output,state,node=node) as realm:
        realm.enter('a'*32,'SmokeAlpha')
        realm.fight()
        first = realm.stats()
        realm.quit()
        realm.enter('a'*32,'SmokeAlpha')
        if realm.stats()!=first:
            raise InstallError('LORD committed stats did not persist')
        realm.quit()


def recipe(*, node=None, node_version=None) -> Recipe:
    identity = digest(Path(lord_hook.__file__))
    definition = Recipe('lord','1',PROFILE,INPUTS,('lord-tree.json','LICENSE','build.log','HF-LORD-HOOK.py'),
        build,smoke,validated=False,dependency_identity='npm-lock='+LOCK_SHA256+';hook='+identity,
        toolchain=toolchain)
    if node is None and node_version is None:
        # Retain construction of the existing Mac recipe without probing tools.
        return definition
    node, node_version = node_selection(node, node_version)
    target = 'macOS arm64' if (platform.system(), platform.machine()) == ('Darwin','arm64') else f'{platform.system()} {platform.machine()}'
    dependencies = tarballs(target)
    inputs = (INPUTS[0],) + tuple(PinnedInput(f'npm-{i:03d}',sha,url,integrity,license)
        for i,(_,url,sha,integrity,license) in enumerate(dependencies))
    return replace(definition, inputs=inputs,
        builder=partial(build,node=node,node_version=node_version,dependencies=dependencies),
        smoke=partial(smoke,node=node),
        toolchain=partial(toolchain,node=node,node_version=node_version))
