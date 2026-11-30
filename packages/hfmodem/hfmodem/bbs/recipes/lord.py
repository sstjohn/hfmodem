# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pinned, operator-acquired LORD.ts runtime; no game assets are distributed."""
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat

from ..games.lord import NODE, PROFILE
from ..install import InstallError, PinnedInput, Recipe, digest, run_offline, safe_extract
from . import lord_hook
from .lord_inputs import TARBALLS

REVISION = '1e3b30e0cf3b0d93af80d6c6833ba55b31705328'
SOURCE_SHA256 = 'e3bccae0cdab914ef6db1e2e36433b92784c500af40f2558f230c0a6b467826e'
LOCK_SHA256 = '5625d9466d6cf594e0b63f7fbce8fa65233f5c5521d3b388a5c710bfad0fc45f'
NPM = Path('/opt/homebrew/lib/node_modules/npm/bin/npm-cli.js')
GYP = NPM.parent.parent/'node_modules/node-gyp/bin/node-gyp.js'
CLANG = 'Apple clang version 21.0.0 (clang-2100.4.1.1)'
INPUTS = (PinnedInput('lord-source',SOURCE_SHA256,
    f'https://codeload.github.com/talisto/LORD.ts/tar.gz/{REVISION}',REVISION,
    'GPL-3.0; upstream assets operator-supplied, not redistributed'),) + tuple(
        PinnedInput(f'npm-{i:03d}',sha,url,integrity,license)
        for i,(_,url,sha,integrity,license) in enumerate(TARBALLS))


def toolchain(cwd: Path) -> str:
    if (platform.system(),platform.machine())!=('Darwin','arm64'):
        raise InstallError('LORD requires the reviewed macOS arm64 toolchain')
    compiler = run_offline(['/usr/bin/cc','--version'],cwd=cwd).splitlines()[0]
    node = run_offline([str(NODE),'-p','process.version+";"+process.versions.modules'],cwd=cwd).strip()
    gyp = run_offline([str(NODE),str(GYP),'--version'],cwd=cwd).strip()
    npm = run_offline([str(NODE),str(NPM),'--version'],cwd=cwd).strip()
    if (compiler,node,gyp,npm)!=(CLANG,'v26.8.1;147','v12.4.0','11.19.0'):
        raise InstallError('LORD toolchain drift; reinstall with a reviewed profile')
    return '; '.join(('macOS arm64',compiler,str(NODE),node,gyp,npm))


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


def build(output: Path, inputs: dict[str,Path]) -> dict:
    profile = toolchain(output)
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
        log.append(run_offline([str(NODE),str(NPM),*map(str,args),'--cache',str(cache),
                    '--offline','--ignore-scripts','--no-audit','--no-fund'],
                    cwd=source,timeout=180,path=(NODE.parent,)))
    for i,(key,url,sha,integrity,_) in enumerate(TARBALLS):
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
    log.append(run_offline([str(NODE),str(GYP),'rebuild','--release',
        '--nodedir='+str(NODE.parent.parent),'-j1'],cwd=source/'node_modules/better-sqlite3',
        timeout=180,path=(NODE.parent,)))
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
    return {'profile':profile,'node':str(NODE),'node_gyp':'12.4.0','scripts':['better-sqlite3 node-gyp rebuild --release -j1']}


def smoke(output: Path,state: Path) -> None:
    from .lord_smoke import Realm
    with Realm(output,state) as realm:
        realm.enter('a'*32,'SmokeAlpha')
        realm.fight()
        first = realm.stats()
        realm.quit()
        realm.enter('a'*32,'SmokeAlpha')
        if realm.stats()!=first:
            raise InstallError('LORD committed stats did not persist')
        realm.quit()


def recipe() -> Recipe:
    identity = digest(Path(lord_hook.__file__))
    return Recipe('lord','1',PROFILE,INPUTS,('lord-tree.json','LICENSE','build.log','HF-LORD-HOOK.py'),
        build,smoke,validated=False,dependency_identity='npm-lock='+LOCK_SHA256+';hook='+identity,
        toolchain=toolchain)
