# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Adapt operator source exports and npm's content cache to pinned inputs."""
import base64
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tarfile

from ..install import InstallError, digest, safe_extract
from .lord import REVISION, SOURCE_SHA256, LOCK_SHA256, _safe, recipe

# USTAR, sorted paths, uid/gid/mtime zero, directories/executables 0755,
# other files 0644. Derived from the authenticated codeload archive, not a build.
SOURCE_TREE_SHA256 = '2b4a0237f8f514eaa1086ca36eab7425acb38d06ad2dbeff2a3a698c60aecfc0'


def canonical_source(source: Path, target: Path) -> None:
    _safe(source)
    paths = [source]
    for directory, dirs, files in os.walk(source, followlinks=False):
        if Path(directory) == source:
            dirs[:] = [name for name in dirs if name != 'node_modules']
        paths.extend(Path(directory)/name for name in (*dirs, *files))
        if len(paths) > 10000:
            raise InstallError('LORD source entry bound')
    size = 0
    prefix = 'LORD.ts-'+REVISION
    with tarfile.open(target, 'w', format=tarfile.USTAR_FORMAT) as archive:
        for path in sorted(paths, key=lambda path: path.relative_to(source).as_posix()):
            _safe(path)
            if not (path.is_dir() or path.is_file()):
                raise InstallError('LORD source contains a special file')
            relative = path.relative_to(source).as_posix()
            entry = tarfile.TarInfo(prefix if relative == '.' else prefix+'/'+relative)
            entry.mode = 0o755 if path.is_dir() or path.stat().st_mode & 0o111 else 0o644
            if path.is_dir():
                entry.type = tarfile.DIRTYPE
                archive.addfile(entry)
            else:
                entry.size = path.stat().st_size
                size += entry.size
                if size > 67108864:
                    raise InstallError('LORD source byte bound')
                with path.open('rb') as handle:
                    archive.addfile(entry, handle)
    if digest(target) != SOURCE_TREE_SHA256:
        raise InstallError('LORD source tree does not match pinned source export')


def record_linux_esbuild(source: Path, npm_cache: Path, stage: Path):
    """Print-only candidate from authenticated source/lock/cache, never accept it."""
    _safe(source)
    if source.is_dir():
        archive = stage/'canonical.tar'
        canonical_source(source, archive)
    else:
        if digest(source) != SOURCE_SHA256:
            raise InstallError('LORD source archive identity changed')
        archive = source
    safe_extract(archive, stage/'source')
    lock = stage/'source'/('LORD.ts-'+REVISION)/'package-lock.json'
    if digest(lock) != LOCK_SHA256:
        raise InstallError('LORD npm lock drift')
    key = 'node_modules/@esbuild/linux-x64'
    item = json.loads(lock.read_text())['packages'][key]
    integrity = item['integrity']
    data = cache_blob(npm_cache, integrity).read_bytes()
    if 'sha512-'+base64.b64encode(hashlib.sha512(data).digest()).decode() != integrity:
        raise InstallError('LORD dependency integrity mismatch')
    return key, item['resolved'], hashlib.sha256(data).hexdigest(), integrity, 'MIT'


def cache_blob(npm_cache, integrity):
    algorithm, _, encoded = integrity.partition('-')
    if algorithm != 'sha512':
        raise InstallError('unsupported LORD cache integrity')
    key = base64.b64decode(encoded, validate=True).hex()
    if len(key) != 128:
        raise InstallError('invalid LORD cache integrity')
    path = npm_cache/'_cacache/content-v2/sha512'/key[:2]/key[2:4]/key[4:]
    _safe(path)
    if not path.is_file():
        raise InstallError('offline npm cache is missing '+integrity)
    return path


def prepare(source: Path, npm_cache: Path, stage: Path, *, node=None, node_version=None):
    """No package execution or acquisition; Installer rehashes every staged input."""
    definition = recipe() if node is None else recipe(node=node, node_version=node_version)
    _safe(source)
    if source.is_dir():
        archive = stage/'lord-source.tar'
        canonical_source(source, archive)
        original = definition.inputs[0]
        canonical = replace(original, sha256=SOURCE_TREE_SHA256,
            revision=REVISION+';canonical-ustar-v1;archive-sha256='+SOURCE_SHA256)
        definition = replace(definition, inputs=(canonical, *definition.inputs[1:]))
        source = archive
    supplied = {'lord-source': source}
    for item in definition.inputs[1:]:
        supplied[item.name] = cache_blob(npm_cache, item.revision)
    return definition, supplied
