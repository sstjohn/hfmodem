# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Adapt operator source exports and npm's content cache to pinned inputs."""
import base64
from dataclasses import replace
import os
from pathlib import Path
import tarfile

from ..install import InstallError, digest
from .lord import REVISION, SOURCE_SHA256, _safe, recipe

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


def prepare(source: Path, npm_cache: Path, stage: Path):
    """No package execution or acquisition; Installer rehashes every staged input."""
    definition = recipe()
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
        algorithm, _, integrity = item.revision.partition('-')
        if algorithm != 'sha512':
            raise InstallError('unsupported LORD cache integrity')
        key = base64.b64decode(integrity, validate=True).hex()
        if len(key) != 128:
            raise InstallError('invalid LORD cache integrity')
        path = npm_cache/'_cacache/content-v2/sha512'/key[:2]/key[2:4]/key[4:]
        _safe(path)
        if not path.is_file():
            raise InstallError('offline npm cache is missing '+item.name)
        supplied[item.name] = path
    return definition, supplied
