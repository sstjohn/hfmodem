# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The BBS export's directory on Windows, which has no `dir_fd` and no O_NOFOLLOW.

The root is held open without sharing DELETE, so neither it nor a directory above
it can be renamed or replaced while it is exported: its path stays its identity.
Every open is of the entry itself, never of what a reparse point names, and the
`\\\\?\\` form keeps a name like COM1 a file name.
"""
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
import stat

from hfmodem.core import winclaim

_READ, _READ_ATTRIBUTES, _LIST = 0x80000000, 0x80, 0x1
_READ_WRITE, _DELETE = 0x3, 0x4
_BACKUP_SEMANTICS = 0x02000000
_DISK = 1
#: A name Explorer does not show is not one its owner knows they are offering.
_EXCLUDED = (stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM)


def excluded(info):
    return bool(info.st_file_attributes & _EXCLUDED)


def _open(path, access, share):
    handle = winclaim.open_handle(path, access, share, flags=_BACKUP_SEMANTICS)
    if winclaim._api().GetFileType(handle) != _DISK:
        winclaim.close_handle(handle)
        raise OSError(f'{path} is not on a disk')
    fd = winclaim._crt(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    winclaim.forget(fd)
    return fd


def _stat(path):
    fd = _open(path, _READ_ATTRIBUTES, _READ_WRITE | _DELETE)
    try:
        return os.fstat(fd)
    finally:
        os.close(fd)


def open_root(path):
    fd = _open(path, _LIST | _READ_ATTRIBUTES, _READ_WRITE)
    info = os.fstat(fd)
    if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        os.close(fd)
        raise NotADirectoryError(f'{path} is not a plain directory')
    return fd


def stat_root(path):
    info = _stat(path)
    if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(f'{path} is a link')
    return info


def _path(root):
    final = ctypes.WinDLL('kernel32', use_last_error=True).GetFinalPathNameByHandleW
    final.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    final.restype = wintypes.DWORD
    name = ctypes.create_unicode_buffer(32768)
    if not 0 < final(winclaim.handle(root), name, len(name), 0) < len(name):
        raise ctypes.WinError(ctypes.get_last_error())
    return name.value


@dataclass(frozen=True)
class _Item:
    name: str
    path: str

    def stat(self, *, follow_symlinks):
        """What a directory entry itself reports leaves out its file id and links."""
        assert not follow_symlinks
        return _stat(self.path)


class scan:
    def __init__(self, root):
        self._scan = os.scandir(_path(root))

    def __enter__(self):
        return (_Item(item.name, item.path) for item in self._scan)

    def __exit__(self, *exc):
        self._scan.close()


def open_file(root, name):
    return _open(os.path.join(_path(root), name), _READ, _READ_WRITE | _DELETE)
