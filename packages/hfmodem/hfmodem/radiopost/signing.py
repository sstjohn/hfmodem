# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Personal signatures on RadioPost mail, independent of RP-1 credentials."""
import base64
import hashlib
import os
import secrets
import stat
import tempfile
import time

from hfmodem.core import cbor
from .identity import DeviceKey, lowercase, verifies
from .message import Message

SIGNATURE = 0
CONTEXT = b'RadioPost-mail-v1\0'
VERSION = b'\x01'
MISMATCH = ('Warning! The signature does not match. This message changed or was not written '
            'by the holder of that key.')


def key_text(public):
    return 'rp1-' + base64.urlsafe_b64encode(public).decode().rstrip('=')


def parse_key(written):
    try:
        public = base64.urlsafe_b64decode(written[4:] + '=')
    except ValueError:
        public = b''
    if len(public) != 32 or key_text(public) != written:
        raise ValueError('Expected the public key starting with rp1- from hfmodem rp sign.')
    return public


def fingerprint(public):
    return hashlib.sha256(public).digest()[:12].hex(' ', 2)


def added_on(stamp):
    return time.strftime('%Y-%m-%d', time.gmtime(stamp))


def new_key(path):
    """A new key at `path`. A key already there is kept beside it under the time it was replaced."""
    path.parent.mkdir(mode=0o700, exist_ok=True)
    seed = secrets.token_bytes(32)
    key = DeviceKey(seed)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        stream.write(seed)
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        if path.exists():
            stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
            os.link(path, path.with_name(f'{path.stem}-{stamp}{path.suffix}'))
        os.replace(stream.name, path)
    return key


def personal_key(path):
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'The signing key must be a regular file at {path}.')
        if os.name == 'posix' and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError(f'Only the owner may read the signing key. Check ownership and chmod 600 {path}.')
        seed = stream.read(33)
    if len(seed) != 32:
        raise ValueError(f'Invalid signing key. Restore {path} or run hfmodem rp sign --new.')
    return DeviceKey(seed)


def sign(message, key):
    if SIGNATURE in message.fields:
        raise ValueError('This message already has a signature field.')
    fields = message.fields.copy()
    fields[SIGNATURE] = VERSION + key.public + key.sign(CONTEXT + cbor.encode(fields))
    return Message.from_fields(fields)


def status(message, contacts):
    """contacts maps (address, full public key) to the time it was added."""
    address = lowercase(message.sender)
    if SIGNATURE not in message.fields:
        if any(sender == address for sender, _ in contacts):
            return 'Warning! Not signed, although you have a key for this address.'
        return ''
    fields = message.fields.copy()
    value = fields.pop(SIGNATURE)
    if type(value) is not bytes or len(value) != 97 or value[:1] != VERSION:
        return MISMATCH
    public = value[1:33]
    if not verifies(public, value[33:], CONTEXT + cbor.encode(fields)):
        return MISMATCH
    if (address, public) in contacts:
        date = added_on(contacts[address, public])
        return f'Signed by {address} with a key you added on {date}.'
    if any(key == public for _, key in contacts):
        return f'Warning! You added this key for a different address. Fingerprint {fingerprint(public)}.'
    return f'Warning! Signed with a key you have not added. Fingerprint {fingerprint(public)}.'
