# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Operator-owned authorized_keys for the single OpenSSH login account."""
import base64
from dataclasses import dataclass
import os
import re
import secrets
import sys
import tempfile

from .config import normalize_address
from .store import OwnerLock


def identity(value, station):
    if not isinstance(value, str) or not value.isascii() or value.strip() != value:
        raise ValueError('invalid key identity')
    if station:
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}', value) or value.lower() in ('ssh', 'local'):
            raise ValueError('invalid station entrance')
        return value
    call = normalize_address(value, protocol_ssid=False)
    if not re.search('[A-Z]', call) or not re.search('[0-9]', call.split('-')[0]):
        raise ValueError('a callsign must have letters and digits')
    return call


def public_key(data):
    match = re.fullmatch(rb'ssh-ed25519 ([a-zA-Z0-9+/]{68})(?: [ -~]{1,256})?\r?\n?', data)
    if match:
        blob = base64.b64decode(match[1], validate=True)
        if blob.startswith(b'\0\0\0\x0bssh-ed25519\0\0\0\x20') and any(blob[19:]):
            return match[1].decode('ascii')
    raise ValueError('supply one OpenSSH Ed25519 public key without options')


@dataclass(frozen=True)
class Key:
    role: str
    name: str
    token: str
    public: str

    def line(self, config):
        for path in (sys.executable, str(config.address)):
            if not re.fullmatch(r'/[a-zA-Z0-9_./+-]+', path):
                raise ValueError('use simple absolute paths for Python and the BBS socket')
        command = (f'exec /usr/bin/env -i PATH=/usr/bin:/bin {sys.executable} -I -m hfmodem.bbs.keys '
                   f'{config.address} {self.role} {self.name} {self.token}')
        return f'restrict,pty,command="{command}" ssh-ed25519 {self.public}\n'


def read_keys(config):
    path = config.state_root / 'authorized_keys'
    try:
        lines = path.read_text(encoding='ascii').splitlines()
    except FileNotFoundError:
        return {}
    keys = {}
    for line in lines:
        match = re.fullmatch(r'restrict,pty,command="[^"]+ (person|station) (\S+) ([0-9a-f]{48})" ssh-ed25519 (\S+)', line)
        if not match:
            raise ValueError('unexpected line in BBS authorized_keys')
        key = Key(*match.groups())
        identity(key.name, key.role == 'station')
        public_key(f'ssh-ed25519 {key.public}'.encode())
        if key.line(config) != line + '\n' or key.token in keys:
            raise ValueError('BBS key command or path does not match')
        keys[key.token] = key
    return keys


def manage(config, args):
    if not config.ssh_user:
        raise ValueError('set ssh_user and socket in the board configuration')
    root = config.state_root
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with OwnerLock(root / 'keys.lock'):
        keys = read_keys(config)
        if args.action == 'list':
            for key in keys.values():
                print(key.role, key.name, key.token[:12])
            return
        if args.action == 'add':
            name = identity(args.name, args.station)
            with open(args.file, 'rb') as source:
                public = public_key(source.read(512))
            if any(k.public == public for k in keys.values()):
                raise ValueError('key is already approved')
            key = Key('station' if args.station else 'person', name, secrets.token_hex(24), public)
            keys[key.token] = key
        else:
            matches = [k for k in keys.values() if k.token[:12] == args.id]
            if len(matches) != 1:
                raise ValueError('use the key ID shown by list')
            key, = matches
            del keys[key.token]
        data = ''.join(k.line(config) for k in keys.values())
        with tempfile.NamedTemporaryFile(dir=root, mode='w', delete=False, encoding='ascii') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(out.name, root / 'authorized_keys')
        print(key.role, key.name, key.token[:12])


if __name__ == '__main__':
    from .client import login
    sys.exit(login(*sys.argv[1:]))
