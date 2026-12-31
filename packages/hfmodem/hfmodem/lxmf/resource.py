# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Single-segment resources. Part names determine both order and retransmission."""
import bz2
from secrets import token_bytes

from .codec import pack, unpack
from .crypto import digest
from .wire import Packet

PART = 464
MAX_PARTS = 74
MAX_DATA = (1 << 20) - 1


def chunks(data, width):
    return [data[i:i+width] for i in range(0, len(data), width)]


def receipt(raw, resource_hash):
    return resource_hash + digest(raw+resource_hash)


class Outgoing:
    def __init__(self, link, raw, compress=True, flag=0, query=None, *, prefix=None, salt=None, iv=None):
        if len(raw) > MAX_DATA:
            raise ValueError('resource needs multiple segments')
        data = bz2.compress(raw) if compress else raw
        if len(data) < len(raw):
            flag |= 2
        else:
            data = raw
        stream = link.encrypt((prefix or token_bytes(4))+data, iv)
        parts = chunks(stream, PART)
        if len(parts) > MAX_PARTS:
            raise ValueError('resource exceeds 74 parts')
        while True:
            salt = salt or token_bytes(4)
            self.parts = {digest(p+salt)[:4]: p for p in parts}
            if len(self.parts) == len(parts):
                break
            salt = None
        self.hash = digest(raw+salt)
        self.proof = receipt(raw, self.hash)
        self.names = b''.join(self.parts)
        meta = dict(t=len(stream), d=len(raw), n=len(parts), h=self.hash, r=salt, o=self.hash,
                    i=1, l=1, q=query, f=flag|1, m=self.names)
        self.offer = pack(meta)
        if len(self.offer) > 431:
            self.offer = pack(meta | {'m': b''})

    def requested(self, link, data):
        if data == b'\xfe'+self.hash:
            return [link.send(4, self.hash+pack([0, self.names]))]
        if not data.startswith(b'\0'+self.hash) or not data[33:] or len(data[33:]) % 4:
            raise ValueError('unknown resource')
        names = dict.fromkeys(chunks(data[33:], 4))
        if not names.keys() <= self.parts.keys():
            raise ValueError('unknown part')
        return [Packet(12, link.id, self.parts[k], 1) for k in names]


class Incoming:
    def __init__(self, offer):
        m = unpack(offer)
        if not isinstance(m, dict) or not all(type(m.get(k)) is int for k in 'tdnilf'):
            raise ValueError('invalid offer')
        self.hash, self.salt, self.query = m.get('h'), m.get('r'), m.get('q')
        self.size, self.length, self.count, self.flags = m['t'], m['d'], m['n'], m['f']
        if (not isinstance(self.hash, bytes) or len(self.hash) != 32 or m.get('o') != self.hash
                or not isinstance(self.salt, bytes) or len(self.salt) != 4
                or m['i'] != 1 or m['l'] != 1 or not 1 <= self.count <= MAX_PARTS
                or not PART*(self.count-1) < self.size <= PART*self.count or self.size % 16
                or not 0 <= self.length <= MAX_DATA or self.flags & ~91 or not self.flags & 1
                or self.flags & 24 == 24):
            raise ValueError('unsupported resource')
        if self.flags & 24:
            if not isinstance(self.query, bytes) or len(self.query) != 16:
                raise ValueError('missing request id')
        elif self.query is not None:
            raise ValueError('unexpected request id')
        self.parts = {}
        self.names = []
        self.waiting = set()
        if m.get('m') != b'':
            self.set_names(m.get('m'))

    def set_names(self, data):
        if not isinstance(data, bytes) or len(data) != 4*self.count:
            raise ValueError('invalid map size')
        names = chunks(data, 4)
        if len(set(names)) != self.count:
            raise ValueError('duplicate part')
        self.names = names

    def request(self, window=4):
        if not self.names:
            return b'\xfe'+self.hash
        names = [n for n in self.names if n not in self.parts][:window]
        self.waiting = set(names)
        return b'\0'+self.hash+b''.join(names)

    def accept(self, data):
        name = digest(data+self.salt)[:4]
        if name not in self.names or name in self.parts:
            return False
        expected = self.size - PART*(self.count-1) if name == self.names[-1] else PART
        if len(data) != expected:
            return False
        self.parts[name] = data
        self.waiting.discard(name)
        return True

    @property
    def complete(self):
        return len(self.parts) == self.count

    def assemble(self, decrypt):
        if not self.complete:
            raise ValueError('incomplete resource')
        raw = decrypt(b''.join(self.parts[k] for k in self.names))[4:]
        if self.flags & 2:
            decoder = bz2.BZ2Decompressor()
            try:
                raw = decoder.decompress(raw, max_length=self.length+1)
            except OSError:
                raise ValueError('invalid compression') from None
            if not decoder.eof or decoder.unused_data:
                raise ValueError('bad compressed size')
        if len(raw) != self.length or digest(raw+self.salt) != self.hash:
            raise ValueError('bad resource hash')
        return raw
