# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One-hop Reticulum packets, paths and link handshake."""
from dataclasses import dataclass, field
from secrets import token_bytes

from cryptography.hazmat.primitives.asymmetric import x25519, ed25519

from .crypto import decrypt, derive, digest, exchange, short, token, valid, verify, work

DELIVERY = 'lxmf.delivery'
NODE = 'lxmf.propagation'
SIGNAL = b'\x20\x01\xf4'
EXT = b'\xc1\x00'
LINK_COST = 3.25


def name_hash(name):
    return digest(name.encode())[:10]


def destination(name, public=b''):
    return short(name_hash(name) + (short(public) if public else b''))


PATH = destination('rnstransport.path.request')
OPEN = destination('hfmodem.lxmf.open')
PLAIN = destination('hfmodem.lxmf.plain')


@dataclass(frozen=True, repr=False)
class Packet:
    flags: int
    dest: bytes
    data: bytes
    context: int = 0
    hops: int = 0
    transport: bytes = b''

    @property
    def kind(self):
        return self.flags & 15

    @property
    def body(self):
        return self.dest + bytes([self.context]) + self.data

    @property
    def hash(self):
        return digest(bytes([self.kind]) + self.body)

    @property
    def raw(self):
        raw = bytes([self.flags, self.hops]) + self.transport + self.body
        if len(self.dest) != 16 or not self.data or len(raw) > 500:
            raise ValueError('invalid packet size')
        return raw

    @classmethod
    def parse(cls, raw, transport=None):
        if not 20 <= len(raw) <= 500 or raw[0] & 128 or raw[1] >= 128:
            raise ValueError('invalid packet')
        offset = 18 if raw[0] & 64 else 2
        if len(raw) < offset+18 or (offset == 18 and raw[2:18] != transport):
            raise ValueError('wrong transport')
        if raw[0] & 12 in (4, 8) and raw[1]:
            raise ValueError('local packet only')
        return cls(raw[0], raw[offset:offset+16], raw[offset+17:], raw[offset+16], raw[1], raw[2:offset])

    def proof(self, signer, explicit=False):
        return Packet(3, self.hash[:16], (self.hash if explicit else b'') + signer.sign(self.hash))

    def check(self, proof, public):
        if (proof.kind != 3 or proof.context or proof.dest != self.hash[:16]
                or proof.data[:-64] not in (b'', self.hash)):
            raise ValueError('wrong proof')
        verify(public[32:], proof.data[-64:], self.hash)


def disclosure(entries):
    if not 1 <= len(entries) <= 12 or any(len(aes) != 32 for _, aes in entries):
        raise ValueError('invalid disclosure')
    return Packet(8, OPEN, b''.join(ref[:4]+aes for ref, aes in entries))


def material(public, name):
    return destination(name, public) + public + name_hash(name)


def announce(identity, name, stamp, app, now, *, random=None, ratchet=b'', cost=LINK_COST, answer=False):
    head = material(identity.public, name) + (random or token_bytes(5)) + int(now).to_bytes(5, 'big') + ratchet
    tail = app + EXT + stamp + round(cost*256).to_bytes(2, 'little')
    return Packet(33 if ratchet else 1, head[:16], head[16:] + identity.ed.sign(head+tail) + tail,
                  11 if answer else 0)


@dataclass(frozen=True)
class Peer:
    public: bytes = field(repr=False)
    name: str
    time: int
    ratchet: bytes = field(repr=False)
    cost: float
    app: bytes

    @classmethod
    def read(cls, packet, minimum=23.5):
        data = packet.data
        start = 116 if packet.flags & 32 else 84
        if (packet.kind != 1 or packet.context not in (0, 11) or len(data) < start+82
                or data[-18:-16] != EXT):
            raise ValueError('invalid announce')
        public = data[:64]
        name = next((n for n in (DELIVERY, NODE) if name_hash(n) == data[64:74]), None)
        if not name or destination(name, public) != packet.dest:
            raise ValueError('unknown destination')
        verify(public[32:], data[start:start+64], packet.dest + data[:start] + data[start+64:])
        if not valid(packet.dest + data[:74], data[-16:-2], minimum):
            raise ValueError('insufficient announce stamp')
        return cls(public, name, int.from_bytes(data[79:84], 'big'), data[84:start],
                   (data[-1] & 127) + data[-2]/256, data[start+64:-18])


def path_request(wanted, requester, *, tag=None, stamp=None):
    tag = tag or token_bytes(16)
    return Packet(8, PATH, wanted + requester + tag + EXT + (stamp or work(wanted+tag, 15.8, 14)))


def wanted_path(packet):
    data = packet.data
    if (packet.kind != 8 or packet.dest != PATH or packet.context or len(data) != 64
            or data[48:50] != EXT or not valid(data[:16]+data[32:48], data[50:], 15.8)):
        raise ValueError('invalid path request')
    return data[:16], data[32:48]


def link_id(request):
    if request.kind != 2 or request.context or len(request.data) != 67 or request.data[-3:] != SIGNAL:
        raise ValueError('unsupported link')
    return short(b'\x02' + request.body[:-3])


class Link:
    def __init__(self, request, private, signer, remote, caller):
        self.request = request
        self.id = link_id(request)
        self._private = private
        self._signer = signer
        self.remote = remote
        self.caller = caller
        self._key = None

    @classmethod
    def call(cls, dest, public, cost=12.5, *, signer=None, private=None):
        if not 0 <= cost <= 16:
            raise ValueError('link work exceeds local limit')
        signer = signer or ed25519.Ed25519PrivateKey.generate()
        ed = signer.public_key().public_bytes_raw()
        while True:
            private = private or x25519.X25519PrivateKey.generate()
            x = private.public_key().public_bytes_raw()
            if valid(dest+ed, x, cost):
                return cls(Packet(2, dest, x+ed+SIGNAL), private, signer, public[32:], True)
            private = None

    @classmethod
    def answer(cls, request, identity, cost=LINK_COST, *, private=None):
        x, ed = request.data[:32], request.data[32:64]
        if not valid(request.dest+ed, x, cost):
            raise ValueError('insufficient link stamp')
        private = private or x25519.X25519PrivateKey.generate()
        link = cls(request, private, identity.ed, ed, False)
        link._key = derive(exchange(private, x), link.id)
        own = private.public_key().public_bytes_raw()
        sig = identity.ed.sign(link.id + own + identity.public[32:] + SIGNAL)
        return link, Packet(15, link.id, sig + own + SIGNAL, 255)

    def establish(self, proof):
        data = proof.data
        if (not self.caller or proof.kind != 15 or proof.dest != self.id or proof.context != 255
                or len(data) != 99 or data[-3:] != SIGNAL):
            raise ValueError('invalid link proof')
        verify(self.remote, data[:64], self.id + data[64:96] + self.remote + SIGNAL)
        self._key = derive(exchange(self._private, data[64:96]), self.id)

    @property
    def ready(self):
        return self._key is not None

    def encrypt(self, data, iv=None):
        return token(self._key, data, iv)

    def decrypt(self, data):
        return decrypt(self._key, data)

    def send(self, context, data, iv=None):
        if len(data) > 431:
            raise ValueError('use a resource')
        return Packet(12, self.id, self.encrypt(data, iv), context)

    def identify(self, identity, iv=None):
        return self.send(251, identity.public + identity.ed.sign(self.id + identity.public), iv)

    def identified(self, data):
        if len(data) != 128 or self.caller:
            raise ValueError('invalid identify')
        verify(data[32:64], data[64:], self.id+data[:64])
        return data[:64]

    def keepalive(self):
        return Packet(12, self.id, b'\xff' if self.caller else b'\xfe', 250)

    def proof(self, packet):
        return Packet(15, self.id, packet.hash + self._signer.sign(packet.hash))

    def check(self, packet, proof):
        if proof.kind != 15 or proof.dest != self.id or proof.context or proof.data[:-64] != packet.hash:
            raise ValueError('wrong link proof')
        verify(self.remote, proof.data[-64:], packet.hash)

    def disclose(self):
        return disclosure([(self.id, self._key[32:])])
