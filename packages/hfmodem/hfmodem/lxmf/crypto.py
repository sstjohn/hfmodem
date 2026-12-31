# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Reticulum identities, tokens and work stamps."""
from decimal import Decimal, localcontext
from functools import lru_cache
from hashlib import sha256
import hmac
from secrets import token_bytes

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, padding
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


def digest(data):
    return sha256(data).digest()


def short(data):
    return digest(data)[:16]


def derive(shared, salt, length=64):
    return HKDF(hashes.SHA256(), length, salt, b'').derive(shared)


def exchange(private, public):
    return private.exchange(x25519.X25519PublicKey.from_public_bytes(public))


def verify(public, signature, data):
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(public).verify(signature, data)
    except InvalidSignature:
        raise ValueError('invalid signature') from None


def token(key, data, iv=None):
    iv = iv if iv is not None else token_bytes(16)
    pad = padding.PKCS7(128).padder()
    enc = Cipher(algorithms.AES256(key[32:]), modes.CBC(iv)).encryptor()
    body = iv + enc.update(pad.update(data) + pad.finalize()) + enc.finalize()
    return body + hmac.digest(key[:32], body, 'sha256')


def listen(aes, body):
    """Monitor only. No authentication is possible here."""
    if len(body) < 64 or len(body) % 16:
        raise ValueError('invalid token size')
    dec = Cipher(algorithms.AES256(aes), modes.CBC(body[:16])).decryptor()
    pad = padding.PKCS7(128).unpadder()
    return pad.update(dec.update(body[16:-32]) + dec.finalize()) + pad.finalize()


def decrypt(key, body):
    if len(key) != 64 or not hmac.compare_digest(hmac.digest(key[:32], body[:-32], 'sha256'), body[-32:]):
        raise ValueError('invalid token')
    return listen(key[32:], body)


def seal(public, data, ratchet=None, *, ephemeral=None, iv=None):
    private = ephemeral or x25519.X25519PrivateKey.generate()
    key = derive(exchange(private, ratchet or public[:32]), short(public))
    return private.public_key().public_bytes_raw() + token(key, data, iv), key[32:]


class Identity:
    def __init__(self, seed=None):
        seed = token_bytes(64) if seed is None else seed
        self.x = x25519.X25519PrivateKey.from_private_bytes(seed[:32])
        self.ed = ed25519.Ed25519PrivateKey.from_private_bytes(seed[32:])
        self.public = self.x.public_key().public_bytes_raw() + self.ed.public_key().public_bytes_raw()
        self.hash = short(self.public)

    def open(self, body, ratchets=()):
        for private in (*ratchets, self.x):
            try:
                key = derive(exchange(private, body[:32]), self.hash)
                return decrypt(key, body[32:]), key[32:]
            except ValueError:
                continue
        raise ValueError('cannot open packet')


@lru_cache(256)
def target(cost):
    if not 0 <= cost <= 256:
        raise ValueError('invalid work cost')
    i, f = divmod(65536 - int(256 * cost + .5), 256)
    with localcontext() as ctx:
        ctx.prec = 60
        return (int(Decimal(2) ** (33 + Decimal(f)/256)) << i) >> 33


def valid(material, stamp, cost):
    return int.from_bytes(digest(material + stamp), 'big') <= target(cost)


def work(material, cost, size=32):
    if not 0 <= cost <= 31.5:
        raise ValueError('stamp exceeds local work limit')
    limit = target(cost)
    prefix = sha256(material)
    nonce = int.from_bytes(token_bytes(size-1), 'big')
    while True:
        stamp = nonce.to_bytes(size, 'big')
        attempt = prefix.copy()
        attempt.update(stamp)
        if int.from_bytes(attempt.digest(), 'big') <= limit:
            return stamp
        nonce += 1


class Access:
    """Optional interface access codes for closed networks."""

    def __init__(self, name, passphrase, size=16):
        if not 1 <= size <= 64 or not (name or passphrase):
            raise ValueError('invalid access code settings')
        self.size = size
        salt = bytes.fromhex('adf54d882c9a9b80771eb4995d702d4a3e733391b2a0f53f416d9f907e55cff8')
        self._key = derive(digest(b''.join(digest(s.encode()) for s in (name, passphrase) if s)), salt)
        self._sign = ed25519.Ed25519PrivateKey.from_private_bytes(self._key[32:]).sign

    def _mask(self, data, code):
        mask = derive(code, self._key, len(data))
        return bytes(x ^ y if i < 2 or i >= 2+self.size else x for i, (x, y) in enumerate(zip(data, mask)))

    def wrap(self, raw):
        code = self._sign(raw)[-self.size:]
        body = self._mask(raw[:2]+code+raw[2:], code)
        return bytes([body[0] | 128])+body[1:]

    def unwrap(self, raw):
        if not raw or not raw[0] & 128:
            raise ValueError('missing access code')
        code = raw[2:2+self.size]
        body = self._mask(raw, code)
        clear = bytes([body[0] & 127])+body[1:2]+body[2+self.size:]
        if not hmac.compare_digest(code, self._sign(clear)[-self.size:]):
            raise ValueError('invalid access code')
        return clear
