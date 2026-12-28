# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-1 identity: credentials, session statements and the post offices trusted.

Ed25519 comes from the optional `cryptography` package, installed with
`pip install hfmodem[operator]`.
"""
from dataclasses import dataclass, field
import hashlib
import re

from hfmodem.core import cbor
from .errors import Code, RadioPostError
from .wire import blob, text, uint

CREDENTIAL_CONTEXT = b'RadioPost-credential-v1'
SESSION_CONTEXT = b'RadioPost-session-v1'
APPLY_CONTEXT = b'RadioPost-api-apply-v1'
SEND, RECEIVE, ROLE, GATEWAY = 1, 2, 4, 8
CLOCK_WINDOW_S = 600
REPLAY_S = 2 * CLOCK_WINDOW_S
_ED25519 = -19
_CALLSIGN = re.compile(r'(?:[A-Z0-9]{1,10}/)?[A-Z0-9]{1,10}(?:/[A-Z0-9]{1,10})?(?:-(?:[0-9]|1[0-5]))?')
_LOWER = {upper: upper + 32 for upper in range(ord('A'), ord('Z') + 1)}


def callsign(written):
    call = written.upper()
    if len(call) > 20 or not _CALLSIGN.fullmatch(call):
        raise ValueError(f'{written!r} is not a callsign.')
    return call


def station_call(dialled):
    """The call a session names for a station: RP-0 §6.1 has no letter SSIDs, so one is left off."""
    return callsign(re.sub(r'-[A-Za-z]$', '', dialled))


def base_call(call):
    """The licensee's own callsign within a portable or SSID form (RP-0 §6.1)."""
    parts = call.upper().partition('-')[0].split('/')
    if len(parts) == 3:
        return parts[1]
    return max(reversed(parts), key=len)


def lowercase(address):
    """An address as RP-0 §6.2 writes it: ASCII capitals folded, nothing else."""
    return address.translate(_LOWER)


def same_address(one, other):
    return lowercase(one) == lowercase(other)


def _ed25519():
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError:
        raise RuntimeError('RadioPost signs with Ed25519: install hfmodem[operator].') from None
    return ed25519


class DeviceKey:
    """An Ed25519 key made here from its 32-byte seed."""

    def __init__(self, seed):
        self._key = _ed25519().Ed25519PrivateKey.from_private_bytes(seed)
        self.public = self._key.public_key().public_bytes_raw()

    def sign(self, data):
        return self._key.sign(data)

    def sign_statement(self, statement):
        return self.sign(SESSION_CONTEXT + b'\0' + statement)

    def sign_application(self, address, operator, office):
        """RP-5 §6.7: `office` is the base URL the application goes to."""
        return self.sign(APPLY_CONTEXT + b'\0' + f'{address}\n{operator}\n{office}'.encode())


def verifies(public, signature, data):
    from cryptography.exceptions import InvalidSignature
    try:
        _ed25519().Ed25519PublicKey.from_public_bytes(public).verify(signature, data)
    except (InvalidSignature, ValueError):
        return False
    return True


def key_id(public):
    return hashlib.sha256(public).digest()[:4]


def _sig_structure(protected, payload):
    return cbor.encode(['Signature1', protected, CREDENTIAL_CONTEXT, payload])


_BODY = dict(v=(1, uint), serial=(2, uint), address=(3, text), operator=(4, text),
             device=(5, blob(32)), issued=(6, uint), expires=(7, uint), flags=(9, uint))


@dataclass(frozen=True)
class Credential:
    raw: bytes = field(repr=False)
    kid: bytes
    serial: int
    address: str
    operator: str
    device: bytes = field(repr=False)
    issued: int
    expires: int
    flags: int
    signed: bytes = field(repr=False)
    signature: bytes = field(repr=False)

    @classmethod
    def parse(cls, raw):
        def refuse(why):
            return RadioPostError(Code.CREDENTIAL_INVALID, why)
        try:
            parts = cbor.decode_canonical(raw)
            if type(parts) is not list or len(parts) != 4 or parts[1] != {}:
                raise refuse('not an untagged COSE_Sign1')
            protected, _, payload, signature = parts
            if not all(type(part) is bytes for part in (protected, payload, signature)) or len(signature) != 64:
                raise refuse('not an untagged COSE_Sign1')
            header, body = cbor.decode_canonical(protected), cbor.decode_canonical(payload)
        except ValueError as error:
            raise error if isinstance(error, RadioPostError) else refuse(str(error)) from None
        if (type(header) is not dict or header.keys() != {1, 4} or header[1] != _ED25519
                or not blob(4)(header[4])):
            raise refuse('unknown algorithm or header')
        if type(body) is not dict or not all(check(body.get(key)) for key, check in _BODY.values()):
            raise refuse('a body key is missing or of the wrong type')
        if body[1] != 1:
            raise refuse(f'credential format {body[1]}')
        return cls(bytes(raw), header[4], signed=_sig_structure(protected, payload), signature=signature,
                   **{name: body[key] for name, (key, _) in _BODY.items() if name != 'v'})

    @property
    def hash(self):
        return hashlib.sha256(self.raw).digest()[:8]

    @property
    def domain(self):
        return lowercase(self.address.rpartition('@')[2])


def issue(office_key, *, serial, address, operator, device, issued, expires, flags=SEND | RECEIVE):
    """A credential signed by a post office's key."""
    protected = cbor.encode({1: _ED25519, 4: key_id(office_key.public)})
    body = dict(v=1, serial=serial, address=address, operator=operator, device=device,
                issued=issued, expires=expires, flags=flags)
    payload = cbor.encode({key: body[name] for name, (key, _) in _BODY.items()})
    return cbor.encode([protected, {}, payload, office_key.sign(_sig_structure(protected, payload))])


@dataclass(frozen=True)
class OfficeKey:
    """A post office's public key; one typed in or read from DNS has no period."""
    public: bytes
    not_before: int | None = None
    not_after: int | None = None

    def valid_at(self, when):
        return ((self.not_before is None or when >= self.not_before)
                and (self.not_after is None or when < self.not_after))


@dataclass
class PostOffices:
    """The post offices this station's operator trusts: `keys[domain][kid]`."""
    keys: dict = field(default_factory=dict)
    revoked_serials: dict = field(default_factory=dict)
    revoked_kids: dict = field(default_factory=dict)

    def trust(self, domain, key):
        self.keys.setdefault(lowercase(domain), {})[key_id(key.public)] = key

    def verify(self, raw, now, need=0):
        """The credential, checked in RP-1 §5's order for the rights in `need`."""
        credential = Credential.parse(raw)
        domain = credential.domain
        if domain not in self.keys:
            raise RadioPostError(Code.UNKNOWN_POST_OFFICE, domain)
        key = self.keys[domain].get(credential.kid)
        if key is None or not key.valid_at(credential.issued) or not verifies(
                key.public, credential.signature, credential.signed):
            raise RadioPostError(Code.CREDENTIAL_INVALID, f'not signed by a current key of {domain}')
        if now >= credential.expires:
            raise RadioPostError(Code.CREDENTIAL_EXPIRED)
        if now < credential.issued - CLOCK_WINDOW_S:
            raise RadioPostError(Code.CREDENTIAL_INVALID, 'issued in the future')
        if (credential.serial in self.revoked_serials.get(domain, ())
                or credential.kid in self.revoked_kids.get(domain, ())):
            raise RadioPostError(Code.CREDENTIAL_REVOKED)
        if need & ~credential.flags:
            raise RadioPostError(Code.NOT_AUTHORIZED, 'the credential lacks a right this needs')
        return credential


def statement(address, operator, gateway, messages, *, time=None, nonce=None, challenge=None):
    """A session statement: time form with `time` and `nonce`, else challenge form."""
    fields = {1: address, 2: operator, 3: gateway, 6: list(messages)}
    fields |= {4: time, 5: nonce} if challenge is None else {7: challenge}
    return cbor.encode(fields)


def check_statement(signed, signature, credential, callsign, *, exact=False):
    """RP-1 §6.3 steps 2 to 4: whose statement it is, for whom, and its signature.

    `exact` is a gateway's rule for its own callsign; a client answers to any
    form of its callsign.
    """
    fields = cbor.decode_canonical(signed)
    address, operator, gateway = fields[1], fields[2], fields[3]
    if not same_address(address, credential.address):
        raise RadioPostError(Code.NOT_AUTHORIZED, 'the address is not the credential\'s')
    if base_call(operator) != base_call(credential.operator):
        raise RadioPostError(Code.NOT_AUTHORIZED, 'the operator is not the credential\'s')
    named = gateway.upper() == callsign.upper() if exact else base_call(gateway) == base_call(callsign)
    if not named:
        raise RadioPostError(Code.NOT_AUTHORIZED, f'the statement names {gateway}')
    if not verifies(credential.device, signature, SESSION_CONTEXT + b'\0' + signed):
        raise RadioPostError(Code.SIGNATURE_INVALID)


def check_time(time, address, nonce, now, nonces):
    """RP-1 §6.3 step 5; `nonces` is the station's store."""
    if abs(now - time) > CLOCK_WINDOW_S or not nonces.fresh(address, nonce, now):
        raise RadioPostError(Code.TIME_SKEW)
