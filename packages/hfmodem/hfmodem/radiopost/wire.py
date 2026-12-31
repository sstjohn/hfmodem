# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-3 framing: a two-byte length, then a CBOR map whose key 0 is its type."""
import base64
from enum import IntEnum
from types import SimpleNamespace

from hfmodem.core import cbor
from .errors import Code, RadioPostError, malformed

#: What every station accepts, and all a peer may be sent before it states more.
MIN_PDU = 1024
MAX_PDU = 4096
SUBJECT_BYTES = 40


class Pdu(IntEnum):
    HELLO = 1
    WELCOME = 2
    AUTH = 3
    MSG = 4
    RECEIPT = 5
    REQUEST = 6
    DONE = 7
    ERROR = 8
    CREDENTIAL = 9
    NOTICE = 10
    PROOF = 11
    APPLY = 12
    APPLIED = 13


def uint(value):
    return type(value) is int and value >= 0


def text(value):
    return type(value) is str


def boolean(value):
    return type(value) is bool


def blob(size=None):
    return lambda value: type(value) is bytes and size in (None, len(value))


def array(item):
    return lambda value: type(value) is list and all(map(item, value))


def record(*items):
    return lambda value: (type(value) is list and len(value) == len(items)
                          and all(check(field) for check, field in zip(items, value)))


def caps(value):
    return (type(value) is dict and array(uint)(value.get(1, []))
            and uint(value.get(2, MIN_PDU)) and value.get(2, MIN_PDU) >= MIN_PDU
            and boolean(value.get(3, False)))


def receipt_text(raw):
    if isinstance(raw, str):
        return raw

    def part(data):
        return base64.urlsafe_b64encode(data).rstrip(b'=').decode('ascii')

    header = b'{"alg":"EdDSA","kid":"' + raw[:4].hex().encode('ascii') + b'"}'
    return '.'.join((part(header), part(raw[68:]), part(raw[4:68])))


def receipt(value):
    return text(value) or type(value) is bytes and len(value) > 68


content_id = blob(12)
code = uint
#: name: (key, check, required), by PDU type (RP-3 §5).
FIELDS = {
    Pdu.HELLO: dict(
        versions=(1, record(uint, uint), True), role=(2, uint, True), address=(3, text, True),
        operator=(4, text, True), gateway=(5, text, True), time=(6, uint, True),
        nonce=(7, blob(8), True), offers=(8, array(record(content_id, uint, uint)), True),
        cursor=(9, uint, True), auto=(10, uint, True), partials=(11, array(record(content_id, uint)), False),
        caps=(12, caps, False), credential=(13, blob(), False), credential_hash=(14, blob(8), False),
        signature=(15, blob(64), False), keys=(16, array(blob(32)), False),
        keys_held=(17, boolean, False), destination=(64, text, False), destinations=(65, array(text), False),
        routes=(66, array(record(uint, uint, uint)), False)),
    Pdu.WELCOME: dict(
        version=(1, uint, True), session=(2, blob(8), True), status=(3, uint, True),
        challenge=(4, blob(16), False), accept=(5, array(record(content_id, uint)), False),
        decline=(6, array(record(content_id, code)), False),
        waiting=(7, array(record(uint, content_id, text, text, uint, uint, uint)), False),
        more=(8, uint, False), caps=(9, caps, False), time=(10, uint, True), online=(11, boolean, True),
        cached=(12, boolean, True), credential=(13, blob(), False), signature=(15, blob(64), False), keys=(16, array(blob(32)), False),
        keys_held=(17, boolean, False), routes=(64, array(record(uint, uint, uint)), False)),
    Pdu.AUTH: dict(signature=(1, blob(64), True)),
    Pdu.MSG: dict(id=(1, content_id, True), offset=(2, uint, True), total=(3, uint, True),
                  data=(4, blob(), True), serial=(5, uint, False), placement=(6, blob(), False),
                  proof=(7, lambda value: type(value) is dict, False)),
    Pdu.RECEIPT: dict(complete=(1, array(content_id), False), partial=(2, array(record(content_id, uint)), False),
                      failed=(3, array(record(content_id, code)), False),
                      records=(4, array(content_id), False), delivered=(64, array(receipt), False),
                      refused_records=(65, array(record(content_id, code)), False),
                      routes=(66, array(record(uint, uint, uint)), False)),
    Pdu.REQUEST: dict(send=(1, array(uint), False), files=(2, array(record(uint, blob())), False),
                      more=(3, boolean, False), ids=(4, array(content_id), False)),
    Pdu.DONE: {},
    Pdu.ERROR: dict(code=(1, code, True), text=(2, text, False), id=(3, content_id, False),
                    fatal=(4, boolean, False)),
    Pdu.CREDENTIAL: dict(credential=(1, blob(), True)),
    Pdu.NOTICE: dict(text=(1, text, True)),
    Pdu.PROOF: dict(credential=(1, blob(), False), statement=(2, blob(), True), signature=(3, blob(64), True),
                    started=(4, uint, True), session=(5, blob(8), True), path=(6, array(text), True),
                    pickups=(7, array(uint), False), local=(8, array(content_id), False),
                    credential_hash=(9, blob(8), False)),
    Pdu.APPLY: dict(versions=(1, record(uint, uint), True), gateway=(2, text, True),
                    caller=(3, text, True), address=(4, text, False), operator=(5, text, False),
                    name=(6, text, False), device=(7, blob(32), False), signature=(8, blob(64), False),
                    tag=(9, blob(16), False), application=(10, blob(16), False)),
    Pdu.APPLIED: dict(status=(1, uint, True), application=(2, blob(16), True),
                      expires=(3, uint, False), credential=(4, blob(), False), text=(5, text, False),
                      keys=(6, array(blob(32)), True), api=(7, text, False), time=(8, uint, True)),
}

READY, SIGN, SEND_CREDENTIAL = range(3)


def encode(kind, **fields):
    """One framed PDU; a field given as None is left out."""
    table = FIELDS[kind]
    body = {0: int(kind)} | {table[name][0]: value for name, value in fields.items() if value is not None}
    pdu = cbor.encode(body)
    return len(pdu).to_bytes(2, 'big') + pdu


def decode(pdu):
    """`(Pdu, fields)`; a field the sender left out reads None."""
    try:
        body = cbor.decode_canonical(pdu)
    except ValueError as error:
        raise malformed(str(error)) from None
    if type(body) is not dict or type(body.get(0)) is not int:
        raise malformed('not a PDU')
    try:
        kind = Pdu(body[0])
    except ValueError:
        raise malformed(f'unknown PDU type {body[0]}') from None
    fields = SimpleNamespace()
    for name, (key, check, required) in FIELDS[kind].items():
        value = body.get(key)
        if key not in body:
            if required:
                raise malformed(f'{kind.name} without {name}')
        elif not check(value):
            raise malformed(f'{kind.name} {name}')
        setattr(fields, name, value)
    if kind == Pdu.RECEIPT and fields.delivered:
        fields.delivered = list(map(receipt_text, fields.delivered))
    if kind == Pdu.HELLO and (fields.credential is None) == (fields.credential_hash is None):
        raise malformed('HELLO takes a credential or its hash')
    if kind == Pdu.APPLY:
        if fields.application is not None:
            if any(key in body for key in range(4, 10)):
                raise malformed('APPLY mixes an application with a status check')
        elif not {4, 5, 7, 8} <= body.keys() or (6 not in body and 9 not in body):
            raise malformed('incomplete application')
    if kind == Pdu.WELCOME:
        needed = {READY: ('accept', 'decline', 'waiting', 'more'), SIGN: ('challenge',)}
        for name in needed.get(fields.status, ()):
            if getattr(fields, name) is None:
                raise malformed(f'WELCOME without {name}')
    return kind, fields


class Frames:
    """PDUs out of a byte stream, each refused from its length when it is too large."""

    def __init__(self, max_pdu=MAX_PDU):
        self.max_pdu = max_pdu
        self._buffer = bytearray()

    def feed(self, data):
        self._buffer += data

    def next(self):
        """The next whole PDU, or None until more bytes come."""
        if len(self._buffer) < 2:
            return None
        size = int.from_bytes(self._buffer[:2], 'big')
        if size == 0:
            raise malformed('a frame of length 0')
        if size > self.max_pdu:
            raise RadioPostError(Code.TOO_LARGE, f'a frame of {size} bytes')
        if len(self._buffer) < 2 + size:
            return None
        pdu = bytes(self._buffer[2:2 + size])
        del self._buffer[:2 + size]
        return pdu


def opens_session(data, *, applications=False):
    """Whether a caller's first bytes are a HELLO, as far as they go.

    A length a HELLO may have, then a CBOR map whose first pair is 0: 1.
    None while the bytes are too few to tell.
    """
    if data and data[0] > MIN_PDU >> 8 or len(data) >= 2 and not 0 < int.from_bytes(data[:2], 'big') <= MIN_PDU:
        return False
    if len(data) >= 3 and not 0xa0 <= data[2] < 0xb8:
        return False
    if len(data) >= 5:
        return data[3:5] == b'\x00\x01' or applications and data[3:5] == b'\x00\x0c'
    return None


def cut_subject(subject):
    """The longest part of a subject that a waiting entry has room for."""
    return subject.encode()[:SUBJECT_BYTES].decode('utf-8', 'ignore')
