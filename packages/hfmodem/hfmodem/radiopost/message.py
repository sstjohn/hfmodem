# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-2 messages: their canonical encoding, content ID and air form."""
import base64
from dataclasses import dataclass, field
import hashlib
import time
import unicodedata
import zlib

from hfmodem.core import cbor
from .errors import Code, RadioPostError, malformed
from .identity import lowercase, same_address
from .wire import array, blob, boolean, text, uint

INFLATE_LIMIT = 16 << 20
STORED, DEFLATE = 0, 1
#: The air-form compressions this station reads.
COMPRESSIONS = (STORED, DEFLATE)
ROUTINE, PRIORITY, EMERGENCY = range(3)
TRIMMED, HELD = 1, 2
EMAIL = 0x48464D  # RP-0 §4.1 experimental message key


def _map(**keys):
    """A check of a map's named keys: `name=(key, check, required)`."""
    def check(value):
        return type(value) is dict and all(
            test(value[key]) if key in value else not required
            for key, test, required in keys.values())
    return check


_file = _map(name=(1, text, True), type=(2, text, True), data=(3, blob(), True))
_held = _map(name=(1, text, True), type=(2, text, True), size=(3, uint, True),
             ref=(4, blob(), True), too_large=(5, boolean, False))
_form = _map(template=(1, blob(8), True), values=(2, lambda value: (
    type(value) is dict and all(type(key) is int for key in value)), True))
_FIELDS = dict(
    v=(1, uint, True), sender=(2, text, True), to=(3, array(text), True),
    cc=(4, array(text), False), date=(5, uint, True), subject=(6, text, True), body=(7, text, True),
    files=(8, array(_file), False), priority=(9, uint, False), reply_to=(10, blob(12), False),
    flags=(11, uint, False), held=(12, array(_held), False), form=(13, _form, False))
_check = _map(**_FIELDS)


def id_text(content_id):
    return base64.b32encode(content_id).decode().lower().rstrip('=')


def id_bytes(written):
    """A content ID from its one text form."""
    try:
        value = base64.b32decode(written.upper() + '====')
    except ValueError:
        value = b''
    if len(value) != 12 or id_text(value) != written:
        raise ValueError(f'{written!r} is not a content ID')
    return value


def normal_text(value):
    return unicodedata.normalize('NFC', value.replace('\r\n', '\n').replace('\r', '\n'))


@dataclass(frozen=True)
class Message:
    """One message as its CBOR map, so keys this station does not know keep their
    place in the encoding and the content ID."""
    fields: dict
    canonical: bytes = field(repr=False)

    @classmethod
    def compose(cls, sender, to, subject, body, *, cc=(), files=(), priority=ROUTINE,
                reply_to=None, date=None):
        """A message as a sender must write it. `files` holds (name, type, bytes)."""
        if not to and not cc:
            raise ValueError('A message needs a recipient in To or Cc.')
        fields = {1: 1, 2: lowercase(sender), 3: [lowercase(address) for address in to],
                  5: int(time.time() if date is None else date),
                  6: normal_text(subject), 7: normal_text(body)}
        if cc:
            fields[4] = [lowercase(address) for address in cc]
        if files:
            fields[8] = [{1: normal_text(name), 2: kind, 3: bytes(data)} for name, kind, data in files]
        if priority:
            fields[9] = priority
        if reply_to:
            fields[10] = reply_to
        return cls.from_fields(fields)

    @classmethod
    def from_fields(cls, fields):
        canonical = cbor.encode(fields)
        if len(canonical) > INFLATE_LIMIT:
            raise ValueError(f'A RadioPost message holds {INFLATE_LIMIT >> 20} MiB at most, attachments and all; '
                             f'this one is {len(canonical) / (1 << 20):.1f} MiB.')
        return cls(fields, canonical)

    @classmethod
    def decode(cls, canonical):
        try:
            fields = cbor.decode_canonical(canonical)
        except ValueError as error:
            raise malformed(str(error)) from None
        if not _check(fields):
            raise malformed('a message key is missing or of the wrong type')
        return cls(fields, bytes(canonical))

    def __getattr__(self, name):
        if name not in _FIELDS:
            raise AttributeError(name)
        return self.fields.get(_FIELDS[name][0])

    @property
    def recipients(self):
        return [*self.to, *(self.cc or ())]

    def with_email(self, addresses):
        targets = sorted(set(map(lowercase, addresses)))
        if not targets:
            return self
        if any(not self.addressed_to(a) for a in targets):
            raise ValueError('E-mail must be addressed to a named recipient.')
        return Message.from_fields(self.fields | {EMAIL: targets})

    @property
    def email_targets(self):
        values = self.fields.get(EMAIL, [])
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise malformed('Invalid e-mail recipients.')
        return set(map(lowercase, values)) & set(map(lowercase, self.recipients))

    def addressed_to(self, address):
        return any(same_address(address, recipient) for recipient in self.recipients)

    @property
    def content_id(self):
        return hashlib.sha256(self.canonical).digest()[:12]

    @property
    def id(self):
        return id_text(self.content_id)

    def air(self):
        """The shorter of the two air forms every station reads."""
        deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
        packed = deflate.compress(self.canonical) + deflate.flush()
        if len(packed) < len(self.canonical):
            return bytes([DEFLATE]) + packed
        return bytes([STORED]) + self.canonical


def open_air(air):
    """The message in an air form, inflated no further than the limit."""
    if not air or air[0] not in COMPRESSIONS:
        raise malformed('unknown compression')
    if air[0] == STORED:
        canonical = air[1:]
    else:
        inflate = zlib.decompressobj(-15)
        try:
            canonical = inflate.decompress(air[1:], INFLATE_LIMIT + 1)
        except zlib.error as error:
            raise malformed(str(error)) from None
        if len(canonical) <= INFLATE_LIMIT and (not inflate.eof or inflate.unused_data):
            raise malformed('not exactly one DEFLATE stream')
    if len(canonical) > INFLATE_LIMIT:
        raise RadioPostError(Code.TOO_LARGE, 'the message inflates past 16 MiB')
    return Message.decode(canonical)


def diagnostic(value):
    """RFC 8949 §8 notation for a form value shown without its template."""
    if type(value) is str:
        escaped = value.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r')
        return f'"{escaped}"'
    if type(value) is bytes:
        return f"h'{value.hex()}'"
    if type(value) is list:
        return '[' + ', '.join(map(diagnostic, value)) + ']'
    if type(value) is dict:
        ordered = sorted(value.items(), key=lambda pair: cbor.encode(pair[0]))
        return '{' + ', '.join(f'{diagnostic(k)}: {diagnostic(v)}' for k, v in ordered) + '}'
    return {True: 'true', False: 'false', None: 'null'}[value] if value is None or type(value) is bool else str(value)


def display_body(message):
    """The body, after a form's values by field number: a form's wording stays in
    a template, and this station holds none (RP-2 §8.4)."""
    if message.form is None:
        return message.body
    lines = [f'Form {message.form[1].hex()}', '']
    for number, value in sorted(message.form[2].items()):
        shown = (value if type(value) is str else ('No', 'Yes')[value] if type(value) is bool
                 else diagnostic(value))
        lines.append(f'Field {number}:\n{shown}' if '\n' in shown else f'Field {number}: {shown}')
    return '\n'.join(lines) + '\n' + (f'\n{message.body}' if message.body else '')
