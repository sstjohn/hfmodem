# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Byte layouts: words, calls and the negotiation capsule."""
from __future__ import annotations

import hashlib
import secrets
import struct
import zlib
from dataclasses import dataclass

import numpy as np

from .code import SCRAMBLE
from .formats import Format

_M32 = 0xffffffff
CALLING = 0xb41c
STREAM_BLOCK = 0xe1


def _crc(tag: int, body: bytes) -> int:
    return zlib.crc32(body, zlib.crc32(bytes([tag])))


def _keyed(tag: int, body: bytes, session: int) -> bytes:
    return struct.pack('<I', _crc(tag, body) ^ (session * 0x9e3779b1 & _M32))


@dataclass(frozen=True)
class DataWord:
    position: int
    payload: bytes
    transmission: int = 0
    index: int = 0
    count: int = 1
    step: int = 0
    last: bool = False


def pack_control(body: bytes, session: int) -> bytes:
    if len(body) != 18:
        raise ValueError('a control word is 18 bytes')
    return body + _keyed(0xf0, body, session)


def pack_data(fmt: Format, word: DataWord, session: int) -> bytes:
    size, payload = fmt.k // 8, word.payload
    if not payload or len(payload) > fmt.payload:
        raise ValueError('payload does not fit the format')
    position = (word.position & 0xffffff).to_bytes(3, 'little')
    if fmt.long_word:
        return _pack_long(fmt, word, position, session)
    body = (struct.pack('<HH', session, 0) + position
            + struct.pack('<HB', len(payload), STREAM_BLOCK) + payload).ljust(size - 4, b'\0')
    return body + struct.pack('<I', _crc(fmt.id + 0xc8 & 0xff, body))


def _pack_long(fmt: Format, word: DataWord, position: bytes, session: int) -> bytes:
    if word.count > 4:
        raise ValueError('a robust transmission holds at most four words')
    size = len(word.payload)
    folded = (word.count - 1) << 6 | word.index << 4 | word.step << 1 | word.last
    body = bytes([word.transmission & 0xff]) + position + bytes([size & 0xff, folded])
    if fmt.k >= 2128:
        body += bytes([size >> 8])
    body = (body + word.payload).ljust(fmt.k // 8 - 4, b'\0')
    return body + _keyed(0xf1, body, session)


def checks(fmt: Format, raw: bytes, session: int) -> bool:
    body, check = raw[:-4], raw[-4:]
    if fmt.control:
        return check == _keyed(0xf0, body, session)
    if fmt.long_word:
        return check == _keyed(0xf1, body, session)
    return (check == struct.pack('<I', _crc(fmt.id + 0xc8 & 0xff, body))
            and body[:2] == struct.pack('<H', session))


def unpack_data(fmt: Format, raw: bytes) -> DataWord | None:
    body = raw[:-4]
    if fmt.long_word:
        length, folded, at = body[4], body[5], 6
        if fmt.k >= 2128:
            length |= body[6] << 8
            at = 7
        if not length or at + length > len(body) or any(body[at + length:]):
            return None
        return DataWord(int.from_bytes(body[1:4], 'little'), body[at:at + length], body[0],
                        folded >> 4 & 3, (folded >> 6) + 1, folded >> 1 & 7, bool(folded & 1))
    length = int.from_bytes(body[7:9], 'little')
    if (body[9] != STREAM_BLOCK or not length or 10 + length > len(body)
            or any(body[10 + length:])):
        return None
    return DataWord(int.from_bytes(body[4:7], 'little'), body[10:10 + length])


def word_bits(raw: bytes) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    return bits ^ SCRAMBLE[:len(bits)]


def mark(fresh: bytes) -> bytes:
    a, b, c, d = fresh
    h = a ^ 0x9e3779b9
    for x in (b, c, d, 0):
        h = h * 0x01000193 & _M32
        h ^= x ^ h >> 13
    h = h * 0x85ebca6b & _M32 ^ 0xb41c0001
    return fresh + struct.pack('<I', h)


def marked(challenge: bytes) -> bool:
    return len(challenge) == 8 and mark(challenge[:4]) == challenge


def fresh_mark() -> bytes:
    return mark(secrets.token_bytes(4))


_BASE36 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
_BASE38 = ' ' + _BASE36 + '-'
_LONG_CALLS = 38 ** 9


def pack_call(call: str) -> bytes | None:
    call = call.strip().upper()
    if len(call) == 10 and call[7] == '-' and call[8:].isdecimal() and call[:7].isalnum():
        value = 0
        for ch in call[:7]:
            value = value * 36 + _BASE36.index(ch)
        value = _LONG_CALLS + value * 100 + int(call[8:])
    elif 0 < len(call) <= 9 and all(ch in _BASE38 for ch in call):
        value = 0
        for ch in call.ljust(9):
            value = value * 38 + _BASE38.index(ch)
    else:
        return None
    return value.to_bytes(6, 'little')


def unpack_call(packed: bytes) -> str | None:
    value = int.from_bytes(packed, 'little')
    if value >= _LONG_CALLS:
        value -= _LONG_CALLS
        value, ssid = divmod(value, 100)
        letters = ''
        for _ in range(7):
            value, digit = divmod(value, 36)
            letters = _BASE36[digit] + letters
        return None if value else f'{letters}-{ssid:02d}'
    letters = ''
    for _ in range(9):
        value, digit = divmod(value, 38)
        letters = _BASE38[digit] + letters
    call = letters.rstrip()
    return call if call and call == call.strip() else None


OFFER, ANSWER = 0, 1
_KINDS = (0x85, 0x6f)


@dataclass(frozen=True)
class Capsule:
    step: int
    caller: bytes
    answerer: bytes = bytes(8)
    kind: int = 0x85
    limited: bool = False

    def pack(self) -> bytes:
        return bytes([self.kind, self.limited << 7 | self.step]) + self.caller + self.answerer

    @classmethod
    def unpack(cls, raw: bytes) -> Capsule | None:
        if len(raw) != 18 or raw[0] not in _KINDS or raw[1] & 0x7c:
            return None
        return cls(raw[1] & 3, raw[2:10], raw[10:18], raw[0], bool(raw[1] >> 7))


def stream_name(agreed: Capsule, width: int, session_id: int, caller: str, target: str) -> bytes:
    body = (b'X1' + bytes([agreed.kind, 0x09]) + agreed.caller
            + bytes([width & 0xff, agreed.limited << 7 | width >> 8, session_id, 0])
            + agreed.answerer + bytes([0x29, 0xfc, 0x08, 0, 0, 0, 0, 0]))
    return hashlib.sha256(body + caller.upper().encode('ascii') + b'\0'
                          + target.upper().encode('ascii')).digest()[:16]


def session_value(name: bytes) -> int:
    return int.from_bytes(name[:2], 'little') or 1


def reply_value(session_id: int, caller: str, target: str) -> int:
    pending = '\0'.join(('ARDOP-PENDING-BURST-3', caller.upper(), target.upper(), str(session_id)))
    return int.from_bytes(hashlib.sha256(pending.encode('ascii')).digest()[:2], 'little')


ANSWERING, POLL, CLOSING, CLOSED, ABORT = 1, 2, 3, 4, 5
CONTROL_NAMES = {ANSWERING: 'answer', POLL: 'poll', CLOSING: 'closing', CLOSED: 'closed', ABORT: 'abort'}


@dataclass(frozen=True)
class Control:
    kind: int
    transmission: int = 0xffff
    arrived: int = 0
    in_order: int = 0
    waiting: int = 0
    step: int = 0
    gap: bool = False
    finished: bool = False
    snr: float | None = None
    measured: bool = False
    short: bool = False
    encryption: int = 0
    sent_digest: bytes = b''
    received_digest: bytes | None = None
    joined: bool = False
    wide: bool = False

    def pack(self) -> bytes:
        closing = self.kind in (CLOSING, CLOSED)
        undigested = closing and self.received_digest is None
        flags = self.kind | self.gap << 4 | self.finished << 5 | self.joined << 6 | undigested << 7
        if self.snr is None:
            snr = 0xff
        else:
            snr = round(min(60., max(-40., self.snr))) + 0x40 | self.measured << 7
        middle = (self.sent_digest + (self.received_digest or bytes(4)) if closing
                  else self.arrived.to_bytes(8, 'little'))
        return (bytes([flags, snr, self.step | self.short << 4
                       | self.wide << 5 | self.encryption << 6])
                + struct.pack('<H', self.transmission & 0xffff) + middle
                + (self.in_order & 0xffffff).to_bytes(3, 'little')
                + struct.pack('<H', min(self.waiting, 0xffff)))

    @classmethod
    def unpack(cls, raw: bytes) -> Control:
        kind, snr, options = raw[0] & 15, raw[1], raw[2]
        closing = kind in (CLOSING, CLOSED)
        return cls(kind, struct.unpack('<H', raw[3:5])[0],
                   0 if closing else int.from_bytes(raw[5:13], 'little'),
                   int.from_bytes(raw[13:16], 'little'), struct.unpack('<H', raw[16:18])[0],
                   options & 7, bool(raw[0] & 16), bool(raw[0] & 32),
                   None if snr == 0xff else (snr & 0x7f) - 0x40, snr != 0xff and snr > 0x7f,
                   bool(options & 16), options >> 6,
                   raw[5:9] if closing else b'',
                   raw[9:13] if closing and not raw[0] & 0x80 else None,
                   bool(raw[0] & 64), bool(options & 32))


def pack_burst_call(caller: str, target: str, challenge: bytes, kind: int, *,
                    limited: bool = False, attempt: int = 0) -> bytes | None:
    a, b = pack_call(caller), pack_call(target)
    if a is None or b is None:
        return None
    repeat = 0x40 | (0x20 if attempt == 2 else 0) if attempt else 0
    return a + b + challenge[:4] + bytes([kind, limited << 7 | repeat])


def unpack_burst_call(raw: bytes) -> tuple[str, str, Capsule, int] | None:
    caller, target = unpack_call(raw[:6]), unpack_call(raw[6:12])
    if caller is None or target is None or raw[16] not in _KINDS or raw[17] & 0x0f:
        return None
    return caller, target, Capsule(OFFER, mark(raw[12:16]), kind=raw[16],
                                   limited=bool(raw[17] >> 7)), raw[17] & 0x70
