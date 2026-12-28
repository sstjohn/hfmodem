# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Addresses, session messages and burst control."""
from dataclasses import dataclass, field, replace
from math import ceil
from zlib import crc32

import numpy as np

from .draw import splitmix
from .modes import bits
from .framing import fnv
from .wave import Block, Burst

DIGITS = ' ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-'
CALL_MASK = 0xc0c0c0
#: The one ability of a peer that changes what we send: it finds OFDM without the opening tones.
NO_FRONT = 2


def pack(call, base=40):
    if not 1 <= len(call) <= 10 or ' ' in call:
        raise ValueError('Invalid Data2G callsign')
    x = 0
    for c in call.upper().ljust(10):
        x = x*base+DIGITS.index(c)
    return x


def unpack(x, base=40):
    call = ''
    for _ in range(10):
        x, d = divmod(x, base)
        if d >= len(DIGITS):
            raise ValueError('Invalid callsign digit')
        call = DIGITS[d]+call
    call = call.rstrip()
    if x or not call or ' ' in call:
        raise ValueError('Invalid callsign')
    return call


def two(value):
    return value.to_bytes(2, 'big')


def identity(key, direction, seq, epoch=0, compressed=False):
    return two(key)+bytes([direction+2*compressed+4*(epoch % 64), seq % 128])


def mask(key, direction, seq, epoch=0, compressed=False):
    if not key:
        return 0
    return crc32(identity(key, direction, seq, epoch, compressed)) or 1


def control_mask(key, direction, index):
    return (crc32(two(key)+bytes([direction, 128+index])) or 1) if key else 0


@dataclass(frozen=True)
class Call:
    caller: str
    called: str
    nonce: int
    limit: int = 2
    turn: int = 10
    abilities: int = 0
    demands: int = 0
    version: int = 1

    @property
    def key(self):
        return fnv(f'{self.caller}|{self.called}|{self.nonce}') & 65535 or 1

    def burst(self, mode):
        names = self.version << 108 | pack(self.caller) << 54 | pack(self.called)
        payload = (names.to_bytes(14, 'big') + two(self.nonce) + bytes([self.limit << 6 | self.turn])
                   + two(self.abilities) + bytes([self.demands]))
        return Burst(mode, (Block(payload, CALL_MASK),), self.called)

    @classmethod
    def parse(cls, data):
        names = int.from_bytes(data[:14], 'big')
        field = (1 << 54)-1
        if len(data) < 20 or data[16] >= 192:
            raise ValueError('Invalid CONNECT')
        return cls(unpack(names >> 54 & field), unpack(names & field), int.from_bytes(data[14:16], 'big'),
                   data[16] >> 6, data[16] & 63, int.from_bytes(data[17:19], 'big'), data[19], names >> 108)

    def answer(self, mode, limit, turn=10, reason=0, detail=0, demands=0, abilities=0):
        value = (b'\x03'+two(self.nonce)+bytes([reason, detail]) if reason else
                 b'\x02'+two(self.nonce)+bytes([min(limit, self.limit), turn])+two(abilities)+bytes([demands]))
        return replace(message(mode, 10, value), acceptance=not reason)


def bitmap(positions, width=64):
    return sum(1 << (width-1-p) for p in set(positions) if 0 <= p < width).to_bytes(width//8, 'big').rstrip(b'\0')


def versions(values):
    return np.packbits(bits(values, 2)).tobytes()


def inline_check(key, direction, seq, epoch, compressed, payload):
    return two(crc32(identity(key, direction, seq, epoch, compressed)+payload) & 65535)


def short_answers(key, direction, number, acts):
    rng = splitmix(0x5167 << 48 | key << 16 | direction << 8 | number << 4 | acts)
    words = (next(rng) for _ in range(128))
    return np.array([word >> (4*i) & 15 for word in words for i in range(16)]).reshape(32, 64)


@dataclass
class Control:
    number: int = 0
    acts: int = 0
    expect: int = 0
    lost: bool = False
    resends: int = 0
    wanted: int = 0
    size: int = 1
    kind: int = 0
    ext: dict = field(default_factory=dict)

    def payload(self, count):
        value = (self.kind << 30 | (count-1) << 28 | self.number << 25 | self.acts << 22 |
                 self.expect << 15 | int(self.lost) << 14 | self.resends << 8 | self.wanted << 2 | self.size)
        data = bytearray(value.to_bytes(4, 'big'))
        for tag, body in sorted(self.ext.items()):
            data.extend((tag, len(body)))
            data.extend(body)
        return bytes(data)

    def blocks(self, mode, key, direction):
        size = mode.size if mode.frames else 20
        count = ceil(len(self.payload(1))/size)
        if count > (4 if mode.frames else 1):
            raise ValueError('Control overflow')
        data = self.payload(count)
        copies = 2 if mode.frames and self.kind == 3 else 1
        return tuple(Block(data[i*size:i*size+size], control_mask(key, direction, i), v)
                     for i in range(count) for v in range(copies))

    @classmethod
    def parse(cls, data):
        if len(data) < 4:
            raise ValueError('Missing control')
        x = int.from_bytes(data[:4], 'big')
        ext = {}
        i = 4
        while i+1 < len(data) and data[i]:
            t = data[i]
            if t >= 128 or t <= max(ext, default=0):
                raise ValueError('Invalid control extension')
            n = data[i+1]
            i += 2
            if i+n > len(data):
                raise ValueError('Truncated extension')
            ext[t] = data[i:i+n]
            i += n
        least = {1: 1, 2: 2, 10: 1, 13: 9, 16: 10, 22: 1}
        if any(len(ext[t]) < n for t, n in least.items() if t in ext) or len(ext.get(22, b'')) > 2:
            raise ValueError('Invalid extension size')
        if len(ext.get(4,b'')) > 8 or (18 in ext and len(ext[18]) < 3):
            raise ValueError('Invalid bitmap or inline data')
        return cls(x >> 25 & 7, x >> 22 & 7, x >> 15 & 127, bool(x & 16384),
                   x >> 8 & 63, x >> 2 & 63, x & 3, x >> 30, ext)


def message(mode, tag, data, key=0, direction=0):
    return Burst(mode, Control(kind=1, ext={tag: data}).blocks(mode, key, direction))


def announcement(mode, call, key=None, limit=0):
    value = pack(call, 64).to_bytes(8, 'big')
    return (message(mode, 13, value+bytes([limit])) if key is None else message(mode, 16, value+two(key)))


def read_control(rx, key, direction):
    mode = rx.header.mode
    def read(i, position, paired):
        width = mode.check if mode.frames else 24
        expected = control_mask(key, direction, i) % (1 << width)
        # Public replies, CQ and identification occupy at most 16 bytes, unless a later release adds to them.
        for size in (None,) if key else (16, None):
            payload, check, previous = rx.read(position, payload_bytes=size)
            if check == expected:
                return payload
        if paired and position+1 < len(rx.soft):
            for prior in (previous, None):
                payload, check, _ = rx.read(position+1, 1, prior)
                if check == expected and (i or payload[0] >> 6 == 3):
                    return payload
        return None

    first = read(0, 0, bool(mode.frames))
    if not first:
        return None
    count = (first[0] >> 4 & 3)+1
    doubled = first[0] >> 6 == 3
    if not mode.frames and (count != 1 or rx.header.double != doubled):
        return None
    pair = 2 if mode.frames and doubled else 1
    if count*pair > len(rx.soft):
        return None
    for i in range(1, count):
        part = read(i, i*pair, pair == 2)
        if part is None:
            return None
        first += part
    try:
        return Control.parse(first), count*pair
    except ValueError:
        return None
