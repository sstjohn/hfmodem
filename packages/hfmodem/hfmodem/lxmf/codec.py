# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""MessagePack subset shared by link control and mail."""
import struct


def _size(n, codes):
    for tag, width in codes:
        if n < 1 << (8 * width):
            return bytes([tag]) + n.to_bytes(width, 'big')
    raise ValueError('oversize value')


def pack(value):
    if value is None:
        return b'\xc0'
    if isinstance(value, bool):
        return b'\xc3' if value else b'\xc2'
    if isinstance(value, int):
        if -32 <= value <= 127:
            return bytes([value & 255])
        if value >= 0:
            return _size(value, zip(range(204, 208), (1, 2, 4, 8)))
        for i, width in enumerate((1, 2, 4, 8)):
            if value >= -(1 << (width * 8 - 1)):
                return bytes([208 + i]) + value.to_bytes(width, 'big', signed=True)
        raise ValueError('integer out of range')
    if isinstance(value, float):
        return struct.pack('>Bd', 203, value)
    n = len(value)
    if isinstance(value, bytes):
        return _size(n, ((196, 1), (197, 2), (198, 4))) + value
    if isinstance(value, str):
        raw = value.encode()
        n = len(raw)
        return (bytes([160+n]) if n < 32 else _size(n, ((217, 1), (218, 2), (219, 4)))) + raw
    if isinstance(value, (tuple, list)):
        return (bytes([144+n]) if n < 16 else _size(n, ((220, 2), (221, 4)))) + b''.join(map(pack, value))
    if isinstance(value, dict):
        return (bytes([128+n]) if n < 16 else _size(n, ((222, 2), (223, 4)))) + b''.join(
            pack(k) + pack(v) for k, v in value.items())
    raise ValueError('unsupported type')


def unpack(raw):
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        if pos > len(raw):
            raise ValueError('truncated value')
        return raw[pos-n:pos]

    def number(width):
        return int.from_bytes(take(width), 'big')

    def read(depth):
        if depth > 32:
            raise ValueError('object too deep')
        t = number(1)
        if t < 128 or t >= 224:
            return t if t < 128 else t-256
        if t in (192, 194, 195):
            return None if t == 192 else t == 195
        if t == 203:
            return struct.unpack('>d', take(8))[0]
        if 204 <= t <= 211:
            return int.from_bytes(take(1 << (t % 4)), 'big', signed=t >= 208)
        if 196 <= t <= 198:
            return take(number(1 << (t-196)))
        if 160 <= t <= 191 or 217 <= t <= 219:
            return take(t-160 if t < 192 else number(1 << (t-217))).decode()
        if 128 <= t <= 159 or 220 <= t <= 223:
            n = t % 16 if t < 160 else number(2 << (t % 2))
            if n > len(raw)-pos:
                raise ValueError('truncated container')
            if 144 <= t <= 159 or t in (220, 221):
                return [read(depth+1) for _ in range(n)]
            result = {}
            for _ in range(n):
                key = read(depth+1)
                if not isinstance(key, (bytes, str, int)) or key in result:
                    raise ValueError('invalid map key')
                result[key] = read(depth+1)
            return result
        raise ValueError('unsupported tag')

    value = read(0)
    if pos != len(raw):
        raise ValueError('trailing data')
    return value
