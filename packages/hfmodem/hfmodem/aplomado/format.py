# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Burst fields and sizes."""
from struct import Struct
from typing import NamedTuple

from hfmodem.core.locator import GRID
from .air import Beacon, Header


class Gear(NamedTuple):
    wire: int
    data: int
    bits: int
    k: int

    @property
    def narrow(self):
        return self.data != 96

    def words(self, length):
        return (8 * (length + 4) + self.k - 1) // self.k

    def blocks(self, length, rv):
        if length < 0 or rv not in range(4):
            raise ValueError('invalid length or RV')
        coded = self.words(length) * (288 if rv in (1, 2) else 576)
        size = self.data * self.bits
        return (coded + size - 1) // size


GEARS = {
    'G0': Gear(0, 24, 1, 192),
    'N0': Gear(11, 32, 2, 192),
    'N1': Gear(8, 24, 2, 288),
    'N1H': Gear(12, 48, 2, 432),
    'N2': Gear(9, 24, 3, 384),
    'N3': Gear(10, 24, 4, 432),
    'N2H': Gear(13, 40, 4, 384),
    'N4': Gear(14, 48, 5, 384),
    'N5': Gear(15, 48, 6, 480),
    'G1': Gear(1, 96, 1, 192),
    'G1H': Gear(8, 96, 2, 192),
    'G2': Gear(2, 96, 2, 288),
    'G3': Gear(3, 96, 3, 384),
    'G4': Gear(4, 96, 4, 432),
    'G5': Gear(5, 96, 5, 432),
    'G6': Gear(6, 96, 6, 480),
    'G7': Gear(7, 96, 7, 480),
}
_WIRE = {(g.narrow, g.wire): name for name, g in GEARS.items()}
_STATION = ' 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/'
_FIELDS = Struct('>BBQBI')
_NO_GRID = 0x1ffffff


def crc24(data):
    reg = 0xb704ce
    for byte in data:
        reg ^= byte << 16
        for _ in range(8):
            reg = (reg << 1) ^ (0x1864cfb if reg & 0x800000 else 0)
    return reg.to_bytes(3, 'big')


def address(call, low=0):
    name, dash, suffix = call.upper().partition('-')
    if not 1 <= len(name) <= 11 or ' ' in name or (dash and not suffix.isdecimal()):
        raise ValueError('invalid station')
    ssid = int(suffix or 0)
    if ssid > 15:
        raise ValueError('invalid SSID')
    value = 0
    for char in name.ljust(11):
        value = 38 * value + _STATION.index(char)
    return value << 6 | ssid << 2 | low


def _call(value):
    number, suffix = divmod(value, 64)
    chars = []
    for _ in range(11):
        number, digit = divmod(number, 38)
        chars.append(_STATION[digit])
    name = ''.join(reversed(chars)).rstrip()
    if number or not name or ' ' in name:
        return None
    return f'{name}-{suffix >> 2}' if suffix >> 2 else name


def grid_code(grid):
    if not grid:
        return _NO_GRID
    if len(grid) not in (4, 6) or not GRID.fullmatch(grid):
        raise ValueError('expected a four or six character grid')
    a, b, c, d, e, f = grid.upper().ljust(6, 'M')
    field = (ord(a) - 65) * 18 + ord(b) - 65
    return (field * 100 + int(c + d)) * 576 + (ord(e) - 65) * 24 + ord(f) - 65


def _grid(data):
    value = data & _NO_GRID
    if value == _NO_GRID:
        return ''
    if value >= 18662400:
        return None
    square, sub = divmod(value, 576)
    field, digits = divmod(square, 100)
    grid = chr(65 + field // 18) + chr(65 + field % 18) + f'{digits:02}'
    if data & 1 << 25:
        grid += chr(97 + sub // 24) + chr(97 + sub % 24)
    return grid


def pack(head, narrow):
    mode = int(narrow) << 6
    if isinstance(head, Beacon):
        if not 0 <= head.count < 256 or not 0 <= head.dbm < 64:
            raise ValueError('invalid beacon count or power')
        mode |= 128 | (head.count & 63)
        station = address(head.call, head.count >> 6)
        data = head.dbm << 26 | (len(head.grid) == 6) << 25 | grid_code(head.grid)
        raw = _FIELDS.pack(0x42, mode, station, head.flags, data)
    else:
        mode |= head.rv << 4 | GEARS[head.gear].wire
        raw = _FIELDS.pack(0x42, mode, address(head.call), head.blocks, head.length << 16 | head.sequence)
    return raw + crc24(raw)


def unpack(raw, narrow):
    if len(raw) != 18 or crc24(raw[:15]) != raw[15:]:
        return None
    magic, mode, station, count, data = _FIELDS.unpack_from(raw)
    call = _call(station)
    if magic != 0x42 or bool(mode & 64) != narrow or not call:
        return None
    if mode & 128:
        grid = _grid(data)
        if grid is not None:
            return Beacon(call, (station & 3) << 6 | (mode & 63), count, data >> 26, grid)
        return None
    gear = _WIRE.get((narrow, mode & 15))
    rv, length = mode >> 4 & 3, data >> 16
    if station & 3 or gear is None or count != GEARS[gear].blocks(length, rv):
        return None
    return Header(call, gear, rv, data & 65535, length, count)
