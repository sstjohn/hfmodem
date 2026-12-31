# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Link frames. Part offsets count plain bytes even when the lengths on air do not."""
import math
import re
import struct
from typing import NamedTuple
import zlib

from hfmodem.core import cbor
from hfmodem.core.crc import crc16

try:
    from compression import zstd
except ImportError:
    zstd = None

COMP = ('zstd', 'zlib') if zstd else ('zlib',)
CONNECT, REPLY, DATA, ACK, RESUME, DATAGRAM, ID, DISC, BUSY, PARTS, QSY, ANSWER = range(1, 13)
HALF, CROSS, IDENT, ABORT, EXT, FAST, NARROW = 1, 4, 8, 16, 32, 64, 128
LAST, URGENT, EPOCH = 4, 16, 128
NAME = ' 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/'
GROUPS = {'CQ', 'APRS', 'IGATE', 'BEACON', 'ALL', 'QST'}
PROTOCOL = 'ohf2800-l2-v3.2'
LIMIT = 16384

_FIELDS = {
    CONNECT: 'gear proto comp caps',
    REPLY: 'ack_seq snr evm rec_gear comp caps',
    RESUME: 'rx_offset abort side epoch',
    ID: 'id', DISC: 'id', BUSY: 'ack_seq reason peer',
    QSY: 'qid freq_hz fallback_sec narrow reason',
    ANSWER: 'qid ok stage freq_hz reason',
}


def group(call):
    return call.startswith('#') or call in GROUPS


def address(call):
    match = re.fullmatch(r'#?([A-Z0-9/]{1,11})(?:-([0-9]|1[0-5]))?', call)
    if not match:
        raise ValueError('invalid station address')
    base, ssid = match.groups()
    value = 0
    for char in base.ljust(11):
        value = 38 * value + NAME.index(char)
    return (value << 6 | int(ssid or 0) << 2 | group(call)).to_bytes(8)


def station(data):
    bits = int.from_bytes(data)
    value, low = divmod(bits, 64)
    name = ''
    for _ in range(11):
        value, digit = divmod(value, 38)
        name = NAME[digit] + name
    name = name.rstrip()
    if value or low & 2 or not name or ' ' in name:
        raise ValueError('invalid station address')
    if low >> 2:
        name += f'-{low >> 2}'
    return '#' + name if low & 1 and name not in GROUPS else name


def fields(data):
    try:
        result = cbor.decode(data, short_floats=True)
    except RecursionError:
        raise ValueError('CBOR nested too deeply') from None
    if not isinstance(result, dict) or not all(isinstance(k, str) for k in result):
        raise ValueError('expected a map with text keys')
    return result


def ordered(body, keys):
    return cbor.encode_map({key: body[key] for key in keys.split() if key in body})


def compress(data, methods):
    if len(data) > LIMIT:
        raise ValueError('part too large')
    if len(data) >= 24:
        if zstd and 'zstd' in methods:
            code, packed = 1, zstd.compress(data)
        elif 'zlib' in methods:
            code, packed = 2, zlib.compress(data)
        else:
            return 0, data
        if len(packed) + 4 <= len(data):
            return code, packed
    return 0, data


def expand(code, data, limit=LIMIT):
    if code == 0 and len(data) <= limit:
        return data
    if code == 1 and zstd:
        reader = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 23})
        error = zstd.ZstdError
    elif code == 2:
        reader = zlib.decompressobj()
        error = zlib.error
    else:
        raise ValueError('unsupported compression or oversize data')
    try:
        plain = reader.decompress(data, limit + 1)
    except error as exc:
        raise ValueError('bad compressed data') from exc
    if not reader.eof or reader.unused_data or len(plain) > limit:
        raise ValueError('incomplete or oversize compressed data')
    return plain


class Part(NamedTuple):
    stream: int
    flags: int
    offset: int
    data: bytes

    def plain(self):
        return expand(self.flags & 3, self.data)

    def encode(self):
        raw = struct.pack('>BBI', self.stream, self.flags, self.offset) + self.data
        return raw + zlib.crc32(raw).to_bytes(4)


def checksum(data):
    return crc16(data, 'ccitt-false').to_bytes(2)


def _parts(raw, damaged):
    count = raw[24] if len(raw) > 24 else 0
    start = 27 + count * 2
    if not 1 <= count <= 16 or checksum(raw[:start-2]) != raw[start-2:start]:
        raise ValueError('bad part directory')
    lengths = struct.unpack_from(f'>{count}H', raw, 25)
    if len(raw) != start + sum(lengths) + count * 10:
        raise ValueError('wrong size for part directory')
    parts = []
    for size in lengths:
        end = start + 6 + size
        if zlib.crc32(raw[start:end]) == int.from_bytes(raw[end:end+4]):
            parts.append(Part(*struct.unpack_from('>BBI', raw, start), raw[start+6:end]))
        elif damaged:
            parts.append(None)
        else:
            raise ValueError('bad part check')
        start = end + 4
    return tuple(parts)


_CODES = {
    0: tuple(f'G{i}' for i in range(8)), EXT: ('G1H',),
    NARROW: ('G0', 'N1', 'N2', 'N3'), NARROW | EXT: ('N0', 'N1H', 'N2H', 'N4', 'N5'),
}
_SHORT = {0: 'G0', 8: 'N1', 9: 'N2', 10: 'N3', 11: 'N0', 12: 'N1H', 13: 'N2H', 14: 'N4', 15: 'N5'}


def _half(value):
    return max(-128, min(127, round(value * 2))) if value is not None else 0


def _measure(value):
    return 255 if value is None else max(0, min(254, math.floor(value + .5)))


class Ack(NamedTuple):
    sequence: int
    mask: int
    ok: bool
    rv: int
    gear: str
    count: int = 0
    snr: float | None = None
    evm: float | None = None

    def flags(self, narrow):
        if narrow and self.gear == 'G0':
            return NARROW
        return next(bits for bits, names in _CODES.items() if self.gear in names)

    def encode(self, flags):
        bits = self.ok | self.rv << 1 | _CODES[flags & 0xa0].index(self.gear) << 3
        bits |= (self.snr is not None) << 6 | (self.evm is not None) << 7
        return struct.pack('>HHBBbb', self.sequence, self.mask, bits, self.count, _half(self.snr), _half(self.evm))

    def short(self, session, robust):
        tag = 0xa0 | self.ok << 3 | robust << 2 | self.rv
        code = next(i for i, name in _SHORT.items() if name == self.gear)
        return struct.pack('>BHHBBBB', tag, session, self.sequence, self.count << 4 | code, self.mask,
                           _measure(None if self.snr is None else 2 * (self.snr + 30)),
                           _measure(None if self.evm is None else -4 * self.evm))


def read_short(data, session):
    """The receiver has already checked the CRC-24."""
    if len(data) != 12:
        raise ValueError('wrong short acknowledgement length')
    tag, sid, seq, mode, mask, snr, evm = struct.unpack_from('>BHHBBBB', data)
    if tag >> 4 != 10 or sid != session or mode >> 4 > 8 or mode & 15 not in _SHORT:
        raise ValueError('bad short acknowledgement')
    return Ack(seq, mask, bool(tag & 8), tag & 3, _SHORT[mode & 15], mode >> 4,
               None if snr == 255 else snr / 2 - 30, None if evm == 255 else -evm / 4)


def _ack(data, flags):
    if len(data) != 8:
        raise ValueError('wrong acknowledgement length')
    seq, mask, bits, count, snr, evm = struct.unpack('>HHBBbb', data)
    gears, code = _CODES[flags & 0xa0], bits >> 3 & 7
    if code >= len(gears) or count > 16:
        raise ValueError('bad acknowledgement')
    return Ack(seq, mask, bool(bits & 1), bits >> 1 & 3, gears[code], count,
               snr / 2 if bits & 64 else None, evm / 2 if bits & 128 else None)


class Frame(NamedTuple):
    kind: int
    src: str
    dst: str
    sequence: int
    session: int
    flags: int
    stream: int
    body: dict | bytes | Part | tuple | Ack

    def encode(self):
        head = struct.pack('>BBBBH', 0x32, self.kind, self.flags, self.stream, self.sequence)
        if self.kind != DATAGRAM:
            head += self.session.to_bytes(2)
        head += address(self.src) + address(self.dst)
        if self.kind == DATAGRAM:
            return head + self.body
        if self.kind == DATA:
            return head + self.body.offset.to_bytes(4) + self.body.data
        if self.kind == PARTS:
            if not 1 <= len(self.body) <= 16:
                raise ValueError('expected 1 to 16 parts')
            head += bytes([len(self.body)]) + b''.join(len(p.data).to_bytes(2) for p in self.body)
            return head + checksum(head) + b''.join(p.encode() for p in self.body)
        if self.kind == ACK:
            return head + self.body.encode(self.flags)
        return head + ordered(self.body, _FIELDS[self.kind])


def decode(raw, *, damaged=False):
    if len(raw) < 22 or raw[0] != 0x32:
        raise ValueError('bad frame head')
    kind, flags, stream = raw[1:4]
    at = 6 if kind == DATAGRAM else 8
    if len(raw) < at + 16 or damaged and kind != PARTS:
        raise ValueError('incomplete frame')
    seq, session = int.from_bytes(raw[4:6]), int.from_bytes(raw[6:at])
    src, dst = station(raw[at:at+8]), station(raw[at+8:at+16])
    body = raw[at+16:]
    if kind == PARTS:
        body = _parts(raw, damaged)
    elif kind == DATA and len(body) >= 4:
        body = Part(stream, flags, int.from_bytes(body[:4]), body[4:])
    elif kind == ACK:
        body = _ack(body, flags)
    elif kind in _FIELDS:
        body = fields(body)
    elif kind != DATAGRAM:
        raise ValueError('unknown or incomplete frame')
    return Frame(kind, src, dst, seq, session, flags, stream, body)
