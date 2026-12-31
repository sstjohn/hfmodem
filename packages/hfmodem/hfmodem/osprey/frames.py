# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Address, negotiation, control and round formats."""
from binascii import crc_hqx
from dataclasses import dataclass
from math import copysign
from struct import pack

from .profile import LADDERS, MODES

WIDTHS = (0, *LADDERS)
REVISION = 0
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
QUARTER = 1 << 30


def check(data, seed=0):
    return crc_hqx(data, 65535) ^ seed


def seed(session, nonce, size, caller, callee):
    return check(pack("<BHB", session, nonce, size)+f"{caller}/{callee}".upper().encode("ascii")) or 0x5A5A


def address(call):
    return check(call.upper().encode("ascii")).to_bytes(2, "little")


def narrow(lo, hi, s):
    span = hi-lo+1
    return lo+span*s//38, lo+span*(s+1)//38-1


def shift(lo, hi):
    if hi < 2*QUARTER:
        return 0
    if lo >= 2*QUARTER:
        return 2
    if lo >= QUARTER and hi < 3*QUARTER:
        return 1


def encode_call(text):
    if not text:
        raise ValueError("empty callsign")
    lo, hi, owed = 0, 2**32-1, 0
    bits = ""

    def emit(high):
        return ("1"+"0"*owed) if high else ("0"+"1"*owed)

    for s in [ALPHABET.index(c) for c in text.upper()]+[37]:
        lo, hi = narrow(lo, hi, s)
        while (part := shift(lo, hi)) is not None:
            if part == 1:
                owed += 1
            else:
                bits += emit(part)
                owed = 0
            lo, hi = 2*(lo-part*QUARTER), 2*(hi-part*QUARTER)+1
    owed += 1
    bits += emit(lo >= QUARTER)
    bits += "0"*(-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits)//8)


def decode_call(data):
    bits = iter(int(b) for v in data+bytes(5) for b in f"{v:08b}")
    value, lo, hi = 0, 0, 2**32-1
    for _ in range(32):
        value = 2*value+next(bits)
    text = ""
    for _ in range(21):
        s = ((value-lo+1)*38-1)//(hi-lo+1)
        if s == 37 and text:
            return text
        if s >= 37:
            break
        text += ALPHABET[s]
        lo, hi = narrow(lo, hi, s)
        while (part := shift(lo, hi)) is not None:
            lo, hi = 2*(lo-part*QUARTER), 2*(hi-part*QUARTER)+1
            value = 2*(value-part*QUARTER)+next(bits, 0)
    raise ValueError("bad Mercury callsign")


def _fixed(data):
    if len(data) > 14:
        raise ValueError("callsign too long for Mercury")
    return data.ljust(14, b"\0")


def snr_byte(db, offset=128):
    if db is None:
        return 0 if offset == 128 else 63
    value = int(copysign(abs(db)+.5, db))+offset
    return max(1, min(255, value)) if offset == 128 else max(0, min(62, value))


def _connect(width, tones):
    return 192 | tones << 4 | REVISION << 2 | WIDTHS.index(width)


def call(src, dst, session, width, tones=False):
    if not 0 < session < 128:
        raise ValueError("invalid session number")
    return _fixed(bytes([_connect(width, tones), session])+address(dst)+encode_call(src))


def cq(src, width):
    return _fixed(bytes([160+WIDTHS.index(width)])+encode_call(src))


def accept(src, dst, session, width, nonce, rung, snr, deaf=False, tones=False):
    return _fixed(bytes([_connect(width, tones), 128+session])+address(src)+address(dst)
                  + pack("<HBB", nonce, rung+8*deaf, snr_byte(snr)))


def disconnect(session, snr):
    return _fixed(bytes([0, 4, 0, session, 0, 0, snr_byte(snr)]))


@dataclass(frozen=True)
class Control:
    kind: int = 0
    more: bool = False
    number: int = 0
    deaf: bool = False
    rung: int = 0
    count: int = 0
    snr: float | None = None
    loss: int = 0
    base: int = 0
    needs: tuple = (127,)*8
    gap: int = 255
    own_rung: int = 0
    own_count: int = 0
    own_number: int = 0
    highest: int = 15
    uncut: bool = False
    hint: bool = False
    waiting: int = 0

    def pack(self):
        level = snr_byte(self.snr, 24)
        needs = sum(v << (49-7*i) for i, v in enumerate(self.needs))
        return (bytes([64*self.kind+32*self.more+2*self.number+self.deaf,
                       32*self.rung+2*self.count+(level & 1), 16*self.loss+self.base])
                + needs.to_bytes(7)
                + bytes([self.gap, ((level & 56) << 2)+4*self.own_rung+((level >> 1) & 3),
                         16*self.own_count+self.own_number,
                         16*self.highest+8*self.uncut+4*self.hint+self.waiting]))

    @classmethod
    def read(cls, data, ladder):
        if len(data) != 14:
            raise ValueError("control length")
        a, b, c = data[:3]
        gap, x, y, z = data[10:]
        field = int.from_bytes(data[3:10])
        needs = tuple((field >> (49-i*7)) & 127 for i in range(8))
        level = ((x >> 2) & 56)+2*(x & 3)+(b & 1)
        for rung, count in ((b >> 5, b >> 1 & 15), (x >> 2 & 7, y >> 4)):
            if rung >= len(ladder) or count > MODES[ladder[rung]].maximum:
                raise ValueError("invalid grant")
        if 96 <= gap < 255 or any(97 <= n < 127 for n in needs):
            raise ValueError("invalid block request")
        return cls(a >> 6, bool(a & 32), a >> 1 & 15, bool(a & 1), b >> 5, b >> 1 & 15,
                   None if level == 63 else level-24, c >> 4, c & 15, needs, gap, x >> 2 & 7,
                   y >> 4, y & 15, z >> 4, bool(z & 8), bool(z & 4), z & 3)


def padding(i):
    x = i*0x9E3779B1 & 0xffffffff
    y = (x ^ (x >> 15))*0x2C1B3C6D & 0xffffffff
    return (y ^ (y >> 12)) >> 8 & 255


@dataclass(frozen=True)
class Segment:
    block: int
    k: int
    index: int
    fill: int
    pieces: tuple

    def pack(self, flags=0):
        header = ((self.block & 15) << 28 | (self.k-1) << 21 | len(self.pieces) << 15
                  | self.index << 7 | self.fill << 2 | flags)
        return header.to_bytes(4)+b"".join(self.pieces)


@dataclass(frozen=True)
class Data:
    number: int
    highest: int
    segments: tuple
    following: int = 0
    uncut: bool = False
    slot: int = 0
    pattern: bool = False
    deaf: bool = False
    control: Control | None = None

    def pack(self, length):
        data = bytearray([16*self.following+8*self.uncut+self.slot, 16*self.number+(self.highest & 15)])
        segments = self.segments
        if self.control:
            segments = (Segment(0, 128, 0, 0, (self.control.pack(),)),)+segments
        for i, part in enumerate(segments):
            data.extend(part.pack(2*self.pattern+self.deaf if not i else 0))
        if len(data) > length or len(segments) > 8:
            raise ValueError("frame overflow")
        data.extend(bytes(min(length-len(data), 6)))
        data.extend(map(padding, range(len(data)-2, length-2)))
        return bytes(data)

    @classmethod
    def read(cls, data, size, ladder, rung):
        parts, control, flags = [], None, 0
        pos = 2
        if len(data) < 6 or data[0] & 7 > 2 or data[0] >> 4 >= MODES[ladder[rung]].maximum:
            raise ValueError("invalid data header")
        for i in range(8):
            if pos+4 > len(data):
                break
            h = int.from_bytes(data[pos:pos+4])
            pos += 4
            k, count, fill = (h >> 21 & 127)+1, h >> 15 & 63, h >> 2 & 31
            if not count:
                break
            if not i:
                flags = h & 3
                if k == 128 and count == 1 and rung and len(data) >= 48:
                    control = Control.read(data[pos:pos+14], ladder)
                    pos += 14
                    continue
            end = pos+size*count
            if k > 96 or fill >= size or end > len(data):
                raise ValueError("invalid segment")
            parts.append(Segment(h >> 28, k, h >> 7 & 255, fill,
                                 tuple(data[j:j+size] for j in range(pos, end, size))))
            pos = end
        if not parts or (not rung and len({s.block for s in parts}) != 1):
            raise ValueError("invalid round")
        return cls(data[1] >> 4, data[1] & 15, tuple(parts), data[0] >> 4, bool(data[0] & 8),
                   data[0] & 7, bool(flags & 2), bool(flags & 1), control)
