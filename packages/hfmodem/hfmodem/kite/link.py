# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What an Aether HF frame says: the draft's link containers (§7.1)."""
from dataclasses import dataclass, field
from math import ceil
from zlib import crc32

from .draft import PROTOCOL

CALL_BYTES = 7
_ALPHABET = '\0ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/'
DATA_KINDS = ('DATA', 'CONNECT_REQ', 'CONNECT_ACK', 'BEACON', 'PROBE', 'PROBE_ACK', 'DATAGRAM', 'MEASURE')
CONTROL_KINDS = ('HEADER', 'ANSWER', 'DISC', 'DISC_ACK')
_PARTIAL, _FRAGMENT = 1, 2
BANDWIDTHS = (2300, 500, 2750, None)
#: Header bytes of a full frame, of one with its length, and what a piece adds.
FULL, SHORT, PIECE = 3, 5, 2


@dataclass(frozen=True)
class Container:
    kind: str
    session: int = 0
    seq: int = 0
    body: bytes = b''
    fields: dict = field(default_factory=dict)

    def __str__(self):
        said = ' '.join(f'{name}={value}' for name, value in self.fields.items()
                        if value is not None and value is not False)
        where = f' session {self.session}' if self.session else ''
        size = f' seq {self.seq}, {len(self.body)} bytes' if self.kind == 'DATA' else ''
        return self.kind + where + size + (f' {said}' if said else '')


def callsign(packed):
    bits = int.from_bytes(packed, 'big') >> 2
    codes = [bits >> (6 * place) & 63 for place in range(8, -1, -1)]
    if len(packed) != CALL_BYTES or max(codes) >= len(_ALPHABET):
        raise ValueError('not a packed callsign')
    call = ''.join(_ALPHABET[code] for code in codes).rstrip('\0')
    if not call or '\0' in call:
        raise ValueError('not a packed callsign')
    return call


def _snr(byte):
    return None if byte == 0x7f else byte - 256 if byte > 127 else byte


def _capabilities(byte):
    return dict(bandwidth=BANDWIDTHS[byte >> 1 & 3], compression=bool(byte & 1), level=byte >> 3 & 3,
                chat=bool(byte & 64))


def _connect(body):
    said = dict(caller=callsign(body[:7]), called=callsign(body[7:14]), **_capabilities(body[14]),
                fast=bool(body[14] & 128), version=body[15])
    if len(body) >= 19:
        said |= dict(snr_db=_snr(body[16]), turnaround_s=(body[17] & 15) / 10, identifier_s=body[18] / 2)
    return said


def _beacon(body):
    said = dict(call=callsign(body[:7]))
    if len(body) > 7:
        said['bandwidth'], said['chat'] = BANDWIDTHS[body[7] >> 1 & 3], bool(body[7] & 128)
        said['answers'] = bool(body[7] & 32) if body[7] & 64 else None
    where = body[9:]
    if len(body) > 8 and body[8] == 1 and len(where) >= 2:
        said['grid'] = _square(where[0] * 24, where[1] * 24, 4)
    elif len(body) > 8 and body[8] == 2 and len(where) >= 4:
        word = int.from_bytes(where[:4], 'big')
        said['grid'] = _square(word >> 13, word & 0x1fff, 6)
    elif len(body) > 8 and body[8] == 3 and len(where) >= 6:
        across, up = int.from_bytes(where[3:6], 'big'), int.from_bytes(where[:3], 'big')
        said['position'] = (round(up / 0xffffff * 180 - 90, 5), round(across / 0xffffff * 360 - 180, 5))
    return said


def _square(across, up, size):
    if across >= 4320 or up >= 4320:
        raise ValueError('not a square')
    pairs = [(across // 240, up // 240, 'A'), (across // 24 % 10, up // 24 % 10, '0'), (across % 24, up % 24, 'a')]
    return ''.join(chr(ord(first) + value) for x, y, first in pairs[:size // 2] for value in (x, y))


def _probe(body):
    return dict(source=callsign(body[:7]), to=callsign(body[7:14]), snr_db=_snr(body[14]),
                bandwidth=BANDWIDTHS[body[15] >> 1 & 3])


def data(payload):
    """A DATA container; ValueError when its fields contradict each other."""
    kind, flags = DATA_KINDS[payload[0] >> 5], payload[0] & 31
    seq, session, at, said = payload[1], payload[2], 3, {}
    if flags & _FRAGMENT:
        place = int.from_bytes(payload[3:5], 'big')
        said, at = dict(offset=place >> 4, last=bool(place & 8)), 5
    body = payload[at:]
    if flags & _PARTIAL:
        size = int.from_bytes(payload[at:at + 2], 'big')
        body = payload[at + 2:at + 2 + size]
        if len(body) != size:
            raise ValueError('a body longer than its frame')
    try:
        if kind == 'CONNECT_REQ':
            said |= _connect(body)
        elif kind == 'BEACON':
            said |= _beacon(body)
        elif kind in ('PROBE', 'PROBE_ACK'):
            said |= _probe(body)
        elif kind == 'DATAGRAM':
            said |= dict(number=session, piece=seq >> 4, last_piece=seq & 15)
            if not seq >> 4:
                said |= dict(source=callsign(body[:7]), type=body[7])
            session = 0
    except IndexError:
        raise ValueError(f'a short {kind} body') from None
    return Container(kind, session, seq, bytes(body), said)


def control(payload):
    kind, session = CONTROL_KINDS[payload[0] >> 6], payload[1] >> 1
    if not session and kind == 'ANSWER':
        return Container('ACCEPT', payload[5], fields=dict(
            level=payload[0] & 3, snr_db=_level(payload[2]), bandwidth=BANDWIDTHS[payload[3] >> 6], version=payload[3] & 63,
            caller_code=payload[4] >> 1, compression=bool(payload[4] & 1), chat=bool(payload[1] & 1),
            fast=bool(payload[2] & 128), turnaround_s=(payload[6] >> 4) / 10, identifier_s=(payload[6] & 15) / 2))
    if not session and kind == 'DISC':
        letters = int.from_bytes(payload[2:7], 'big') | (payload[0] & 3) << 40
        text = bytes(letters >> shift & 127 for shift in range(35, -1, -7)).rstrip(b'\0').decode('ascii')
        if not text or not set(text) <= set(_ALPHABET[1:]):
            raise ValueError('not an identification')
        return Container('IDENT', fields=dict(call=text, more=bool(payload[0] & 32)))
    # A fast session's count has a fourth bit and its n names a room, which only
    # the call that began the session tells; both are shown as they stand.
    said = dict(count=payload[0] >> 3 & 7, tones=bool(payload[0] & 4), level=payload[0] & 3,
                floor=bool(payload[1] & 1), flag=bool(payload[2] & 128), measure=bool(payload[2] & 64),
                snr_db=_level(payload[2]), base=payload[3], bitmap=int.from_bytes(payload[4:6], 'big'),
                slot_tones=bool(payload[6] & 128), missed=payload[6] >> 4 & 7, n=payload[6] & 7)
    return Container(kind, session, fields=said)


def _level(byte):
    value = byte & 63
    return None if value == 0x20 else value - 64 if value > 31 else value


def read(frame):
    """What a received frame says, or ValueError."""
    return (control if frame.control else data)(frame.payload)


# -- writing

def packed(call):
    if not 0 < len(call) <= 9 or not set(call) <= set(_ALPHABET[1:]):
        raise ValueError(f'{call!r} is not a callsign of one to nine characters of A-Z, 0-9, - and /')
    bits = 0
    for letter in call.ljust(9, '\0'):
        bits = bits << 6 | _ALPHABET.index(letter)
    return (bits << 2).to_bytes(CALL_BYTES, 'big')


def caller_code(call):
    return crc32(packed(call)) & 127


def carries(size, capacity, piece=False):
    """Whether a body fits: one byte short of full is the length that cannot be said."""
    extra = PIECE if piece else 0
    return size == capacity - FULL - extra or 0 <= size <= capacity - SHORT - extra


def cut(size, capacity, piece=False):
    """How much of `size` waiting bytes the next frame takes."""
    full = capacity - FULL - (PIECE if piece else 0)
    return full if size >= full else min(size, full - 2)


def data_frame(kind, capacity, body, *, seq=0, session=0, offset=None, last=False):
    flags, place = 0, b''
    if offset is not None:
        flags, place = _FRAGMENT, (offset << 4 | last << 3).to_bytes(2, 'big')
    if not carries(len(body), capacity, offset is not None):
        raise ValueError(f'{len(body)} bytes do not fit a frame of {capacity}')
    if len(body) < capacity - FULL - len(place):
        flags |= _PARTIAL
        body = len(body).to_bytes(2, 'big') + body
    head = bytes((DATA_KINDS.index(kind) << 5 | flags, seq, session))
    return (head + place + body).ljust(capacity, b'\0')


def _whole(value, low, high):
    return min(high, max(low, round(value)))        # ties to even, as the draft has them


def _steps(seconds, step, high):
    return min(high, ceil(round(seconds / step, 6)))


def capabilities(width, *, compression=False, level=0):
    return compression | BANDWIDTHS.index(width) << 1 | level << 3


def connect(caller, called, caps, *, turnaround_s=0., identifier_s=0.):
    return (packed(caller) + packed(called) + bytes((
        caps, PROTOCOL, 0x7f, _steps(turnaround_s, .1, 15), _steps(identifier_s, .5, 255))))


def beacon(call, width, answers, *, grid="", chat=False):
    body = packed(call) + bytes((0x40 | bool(answers) << 5 | BANDWIDTHS.index(width) << 1,))
    if chat:
        body = body[:7] + bytes((body[7] | 128,))
    if grid:
        a, b, c, d, e, f = grid.upper()
        x = (ord(a) - 65) * 240 + int(c) * 24 + ord(e) - 65
        y = (ord(b) - 65) * 240 + int(d) * 24 + ord(f) - 65
        body += b'\x02' + (x << 13 | y).to_bytes(4, 'big')
    return data_frame('BEACON', 24, body)


def probe(source, to, caps, snr_db=None):
    return packed(source) + packed(to) + bytes((0x7f if snr_db is None else _whole(snr_db, -40, 40) & 0xff, caps))


def _reading(snr_db):
    return 0x20 if snr_db is None else _whole(snr_db, -31, 31) & 63


def control_frame(kind, session, *, count=0, tones=False, level=0, floor=False, flag=False, measure=False,
                  snr_db=None, base=0, bitmap=0, slot_tones=False, missed=0, n=0):
    count, missed, n = (min(value, 7) for value in (count, missed, n))
    return bytes((CONTROL_KINDS.index(kind) << 6 | count << 3 | tones << 2 | level,
                  (session & 127) << 1 | floor, flag << 7 | measure << 6 | _reading(snr_db), base,
                  bitmap >> 8, bitmap & 255, slot_tones << 7 | missed << 4 | n))


def acceptance(session, caller, width, *, level=0, snr_db=None, compression=False, turnaround_s=0.,
               identifier_s=0.):
    return bytes((CONTROL_KINDS.index('ANSWER') << 6 | level, 0, _reading(snr_db),
                  BANDWIDTHS.index(width) << 6 | PROTOCOL, caller_code(caller) << 1 | compression, session,
                  _steps(turnaround_s, .1, 15) << 4 | _steps(identifier_s, .5, 15)))
