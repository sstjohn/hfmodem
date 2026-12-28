# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""IL2P: an AX.25 frame scrambled and sent in Reed-Solomon blocks (draft 0.6).

Bits are text of '0' and '1' as sent, most significant bit of each byte first. The
trailing check is always sent. A receiver cannot tell beforehand whether one follows,
so `Reader` hands over a frame without it only where the blocks came through clean
enough to stand alone.
"""
from __future__ import annotations

from hfmodem.core import reedsolomon
from hfmodem.core.crc import crc16

from .frame import parse

SYNC = 0xF15E48
SYNC_BITS = 24
SYNC_ERRORS = 1
HEADER, HEADER_CHECK, BLOCK_CHECK, BLOCK = 13, 2, 16, 239
HEADER_BITS = 8 * (HEADER + HEADER_CHECK)
CHECK_BITS = 32
#: Reserved in draft 0.6. Receivers built to earlier drafts expect the shorter block
#: checks those allowed unless it is set.
SIXTEEN = 0x80
PID = {0x3: 0x01, 0x4: 0x06, 0x5: 0x07, 0x6: 0x08, 0xB: 0xCC, 0xC: 0xCD, 0xD: 0xCE, 0xE: 0xCF, 0xF: 0xF0}
#: The unnumbered control bytes by opcode: SABM, DISC, DM, UA, FRMR, UI, XID and TEST.
UNNUMBERED = (0x2F, 0x43, 0x0F, 0x63, 0x87, 0x03, 0xAF, 0xE3)
UI = 5


def bits_of(data: bytes) -> str:
    return ''.join(f'{byte:08b}' for byte in data)


def bytes_of(bits: str) -> bytes:
    count = len(bits) // 8
    return int('0' + bits[:8 * count], 2).to_bytes(count, 'big')


def _scrambler(data: bytes, back: bool) -> bytes:
    """x^9 + x^4 + 1, begun afresh with its register full of ones."""
    past, out = 0x1FF, 0
    for place in range(8 * len(data) - 1, -1, -1):
        bit = int.from_bytes(data, 'big') >> place & 1
        made = bit ^ past >> 3 & 1 ^ past >> 8 & 1
        out = out << 1 | made
        past = (past << 1 | (bit if back else made)) & 0x1FF
    return out.to_bytes(len(data), 'big')


def scrambled(data: bytes) -> bytes:
    return _scrambler(data, False)


def unscrambled(data: bytes) -> bytes:
    return _scrambler(data, True)


def _codeword(nibble: int) -> int:
    a, b, c, d = (nibble >> i & 1 for i in range(4))
    return nibble | (a ^ c ^ d) << 4 | (a ^ b ^ d) << 5 | (a ^ b ^ c) << 6


HAMMING = tuple(_codeword(n) for n in range(16))
UNHAMMING = tuple(min(range(16), key=lambda n: (HAMMING[n] ^ word).bit_count()) for word in range(128))


def _spread(head: bytearray, first: int, width: int, value: int, bit: int) -> None:
    for i in range(width):
        head[first + i] |= (value >> width - 1 - i & 1) << bit


def _gathered(head: bytes, first: int, width: int, bit: int) -> int:
    return int(''.join(str(head[first + i] >> bit & 1) for i in range(width)), 2)


def _translated(raw: bytes) -> tuple[bytes, bytes] | None:
    """A type 1 header and what follows it, or None where the header cannot say it all."""
    frame = parse(raw)
    if len(frame.addresses) != 2:
        return None
    to, sender = frame.addresses
    control, final, command = frame.control, frame.control >> 4 & 1, to[6] >> 7
    if control & 1 == 0:
        field, code = final << 6 | control >> 5 << 3 | control >> 1 & 7, None
    elif control & 3 == 1:
        field, code = final << 6 | control >> 5 << 3 | command << 2 | control >> 2 & 3, 0
    elif control & 0xEF in UNNUMBERED:
        field, code = final << 6 | UNNUMBERED.index(control & 0xEF) << 3 | command << 2, 1
    else:
        return None
    if frame.pid is not None:
        code = next((short for short, pid in PID.items() if pid == frame.pid), None)
        if code is None:
            return None
    head = bytearray((c >> 1) - 0x20 for c in to[:6] + sender[:6])
    head.append((to[6] >> 1 & 15) << 4 | sender[6] >> 1 & 15)
    head[0] |= (control & 0xEF == 3) << 6
    _spread(head, 1, 4, code, 6)
    _spread(head, 5, 7, field, 6)
    head[1] |= 0x80
    head = bytes(head)
    return (head, frame.info) if _addressed(head) + frame.info == raw else None


def _addressed(head: bytes) -> bytes:
    """The AX.25 bytes ahead of the information field that a type 1 header stands for."""
    code, field = _gathered(head, 1, 4, 6), _gathered(head, 5, 7, 6)
    ui, final = head[0] >> 6 & 1, field >> 6 << 4
    if code == 0:
        control, command = (field >> 3 & 7) << 5 | final | (field & 3) << 2 | 1, field >> 2 & 1
    elif code == 1 or ui:
        control, command = UNNUMBERED[field >> 3 & 7] | final, field >> 2 & 1
        if ui != (field >> 3 & 7 == UI):
            raise ValueError('an IL2P header that contradicts itself')
    else:
        control, command = (field >> 3 & 7) << 5 | final | (field & 7) << 1, 1
    calls = bytes((c & 0x3F) + 0x20 << 1 for c in head[:12])
    ends = bytes((0x60 | command << 7 | head[12] >> 4 << 1, 0x60 | (1 - command) << 7 | (head[12] & 15) << 1 | 1))
    pid = b'' if code < 2 else bytes([PID[code]]) if code in PID else None
    if pid is None:
        raise ValueError('an IL2P protocol number with no meaning yet')
    return calls[:6] + ends[:1] + calls[6:] + ends[1:] + bytes([control]) + pid


def _sizes(count: int) -> list[int]:
    blocks = -(-count // BLOCK)
    return [count // blocks + (i < count % blocks) for i in range(blocks)] if count else []


def payload_bits(count: int) -> int:
    return 8 * (count + BLOCK_CHECK * len(_sizes(count)))


def _coded(data: bytes, check: int) -> bytes:
    sent = scrambled(data)
    return sent + reedsolomon.parity(sent, check, first=0)


def encode(raw: bytes) -> str:
    """The sync word, blocks and trailing check of a frame."""
    head, body = _translated(raw) or (bytes(HEADER), raw)
    if len(body) > 1023:
        raise ValueError('an IL2P frame carries at most 1023 bytes')
    head = bytearray(head)
    head[0] |= SIXTEEN
    _spread(head, 2, 10, len(body), 7)
    wire, at = SYNC.to_bytes(3, 'big') + _coded(bytes(head), HEADER_CHECK), 0
    for size in _sizes(len(body)):
        wire += _coded(body[at:at + size], BLOCK_CHECK)
        at += size
    crc = crc16(raw)
    return bits_of(wire + bytes(HAMMING[crc >> shift & 15] for shift in (12, 8, 4, 0)))


class Reader:
    """One frame after its sync word, from bits as they come."""

    def __init__(self, exact: bool):
        #: Whether the sync word came without an error.
        self.exact = exact
        self.head = None
        self.fixed = 0
        self.needs = HEADER_BITS

    def header(self, bits: str) -> bool:
        """Take the header; `needs` is then every bit up to the end of the check."""
        got = reedsolomon.correct_sent(bytes_of(bits[:HEADER_BITS]), HEADER_CHECK, first=0)
        if got is None:
            return False
        self.head, self.fixed = unscrambled(got[0]), got[1]
        if self.head[1] >> 7:
            try:
                parse(_addressed(self.head))
            except ValueError:
                return False
        self.count = _gathered(self.head, 2, 10, 7)
        self.needs = HEADER_BITS + payload_bits(self.count) + CHECK_BITS
        return True

    def frame(self, bits: str) -> bytes | None:
        at, body, spare = HEADER_BITS, b'', self.exact and not self.fixed
        for size in _sizes(self.count):
            end = at + 8 * (size + BLOCK_CHECK)
            got = reedsolomon.correct_sent(bytes_of(bits[at:end]), BLOCK_CHECK, first=0)
            if got is None:
                return None
            spare = spare and got[1] <= BLOCK_CHECK // 4
            body += unscrambled(got[0])
            at = end
        raw = (_addressed(self.head) if self.head[1] >> 7 else b'') + body
        try:
            parse(raw)
        except ValueError:
            return None
        sent = bytes_of(bits[at:at + CHECK_BITS])
        crc = 0
        for word in sent:
            crc = crc << 4 | UNHAMMING[word & 0x7F]
        return raw if spare or len(sent) == 4 and crc == crc16(raw) else None
