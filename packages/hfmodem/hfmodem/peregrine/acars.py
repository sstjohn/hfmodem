# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""An ACARS block, as HFDL carries one: odd parity, a check, and no preamble."""
from __future__ import annotations

from dataclasses import dataclass

from hfmodem.core.crc import crc16

SOH, STX, ETX, ETB, NAK, DEL = 1, 2, 3, 0x17, 0x15, 0x7F
MOST_TEXT = 220


def _parity(p: bytes) -> bytes:
    return bytes(c | (0x80 if c.bit_count() % 2 == 0 else 0) for c in p)


@dataclass(frozen=True)
class Block:
    registration: str
    label: str
    text: str = ""
    block: str = "\0"                 # a digit from an aircraft, a letter from the ground
    ack: str = "\x15"                 # the block it acknowledges
    mode: str = "2"
    number: str = ""                  # the message's, from an aircraft
    flight: str = ""
    more: bool = False
    empty: bool = False               # no text field at all
    good: bool = True

    @property
    def down(self) -> bool:
        return self.block.isdigit()

    def encode(self) -> bytes:
        text = (self.number.ljust(4) + self.flight.ljust(6) if self.down else "") + self.text
        if not text.isascii() or len(text) > MOST_TEXT:
            raise ValueError(f"an ACARS block holds {MOST_TEXT} plain characters")
        if len(self.flight) > 6 or len(self.number) > 4:
            raise ValueError("a flight has at most six characters and a message number four")
        if len(self.label) != 2 or len(self.registration) > 7:
            raise ValueError("an ACARS label has two characters and a registration at most seven")
        body = (self.mode + self.registration.rjust(7, ".") + self.ack + self.label + self.block).encode("ascii")
        body += b"" if self.empty else bytes([STX]) + text.encode()
        body = _parity(body + bytes([ETB if self.more else ETX]))
        return bytes([SOH]) + body + crc16(body, "kermit").to_bytes(2, "little") + bytes([DEL])


def parse(p: bytes) -> Block | None:
    if len(p) < 16 or p[0] & 0x7F != SOH:
        return None
    body = p[1:-1] if p[-1] == DEL else p[1:]
    body, check = body[:-2], body[-2:]
    good = crc16(body, "kermit") == int.from_bytes(check, "little")
    s = bytes(c & 0x7F for c in body).decode("ascii")
    head, end = s[:12], s[-1]
    if ord(end) not in (ETX, ETB) or len(head) < 12:
        return None
    text = s[13:-1]
    block = head[11]
    number = flight = ""
    if block.isdigit() and len(text) >= 10:
        number, flight, text = text[:4], text[4:10], text[10:]
    return Block(head[1:8].lstrip("."), head[9:11], text, block, head[8], head[0], number.rstrip(),
                 flight.rstrip(), ord(end) == ETB, len(s) == 13, good)
