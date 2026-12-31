# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The 50-bit fast link setup message."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np

BITS = 50
REQUEST, CONFIRM, TERMINATE, ASYNC_REQUEST = range(4)
TYPES = {REQUEST: "request", CONFIRM: "confirm", TERMINATE: "terminate",
         ASYNC_REQUEST: "async request"}
THIS_CHANNEL = 63
DWELL_S = 1.35

_FIELDS = (("protocol", 3), ("reserved", 2), ("to", 10), ("frm", 10), ("flag_a", 1),
           ("flag_b", 1), ("type", 3), ("channel", 6), ("argument", 6))


@dataclass(frozen=True)
class Pdu:
    to: int
    frm: int
    type: int = REQUEST
    argument: int = 0
    channel: int = THIS_CHANNEL
    flag_a: int = 0
    flag_b: int = 0
    reserved: int = 0
    protocol: int = 1


def crc8(bits) -> int:
    r = 0
    for b in bits:
        r = (r << 1) ^ (0x9B if (r >> 7) ^ int(b) else 0)
        r &= 0xFF
    return r


def _bits(value: int, width: int) -> list[int]:
    return [value >> i & 1 for i in range(width - 1, -1, -1)]


def _value(bits) -> int:
    return int("".join(str(int(b)) for b in bits), 2)


def encode(pdu: Pdu) -> np.ndarray:
    out: list[int] = []
    for name, width in _FIELDS:
        value = getattr(pdu, name)
        if not 0 <= value < 1 << width:
            raise ValueError(f"{name} {value} does not fit in {width} bits")
        out += _bits(value, width)
    return np.array(out + _bits(crc8(out), 8), dtype=np.uint8)


def decode(bits) -> Pdu | None:
    """The message, or None if its check fails, as a scrambled one's does."""
    if len(bits) != BITS or crc8(bits[:-8]) != _value(bits[-8:]):
        return None
    at, fields = 0, {}
    for name, width in _FIELDS:
        fields[name] = _value(bits[at:at + width])
        at += width
    return Pdu(**fields)


def scanning_call(to: int, frm: int, channels: int, *, every_s: float = 1.0,
                  **fields) -> list[Pdu]:
    """What reaches a station scanning ``channels``: requests for as long as it
    may be away, then the one that ends the call. Bursts that take less than a
    second say so in ``every_s``."""
    if channels < 1:
        raise ValueError("a scan has at least one channel")
    n = ceil(round(DWELL_S * channels / every_s, 6)) if channels > 1 else 0
    return [Pdu(to, frm, ASYNC_REQUEST, **fields)] * n + [Pdu(to, frm, REQUEST, **fields)]
