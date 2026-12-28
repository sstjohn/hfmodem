# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""AX.25 on the wire: flags, bit stuffing and NRZI (AX.25 2.2 sections 3.1 to 3.8).

Bits are text of '0' and '1' in the order they are sent, least significant bit of
each byte first.
"""
from __future__ import annotations

from .frame import check_fcs, with_fcs

FLAG = '01111110'
#: Seven ones in a row end whatever was being sent.
ABORT = '1111111'
#: Two addresses, a control byte and the check: 17 bytes, before any stuffing.
LEAST_BITS = 17 * 8


def bits_of(data: bytes) -> str:
    return ''.join(f'{byte:08b}'[::-1] for byte in data)


def bytes_of(bits: str) -> bytes:
    """Whole bytes; a part of one at the end is dropped."""
    count = len(bits) // 8
    return int('0' + bits[:8 * count][::-1], 2).to_bytes(count, 'little')


def stuffed(raw: bytes) -> str:
    """A frame's bits between its flags, check included."""
    return bits_of(with_fcs(raw)).replace('11111', '111110')


def framed(raw: bytes) -> str:
    return FLAG + stuffed(raw) + FLAG


def unstuffed(bits: str) -> bytes | None:
    """The bytes between two flags, check included, or None where no frame has such bits."""
    if len(bits) < LEAST_BITS or '111111' in bits:
        return None
    clear = bits.replace('111110', '11111')
    return None if len(clear) % 8 else bytes_of(clear)


def read(bits: str) -> bytes | None:
    """The frame between two flags, if its check and its addresses are good."""
    wire = unstuffed(bits)
    try:
        return None if wire is None else check_fcs(wire)
    except ValueError:
        return None


def frames(bits: str) -> list[bytes]:
    """Every good frame between flags in a run of bits."""
    return [frame for part in bits.split(FLAG) if (frame := read(part)) is not None]


def nrzi(bits: str, level: int = 1) -> str:
    """Line levels: a zero changes the level and a one keeps it."""
    out = []
    for bit in bits:
        level ^= bit == '0'
        out.append('1' if level else '0')
    return ''.join(out)
