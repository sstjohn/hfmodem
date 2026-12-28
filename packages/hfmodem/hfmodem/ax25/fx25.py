# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""FX.25: an ordinary AX.25 frame, flags and stuffing included, inside a Reed-Solomon
block (draft 0.01.06). A receiver without it reads the frame as usual.

A block opens with a 64-bit tag that names its code. The tags are Gold codes: the sum
of two 63-bit sequences behind a leading zero.
"""
from __future__ import annotations

from hfmodem.core import reedsolomon

from .hdlc import FLAG, bits_of, bytes_of, framed, frames

TAG_BITS = 64
#: Tags differ in 32 bits or so, and each line error spoils two.
TAG_ERRORS = 8


def _sequence(taps, seed):
    state, out = seed, 0
    for place in range(1, 64):
        out |= (state >> 5 & 1) << place
        state = (state << 1 | sum(state >> tap - 1 & 1 for tap in taps) & 1) & 63
    return out


def tag(code: int) -> int:
    return _sequence((6, 5), 0x3F) ^ _sequence((6, 5, 3, 2), code)


#: Each defined tag's data and check bytes.
CODES = {0x01: (239, 16), 0x02: (128, 16), 0x03: (64, 16), 0x04: (32, 16),
         0x05: (223, 32), 0x06: (128, 32), 0x07: (64, 32), 0x08: (32, 32),
         0x09: (191, 64), 0x0A: (128, 64), 0x0B: (64, 64)}
TAGS = {code: tag(code) for code in CODES}


def block_bits(code: int) -> int:
    return 8 * sum(CODES[code])


def encode(raw: bytes, *, check: int = 16) -> str:
    """The tag and block of the smallest code with `check` check bytes that holds a frame."""
    bits = framed(raw)
    for size, code in sorted((size, code) for code, (size, parity) in CODES.items() if parity == check):
        if len(bits) <= 8 * size:
            break
    else:
        raise ValueError(f'the frame is too long for FX.25 with {check} check bytes')
    data = bytes_of((bits + FLAG * size)[:8 * size])
    return bits_of(TAGS[code].to_bytes(8, 'little') + data + reedsolomon.parity(data, check))


def decode(code: int, bits: str) -> list[bytes]:
    """The frames in the block that followed a tag."""
    fixed = reedsolomon.correct_sent(bytes_of(bits), CODES[code][1])
    return frames(bits_of(fixed[0])) if fixed else []
