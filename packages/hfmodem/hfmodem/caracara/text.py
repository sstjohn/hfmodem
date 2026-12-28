# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The text channel beside the voice: one bit a frame, 112 coded bits for each eight characters.

A message is up to four blocks, sent over and over. A block's 56 bits are a CRC, a last-block
flag, the block's number and eight characters in base 38; the code is rate 1/2.
"""
from __future__ import annotations

import numpy as np

from hfmodem.core.ldpc import AccumulatorCode

ALPHABET = '\0' + '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/'
CHARACTERS, BLOCKS = 8, 4
MESSAGE, BLOCK = 56, 112
_LAST, _INDEX, _TEXT, _SPARE = 8, 9, 11, 53
_ORDER = 37 * np.arange(BLOCK) % BLOCK


def _crc(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc << 1 ^ (0x1d if crc & 0x80 else 0)) & 0xff
    return crc


def encode(text: str, code: AccumulatorCode | None) -> np.ndarray:
    """The message's bits, one to a frame, to be sent in a loop."""
    if code is None:
        return np.ones(BLOCK, np.uint8)     # half the checks fail, so nobody takes it for a message
    symbols = [ALPHABET.index(c) for c in text.upper() if c in ALPHABET[1:]][:CHARACTERS * BLOCKS]
    blocks = [symbols[i:i + CHARACTERS] for i in range(0, len(symbols), CHARACTERS)] or [[]]
    out = []
    for number, block in enumerate(blocks):
        block = block + [0] * (CHARACTERS - len(block))
        last = number == len(blocks) - 1
        packed = 0
        for symbol in block:
            packed = packed * len(ALPHABET) + symbol
        word = _crc(bytes([number | last << 2, *block])) | last << _LAST | number << _INDEX | packed << _TEXT
        coded = np.empty(BLOCK, np.uint8)
        coded[_ORDER] = code.encode([word >> i & 1 for i in range(MESSAGE)])
        out.append(coded)
    return np.concatenate(out)


def _read(bits) -> tuple[int, bool, str] | None:
    word = sum(int(bit) << i for i, bit in enumerate(bits))
    last, number, packed = word >> _LAST & 1, word >> _INDEX & 3, word >> _TEXT & (1 << _SPARE - _TEXT) - 1
    block = []
    for _ in range(CHARACTERS):
        packed, symbol = divmod(packed, len(ALPHABET))
        block.insert(0, symbol)
    if word >> _SPARE or packed or word & 0xff != _crc(bytes([number | last << 2, *block])):
        return None
    return number, bool(last), ''.join(ALPHABET[s] for s in block).split('\0')[0]


def decode(llr, code: AccumulatorCode | None) -> str | None:
    """The message in an over, from each frame's log-likelihood that its bit is zero.

    The over may begin anywhere in the message. Repeats are added together for each length the
    message could have, and the alignments that satisfy the code's checks best are decoded.
    """
    if code is None:
        return None
    llr = np.asarray(llr, float)
    found = {}
    for blocks in range(1, BLOCKS + 1):
        period = blocks * BLOCK
        total = np.bincount(np.arange(len(llr)) % period, llr, period)
        words = total[(np.arange(period)[:, None] + _ORDER) % period]
        words[:, _SPARE:MESSAGE] = 30           # always zero, whatever was received
        fit = code.agreement(words)
        for start in np.argsort(-fit)[:4 * blocks]:
            bits = code.decode(words[start])
            block = None if bits is None else _read(bits)
            if block and block[0] < blocks and block[1] == (block[0] == blocks - 1):
                found.setdefault((blocks, (start - block[0] * BLOCK) % period), {})[block[0]] = (fit[start], block[2])
    whole = [(sum(fit for fit, _ in parts.values()) / blocks, ''.join(parts[i][1] for i in range(blocks)))
             for (blocks, _), parts in found.items() if len(parts) == blocks]
    return max(whole)[1] if whole else None
