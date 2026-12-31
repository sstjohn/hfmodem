# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Call and locator in a tail-biting code word, most significant bit first."""
from __future__ import annotations

import numpy as np

from hfmodem.core.fec import ConvCode, viterbi_decode
from hfmodem.core.locator import GRID

_DIGITS = '0123456789'
_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
_ALPHABETS = (' ' + _DIGITS + _LETTERS, _DIGITS + _LETTERS, _DIGITS, *[' ' + _LETTERS] * 3)
# 133 and 171 octal with the oldest bit first. ConvCode counts from the newest.
_CODE = ConvCode(7, (0o155, 0o117))


def _crc(info: int) -> int:
    crc = 0
    for i in reversed(range(43)):
        feedback = ((crc >> 10) ^ (info >> i)) & 1
        crc = ((crc << 1) & 0x7ff) ^ (0x385 if feedback else 0)
    return crc ^ 0x5a5


def pack_call(call: str) -> int:
    call = call.upper()
    if len(call) > 2 and call[2] in _DIGITS:
        aligned = call
    else:
        aligned = ' ' + call
    if not call or ' ' in call or len(aligned) > 6:
        raise ValueError('invalid callsign')
    number = 0
    for alphabet, char in zip(_ALPHABETS, aligned.ljust(6), strict=True):
        number = number * len(alphabet) + alphabet.index(char)
    return number


def pack_grid(grid: str | None) -> int:
    square = 32400
    if grid is not None:
        grid = grid.upper()
        if len(grid) != 4 or not GRID.fullmatch(grid):
            raise ValueError('expected a four-character locator')
        square = (_LETTERS.index(grid[0]) * 18 + _LETTERS.index(grid[1])) * 100 + int(grid[2:])
    return square


def encode(call: str, grid: str | None = None) -> np.ndarray:
    info = pack_call(call) << 15 | pack_grid(grid)
    word = info << 11 | _crc(info)
    bits = np.array([word >> i & 1 for i in reversed(range(54))], np.uint8)
    return _CODE.encode(np.r_[bits[-6:], bits], terminate=False)[12:]


def decode(soft) -> tuple[str, str | None] | None:
    """Read the middle lap of a circular trellis, positive for a zero bit."""
    bits = viterbi_decode(np.tile(soft, 3), _CODE, terminated=False)[54:108]
    word = sum(int(bit) << i for i, bit in enumerate(bits[::-1]))
    info = word >> 11
    number, square = divmod(info, 1 << 15)
    if _crc(info) != word & 0x7ff or square > 32400:
        return None
    call = unpack_call(number)
    return (call, unpack_grid(square)) if call else None


def unpack_call(number: int) -> str | None:
    call = ''
    for alphabet in reversed(_ALPHABETS):
        number, i = divmod(number, len(alphabet))
        call = alphabet[i] + call
    if number or ' ' in call.strip():
        return None
    return call.strip()


def unpack_grid(square: int) -> str | None:
    pair, digits = divmod(square, 100)
    return None if square == 32400 else f'{_LETTERS[pair // 18]}{_LETTERS[pair % 18]}{digits:02d}'
