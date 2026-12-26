# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The compressed body of FBB and Winlink B2F mail.

A body is a CRC-16 and a 32-bit text size, both low byte first, then code bits,
most significant bit first. Each symbol is one byte of text or the length of a
copy from the last `WINDOW` bytes, a copy's distance following it. Symbols go in a
prefix code that both ends adapt alike after every one; distances in a fixed one.

`decompress` takes input off the air. It returns the declared number of bytes
or raises `LzhufError`, and never holds more than it has decoded.
"""
from __future__ import annotations

from binascii import crc_hqx
from bisect import bisect_right

#: Bytes of history a copy may reach into. FBB's own programs use 4096; the CRC
#: covers the compressed bytes, so it does not reveal a mismatch.
WINDOW = 2048

#: The largest text `decompress` will produce.
MAX_MESSAGE = 4 << 20

_LONGEST = 60
_SHORTEST = 3
_COPY = 256 - _SHORTEST             # a copy's symbol, less its length
_SYMBOLS = _COPY + _LONGEST + 1
_TOP = 2 * _SYMBOLS - 2
_FULL = 1 << 15
_HISTORY = b" " * (WINDOW - _LONGEST)

# No symbol's code passes 21 bits: weights grow at least as the Fibonacci
# numbers on the way up, and the top stops at 32768. With 14 bits of distance,
# a symbol begun inside the body ends inside this much padding.
_PADDING = bytes(8)


class LzhufError(ValueError):
    """A compressed body that cannot be decoded faithfully."""


def crc16(data: bytes) -> int:
    """CRC-16/XMODEM."""
    return crc_hqx(data, 0)


def _distance_codes() -> list[str]:
    codes, code = [], 0
    for length, count in enumerate((1, 3, 8, 12, 24, 16), 3):
        codes += (f"{c:0{length}b}" for c in range(code, code + count))
        code = code + count << 1
    return codes


_DISTANCE = _distance_codes()
#: (distance // 64, code length) for each value of the next eight bits.
_DISTANCE_AT = [(upper, len(code)) for upper, code in enumerate(_DISTANCE)
                for _ in range(1 << 8 - len(code))]


class _Model:
    """The adaptive code: a row of items in order of weight.

    Items below `_SYMBOLS` are symbols. Item `_SYMBOLS + p` is the junction over
    places 2p and 2p + 1 and weighs what they do together. `place` inverts `item`.
    """

    def __init__(self) -> None:
        self._fill(list(range(_SYMBOLS)), [1] * _SYMBOLS)

    def _fill(self, item: list[int], weight: list[float]) -> None:
        weight.append(float("inf"))     # ends every search for the last equal weight
        for p in range(_SYMBOLS - 1):
            pair = weight[2 * p] + weight[2 * p + 1]
            at = bisect_right(weight, pair)
            weight.insert(at, pair)
            item.insert(at, _SYMBOLS + p)
        self.item, self.weight = item, weight
        self.place = [0] * len(item)
        for at, it in enumerate(item):
            self.place[it] = at

    def _rebuild(self) -> None:
        row = [(it, w + 1 >> 1) for it, w in zip(self.item, self.weight) if it < _SYMBOLS]
        self._fill([it for it, _ in row], [w for _, w in row])

    def count(self, symbol: int) -> None:
        if self.weight[_TOP] == _FULL:
            self._rebuild()
        item, weight, place = self.item, self.weight, self.place
        it, at = symbol, -1
        while at != _TOP:
            at = place[it]
            w = weight[at]
            if weight[at + 1] == w:
                last = bisect_right(weight, w, at + 1) - 1
                other = item[at] = item[last]
                place[other] = at
                item[last] = it
                place[it] = at = last
            weight[at] = w + 1
            it = _SYMBOLS + (at >> 1)

    def code(self, symbol: int) -> str:
        bits, at = "", self.place[symbol]
        while at != _TOP:
            bits = "01"[at & 1] + bits
            at = self.place[_SYMBOLS + (at >> 1)]
        return bits


def _longest_match(text: bytes, at: int) -> tuple[int, int]:
    """(length, distance) of the longest earlier copy of what starts at `at`,
    the nearest if several; length 0 if there is none worth sending."""
    limit = min(_LONGEST, len(text) - at)
    low = at - len(_HISTORY)
    length = distance = 0
    want = _SHORTEST
    while want <= limit:
        found = text.rfind(text[at:at + want], low, at + want - 1)
        if found < 0:
            break
        while want < limit and text[found + want] == text[at + want]:
            want += 1
        length, distance = want, at - found
        want += 1
    return length, distance


def compress(data: bytes) -> bytes:
    """`data` as a compressed body."""
    text = _HISTORY + data
    model = _Model()
    bits = []
    at = len(_HISTORY)
    while at < len(text):
        length, distance = _longest_match(text, at)
        symbol = _COPY + length if length else text[at]
        bits.append(model.code(symbol))
        model.count(symbol)
        if length:
            upper, lower = divmod(distance - 1, 64)
            bits.append(f"{_DISTANCE[upper]}{lower:06b}")
        at += length or 1
    code = "".join(bits)
    size = (len(code) + 7) // 8
    body = len(data).to_bytes(4, "little")
    if code:
        body += int(code.ljust(8 * size, "0"), 2).to_bytes(size, "big")
    return crc16(body).to_bytes(2, "little") + body


def decompress(blob: bytes, expected_size: int | None = None) -> bytes:
    """The text of a compressed body.

    `expected_size` is the size its proposal gave, where there was one.
    """
    if len(blob) < 6:
        raise LzhufError(f"compressed body of {len(blob)} bytes is too short")
    stated, computed = int.from_bytes(blob[:2], "little"), crc16(blob[2:])
    if stated != computed:
        raise LzhufError(f"CRC mismatch: body says {stated:04x}, computed {computed:04x}")
    size = int.from_bytes(blob[2:6], "little")
    if expected_size is not None and size != expected_size:
        raise LzhufError(f"body declares {size} bytes, {expected_size} were proposed")
    if size > MAX_MESSAGE:
        raise LzhufError(f"body declares {size} bytes, over the limit of {MAX_MESSAGE}")

    code = blob[6:] + _PADDING
    end, bit = 8 * (len(blob) - 6), 0
    out = bytearray(_HISTORY)
    full = len(out) + size
    model = _Model()
    while len(out) < full:
        item = model.item
        symbol = item[_TOP]
        while symbol >= _SYMBOLS:
            symbol = item[2 * (symbol - _SYMBOLS) + (code[bit >> 3] >> (~bit & 7) & 1)]
            bit += 1
        model.count(symbol)
        if symbol < 256:
            if bit > end:
                break
            out.append(symbol)
            continue
        ahead = int.from_bytes(code[bit >> 3:(bit >> 3) + 3], "big") << (bit & 7) & 0xFFFFFF
        upper, used = _DISTANCE_AT[ahead >> 16]
        bit += used + 6
        if bit > end:
            break
        distance = (upper << 6 | ahead >> 18 - used & 63) % WINDOW + 1
        if distance > len(out):
            raise LzhufError(f"copy from {distance} bytes back, before the history begins")
        length = symbol - _COPY
        start = len(out) - distance
        piece = out[start:start + length]
        if distance < length:
            piece = (piece * (length // distance + 1))[:length]
        out += piece
    if bit > end:
        raise LzhufError(f"code ends after {len(out) - len(_HISTORY)} of {size} bytes")
    return bytes(out[len(_HISTORY):full])
