# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Callsigns: the standard form both modes pack, and the hashes that stand for the rest.

The FT8 hash is from appendix A of Franke, Somerville and Taylor, "The FT4 and FT8
Communication Protocols", QEX, July/August 2020. The WSPR hash is Bob Jenkins's
lookup3 ("Hash Functions for Hash Table Lookup", 2006); its seed, 146, and its 15 bits
are those of WSJT-X, as are the forms 3DA0 and 3X callsigns are sent in.
"""
from __future__ import annotations

import re
import struct

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NAME = " " + ALNUM + "/"

_STANDARD = re.compile(r"(?=.?[A-Z])[A-Z0-9]?[A-Z0-9][0-9][A-Z]{0,3}\Z")
_WSPR_SEED = 146
_MASK = 0xFFFFFFFF


def _shortened(call: str) -> str:
    """3DA0 and 3X have no digit third, so 3D0 and Q, which no station has, stand for them."""
    if re.match(r"3DA0[A-Z]", call):
        return "3D0" + call[4:]
    if re.match(r"3X[A-Z][0-9]", call):
        return "Q" + call[2:]
    return "" if re.match(r"3D0|Q[A-Z]", call) else call


def standard(call: str) -> bool:
    """One or two characters with a letter among them, a digit, and up to three letters,
    or a callsign of Eswatini or Guinea that can stand for one."""
    return bool(_STANDARD.match(_shortened(call)))


def aligned(call: str) -> str:
    """A standard callsign in six characters, its digit third."""
    call = _shortened(call)
    return (call if call[2:3].isdigit() else " " + call).ljust(6)


def unaligned(six: str) -> str:
    """The callsign that `aligned` puts in these six characters, or "" if none does."""
    call = re.sub(r"^Q(?=[A-Z])", "3X", re.sub(r"^3D0", "3DA0", six.strip()))
    return call if standard(call) and aligned(call) == six else ""


def number(text: str, alphabet: str) -> int:
    n = 0
    for c in text:
        n = n * len(alphabet) + alphabet.index(c)
    return n


def ft8_hash(call: str, width: int = 22) -> int:
    n = number(call.ljust(11), NAME)
    return (n * 47055833459 & (1 << 64) - 1) >> 64 - width


def wspr_hash(call: str) -> int:
    a, b, c = (0xDEADBEEF + len(call) + _WSPR_SEED + word & _MASK
               for word in struct.unpack("<3I", call.encode("ascii").ljust(12, b"\0")))

    def mixed(x: int, y: int, turn: int) -> int:
        return (x ^ y) - (y << turn & _MASK | y >> 32 - turn) & _MASK

    c = mixed(c, b, 14)
    a = mixed(a, c, 11)
    b = mixed(b, a, 25)
    c = mixed(c, b, 16)
    a = mixed(a, c, 4)
    b = mixed(b, a, 14)
    return mixed(c, b, 24) & 0x7FFF


class Calls:
    """The callsigns heard in full, to put names to the hashes that stand for them."""

    def __init__(self, *known: str) -> None:
        self._by_hash: dict[tuple[int, int], str] = {}
        for call in known:
            self.learn(call)

    def learn(self, call: str) -> None:
        full = ft8_hash(call)
        for width in (10, 12, 22):
            self._by_hash[width, full >> 22 - width] = call
        self._by_hash[15, wspr_hash(call)] = call

    def name(self, width: int, value: int) -> str:
        """The callsign for an FT8 hash of 10, 12 or 22 bits, or WSPR's of 15, in brackets."""
        return f"<{self._by_hash.get((width, value), '...')}>"
