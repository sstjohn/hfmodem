# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The 50-bit WSPR message: a callsign, a locator and a power, in three layouts.

    K1ABC FN42 37            a standard callsign
    PJ4/K1ABC 37             a prefix or suffix, and no room for the locator
    <PJ4/K1ABC> FK52UD 37    a hash of the callsign and a six-character locator

The first layout is from Andy Talbot G4JNT, "The WSPR Coding Process" (June 2009). The
other two are described, without their numbers, in appendix B of the WSPR 2.0 User's
Guide (Joe Taylor K1JT, 2010). Their numbers are those of WSJT-X, which every WSPR
station has to share: the suffixes from 60000, two-digit ones 26 further on, the
sixteenth bit told by the power, and the locator with its first letter moved last.
They were checked against messages encoded by WSJT-X 3.0.1.
"""
from __future__ import annotations

import re

from hfmodem.harrier.calls import ALNUM, Calls, aligned, number, standard, unaligned, wspr_hash
from hfmodem.harrier.message import Impossible, Message

BITS = 50
POWERS = tuple(p for p in range(61) if p % 10 in (0, 3, 7))

_SPACED = ALNUM + " "
_TAIL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ "
_CALLS = 37 * 36 * 10 * 27 ** 3
_GRID4 = re.compile(r"[A-R]{2}[0-9]{2}\Z")
_GRID6 = re.compile(r"[A-R]{2}[0-9]{2}[A-X]{2}\Z")
# A prefix is a number under 37 cubed; a suffix, one from here up. Whether it reaches
# the sixteenth bit is told by the power, which then sits two above itself and not one.
_SUFFIX = 60000
_EXTRA = 1 << 15


def _pack_call(call: str) -> int:
    a, b, c, *tail = aligned(call)
    n = (_SPACED.index(a) * 36 + ALNUM.index(b)) * 10 + int(c)
    return n * 27 ** 3 + number("".join(tail), _TAIL)


def _unpack_six(n: int) -> str:
    if n >= _CALLS:
        raise Impossible("a callsign out of range")
    out = []
    for size, alphabet in ((27, _TAIL),) * 3 + ((10, ALNUM), (36, ALNUM), (37, _SPACED)):
        n, digit = divmod(n, size)
        out.append(alphabet[digit])
    return "".join(reversed(out))


def _unpack_call(n: int) -> str:
    call = unaligned(_unpack_six(n))
    if not call:
        raise Impossible("not a callsign")
    return call


def _pack_affix(call: str) -> tuple[str, int]:
    head, _, tail = call.partition("/")
    if standard(tail) and re.fullmatch(r"[A-Z0-9]{1,3}", head):
        return tail, number(head.rjust(3), _SPACED)
    if standard(head) and re.fullmatch(r"[A-Z0-9]", tail):
        return head, _SUFFIX + ALNUM.index(tail)
    if standard(head) and re.fullmatch(r"[1-9][0-9]", tail):
        return head, _SUFFIX + 26 + int(tail)
    raise ValueError(f"{call!r} is not a callsign with a prefix or suffix WSPR can send")


def _unpack_affix(call: str, n: int) -> str:
    if n < 37 ** 3:
        prefix = _spell(n)
        if prefix.strip() and " " not in prefix.strip() and not prefix.endswith(" "):
            return f"{prefix.strip()}/{call}"
    elif 0 <= n - _SUFFIX < 36:
        return f"{call}/{ALNUM[n - _SUFFIX]}"
    elif 36 <= n - _SUFFIX < 126:
        return f"{call}/{n - _SUFFIX - 26}"
    raise Impossible("no such prefix or suffix")


def _spell(n: int) -> str:
    return _SPACED[n // 1369] + _SPACED[n // 37 % 37] + _SPACED[n % 37]


def _pack_grid(grid: str) -> int:
    a, b = (ord(c) - 65 for c in grid[:2])
    return (179 - 10 * a - int(grid[2])) * 180 + 10 * b + int(grid[3])


def _unpack_grid(n: int) -> str:
    if n >= 180 * 180:
        raise Impossible("a locator out of range")
    east, north = 179 - n // 180, n % 180
    return f"{chr(65 + east // 10)}{chr(65 + north // 10)}{east % 10}{north % 10}"


def pack(text: str) -> int:
    """The 50 bits of a message, as one number."""
    words = text.upper().split()
    if len(words) not in (2, 3) or not words[-1].isdigit() or int(words[-1]) not in POWERS:
        raise ValueError(f"{text!r} is not a callsign, a locator and a power in dBm "
                         "ending in 0, 3 or 7, up to 60")
    call, power = words[0], int(words[-1])
    grid = words[1] if len(words) == 3 else ""
    if call.startswith("<") and call.endswith(">") and _GRID6.match(grid) and len(call) <= 14:
        n, m = _pack_call(grid[1:] + grid[0]), wspr_hash(call[1:-1]) * 128 + 63 - power
    elif standard(call) and _GRID4.match(grid):
        n, m = _pack_call(call), _pack_grid(grid) * 128 + 64 + power
    elif "/" in call and not grid:
        base, affix = _pack_affix(call)
        n = _pack_call(base)
        m = affix % _EXTRA * 128 + 65 + power + affix // _EXTRA
    else:
        raise ValueError(f"{text!r} fits none of the three WSPR layouts")
    return n << 22 | m


def unpack(bits: int, calls: Calls) -> Message:
    """Read a message, naming a hashed callsign that `calls` has heard."""
    n, m = bits >> 22, bits & (1 << 22) - 1
    m, kind = m >> 7, (m & 127) - 64
    if kind < 0:
        power = -1 - kind
        six = _unpack_six(n)
        grid = six[-1] + six[:-1]
        if power not in POWERS or not _GRID6.match(grid):
            raise Impossible("no such power or locator")
        name = calls.name(15, m)
        return Message(f"{name} {grid} {power}", "" if name == "<...>" else name[1:-1],
                       grid=grid, power_dbm=power)
    call = _unpack_call(n)
    if kind in POWERS:
        grid = _unpack_grid(m)
        text, power = f"{call} {grid} {kind}", kind
    else:
        high = kind % 10 in (2, 5, 9)
        grid, power = "", kind - 1 - high
        if power not in POWERS:
            raise Impossible("no such power")
        call = _unpack_affix(call, m + _EXTRA * high)
        text = f"{call} {power}"
    return Message(text, call, grid=grid, power_dbm=power)
