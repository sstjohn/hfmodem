# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The 120-bit OHFD message: a callsign, a locator, a power, a count and one of eight payloads.

    K1ABC FN42AB 23dBm #3 caps=QRP,SOTA tag=HELLO     a beacon
    K1ABC-7 FN42AB 23dBm text=US3186                  six characters of text
    K1ABC-11 FN42AB 10dBm balloon alt=12360 temp=-52  a balloon, or another payload by name

Only the callsign is needed. A field that is missing or not known is left out.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from string import ascii_uppercase, digits

from hfmodem.harrier.calls import NAME, number
from hfmodem.harrier.message import Impossible, Message

BITS = 120
#: The characters of a tag or a text, in the order they are numbered.
TEXT = ascii_uppercase.join((" " + digits, "/-+.?!:#@*=_()[]<>,;^$%&'\"~"))
#: The powers a message can state: 1 uW to 1 kW in steps ending in 0, 3 and 7.
POWERS_DBM = tuple(sorted(-n for n in range(1, 31) if n % 10 in (0, 3, 7))) + tuple(
    n for n in range(61) if n % 10 in (0, 3, 7))
#: The characters of a text that go in one message.
PIECE = 6
CAPS = ("QRP", "POTA", "SOTA", "IGATE", "BBS", "WINLINK", "WIDE", "SPOTTER")

_NO_GRID, _NO_POWER = (1 << 25) - 1, 31
_GRIDS = 18 ** 2 * 10 ** 2 * 24 ** 2
_GRID = re.compile(r"[A-R]{2}[0-9]{2}(?:[A-X]{2})?\Z")
_CALL = re.compile(r"([A-Z0-9/]{2,11})(?:-([0-9]|1[0-5]))?\Z")
_POWER = re.compile(r"(-?[0-9]+)(?:DBM)?\Z")
_LAST = re.compile(r"\s(TAG|TEXT)=(.*)\Z")


@dataclass(frozen=True)
class _Field:
    """A number counted in steps from `least`. `unknown` is the count that stands for none."""
    name: str
    bits: int
    least: float = 0
    step: float = 1
    unknown: int | None = None
    most: int | None = None

    @property
    def missing(self) -> int:
        return self.unknown or 0

    def pack(self, value: str) -> int:
        top = self.most or (1 << self.bits) - 1 - (self.unknown is not None)
        n = round((float(value) - self.least) / self.step)
        if not 0 <= n <= top:
            raise ValueError(f"{self.name} is {self.least:g} to {self.least + top * self.step:g}")
        return n

    def spell(self, n: int) -> str:
        if self.most is not None and n > self.most:
            raise Impossible(f"no such {self.name}")
        return f"{round(self.least + n * self.step, 3):.10g}"


class _Caps(_Field):
    def pack(self, value: str) -> int:
        named = value.split(",")
        if unknown := set(named) - set(CAPS):
            raise ValueError(f"{', '.join(sorted(unknown))}: not among {', '.join(CAPS)}")
        return sum(1 << CAPS.index(cap) for cap in set(named))

    def spell(self, n: int) -> str:
        return ",".join(cap for k, cap in enumerate(CAPS) if n >> k & 1)


class _Hex(_Field):
    def pack(self, value: str) -> int:
        n = int(value, 16)
        if not 0 <= n < 1 << self.bits:
            raise ValueError(f"{self.name} is {self.bits} bits")
        return n

    def spell(self, n: int) -> str:
        return f"{n:0{(self.bits + 3) // 4}X}"


class _Text(_Field):
    def pack(self, value: str) -> int:
        size = self.bits // 6
        if len(value) > size or set(value) - set(TEXT):
            raise ValueError(f"{self.name} is up to {size} of {TEXT.strip()}")
        return number(value.ljust(size), TEXT)

    def spell(self, n: int) -> str:
        return "".join(TEXT[n >> at & 63] for at in range(self.bits - 6, -1, -6)).rstrip()


_CAPS = _Caps("caps", 8)
_CALL_ON = _Field("", 16)
#: Each payload's name and fields. A beacon, a text and a long callsign are told without the name.
SCHEMAS = (
    ("beacon", (_CAPS, _Text("tag", 30))),
    ("balloon", (_Field("sub", 7, unknown=127, most=99), _Field("alt", 10, step=30, unknown=1023),
                 _Field("temp", 7, -64, unknown=127), _Field("volts", 6, 1.8, .06, unknown=63),
                 _Field("speed", 5, step=5, unknown=31), _Field("fix", 1), _Field("status", 2))),
    ("weather", (_Field("volts", 7, step=.2, unknown=127), _Field("temp", 7, -45, unknown=127),
                 _Field("hpa", 7, 920, unknown=127), _Field("humidity", 6, step=2, unknown=63, most=50),
                 _Field("wind", 5, step=2, unknown=31), _Field("alarm", 6))),
    ("telemetry", (*(_Field(c, 8) for c in "abcd"), _Field("bits", 6))),
    ("text", (_Field("category", 2), _Text("text", 36))),
    ("compound", (_CALL_ON, _CAPS, _Field("aux", 14))),
    ("position", (_Field("lat", 7), _Field("lon", 7), _Field("course", 6, step=5.625), _Field("speed", 6),
                  _Field("volts", 6, 1.8, .06), _Field("temp", 6, -64, 2))),
    ("raw", (_Hex("bits", 38),)),
)
_BEACON, _TEXT, _COMPOUND = 0, 4, 5
_NAMES = {name.upper(): n for n, (name, _) in enumerate(SCHEMAS)}


def _pack_grid(grid: str) -> int:
    n = 0
    for c, (size, first) in zip(grid.ljust(6, "M"), ((18, "A"), (18, "A"), (10, "0"), (10, "0"), (24, "A"), (24, "A"))):
        n = n * size + ord(c) - ord(first)
    return n


def _unpack_grid(n: int) -> str:
    if n >= _GRIDS:
        raise Impossible("a locator out of range")
    out = []
    for size, first in ((24, "A"), (24, "A"), (10, "0"), (10, "0"), (18, "A"), (18, "A")):
        n, digit = divmod(n, size)
        out.append(chr(ord(first) + digit))
    return "".join(reversed(out))


def _spell_call(n: int, size: int) -> str:
    if n >= len(NAME) ** size:
        raise Impossible("a callsign out of range")
    letters = "".join(NAME[n // len(NAME) ** at % len(NAME)] for at in range(size - 1, -1, -1)).rstrip()
    if " " in letters:
        raise Impossible("a space in a callsign")
    return letters


def pack(text: str) -> int:
    """The 120 bits of a message, as one number."""
    text, given = text.upper().strip(), {}
    if last := _LAST.search(text):
        text, given = text[:last.start()], {last[1]: last[2]}
    first, *words = text.split() or [""]
    named = _CALL.match(first)
    if not named:
        raise ValueError(f"{first!r} is not a callsign of 2 to 11 characters, with -0 to -15 after it or not")
    call, ssid = named[1], int(named[2] or 0)
    grid, power, count = _NO_GRID, _NO_POWER, 0
    schema = _TEXT if "TEXT" in given else _COMPOUND if len(call) > 8 else _BEACON
    for word in words:
        if _GRID.match(word):
            grid = _pack_grid(word)
        elif dbm := _POWER.match(word):
            power = min(range(len(POWERS_DBM)), key=lambda n: abs(POWERS_DBM[n] - int(dbm[1])))
        elif re.fullmatch(r"#[0-7]", word):
            count = int(word[1])
        elif word in _NAMES:
            schema = _NAMES[word]
        elif "=" in word:
            key, value = word.split("=", 1)
            given[key] = value
        else:
            raise ValueError(f"{word!r} is not a locator, a power, a count from #0 to #7 or a payload")
    if len(call) > 8 and schema != _COMPOUND:
        raise ValueError(f"{call} is longer than 8 characters, which leaves no room for a payload")
    name, fields = SCHEMAS[schema]
    bits = number(call[:8].ljust(8), NAME)
    for value, width in ((ssid, 4), (grid, 25), (power, 5), (count, 3), (schema, 3)):
        bits = bits << width | value
    for field in fields:
        value = given.pop(field.name.upper(), None)
        n = (number(call[8:].ljust(3), NAME) if field is _CALL_ON
             else field.missing if value is None else field.pack(value))
        bits = bits << field.bits | n
    if given:
        raise ValueError(f"a {name} has no {', '.join(given).lower()}")
    return bits


def ssid(bits: int) -> int:
    return bits >> 74 & 15


def payload(bits: int) -> tuple[int, dict[str, str]]:
    """Which of `SCHEMAS` a message has, and what its known fields say, by name."""
    schema, left, said = bits >> 38 & 7, 38, {}
    for field in SCHEMAS[schema][1]:
        left -= field.bits
        n = bits >> left & (1 << field.bits) - 1
        if field is not _CALL_ON and (n != field.missing or field.name == "text"):
            said[field.name] = field.spell(n)
    return schema, said


def unpack(bits: int) -> Message:
    """Read a message. `pack` of its text gives the same bits, unless a callsign that would
    have fitted was sent in two parts."""
    schema, said = payload(bits)
    count, power, grid = bits >> 41 & 7, bits >> 44 & 31, bits >> 49 & _NO_GRID
    call = _spell_call(bits >> 78, 8)
    if len(call) < 2 or len(POWERS_DBM) <= power < _NO_POWER:
        raise Impossible("no such callsign or power")
    if schema == _COMPOUND:
        call += _spell_call(bits >> 38 - _CALL_ON.bits & (1 << _CALL_ON.bits) - 1, 3)
    where = "" if grid == _NO_GRID else _unpack_grid(grid)
    dbm = None if power == _NO_POWER else POWERS_DBM[power]
    plain = schema in (_BEACON, _TEXT) or schema == _COMPOUND and len(call) > 8
    words = [call + (f"-{n}" if (n := ssid(bits)) else ""), where, "" if dbm is None else f"{dbm}dBm",
             f"#{count}" if count else "", "" if plain else SCHEMAS[schema][0],
             *(f"{name}={value}" for name, value in said.items())]
    return Message(" ".join(filter(None, words)), call, grid=where, power_dbm=dbm)


def series(text: str) -> list[str]:
    """The message counted from #0 to #7, or alone if it has a count already."""
    bits = pack(text)
    if re.search(r"\s#[0-7]\b", _LAST.sub("", text.upper())):
        return [unpack(bits).text]
    return [unpack(bits | n << 41).text for n in range(8)]


def with_power(text: str, dbm: int) -> str:
    """The message with this power in place of any it states."""
    return unpack(pack(text) & ~(_NO_POWER << 44) | POWERS_DBM.index(dbm) << 44).text


def pieces(texts: list[str]) -> list[str]:
    """Texts cut into what one message each can carry, in order."""
    return [part for text in texts for n in range(0, len(text), PIECE) if (part := text[n:n + PIECE].strip().upper())]


def carrying(text: str, payloads: Sequence[str]) -> list[str]:
    """The message with each payload in turn, counted from #0 to #7, for as long as it takes to come round."""
    return [unpack(pack(f"{text} #{n % 8} {payloads[n % len(payloads)]}")).text
            for n in range(math.lcm(8, len(payloads)))]
