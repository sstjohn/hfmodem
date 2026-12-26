# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The 77-bit FT8 message: text to bits and back, with its 14-bit check.

Field layouts, value ranges, the hash multiplier, the check polynomial and the
state and province list are from Franke, Somerville and Taylor, "The FT4 and FT8
Communication Protocols", QEX, July/August 2020: tables 1, 2 and 7, appendix A, and
its public-domain companion files. That reports from -31 to -50 take the places of
+70 to +51 is WSJT-X's practice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from hfmodem.harrier.calls import ALNUM, NAME, Calls, aligned, ft8_hash, number, standard, unaligned

BITS, CRC_BITS = 77, 14
_POLY = 0x6757

_TOKENS = 2063592
_HASHES = 1 << 22
_GRIDS = 32400
_WORDS = {"": 1, "RRR": 2, "RR73": 3, "73": 4}
_SPOKEN = {n: word for word, n in _WORDS.items()}
_ROGERS = ("", "RRR", "RR73", "73")

_TAIL = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_TEXT = " " + ALNUM + "+-./?"

STATES = """AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV
NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY NB NS QC ON MB SK AB BC NWT NF
LB NU YT PEI DC""".split()

_GRID4 = re.compile(r"[A-R]{2}[0-9]{2}\Z")
_REPORT = re.compile(r"[+-][0-9]{2}\Z")


class Unread(ValueError):
    """The bits are of no kind this reads."""


class Impossible(ValueError):
    """The bits say something no sender would: a chance match of the check."""


def is_cq(to: str) -> bool:
    """Whether a message is to anybody, and not to a callsign that begins with CQ."""
    return to.partition(" ")[0] == "CQ"


@dataclass(frozen=True)
class Message:
    """`call` is who sent it, where the message says so; `to` is who it is for."""
    text: str
    call: str = ""
    to: str = ""
    grid: str = ""
    power_dbm: int | None = None

    @property
    def cq(self) -> bool:
        return is_cq(self.to)


def crc(bits: np.ndarray) -> int:
    register = int("".join(map(str, bits)), 2) << 5 + CRC_BITS
    for shift in range(BITS + 4, -1, -1):
        if register >> shift + CRC_BITS & 1:
            register ^= (1 << CRC_BITS | _POLY) << shift
    return register


def with_crc(bits: np.ndarray) -> np.ndarray:
    return np.concatenate([bits, _bits(crc(bits), CRC_BITS)])


def _bits(value: int, width: int) -> np.ndarray:
    return np.array([value >> i & 1 for i in range(width - 1, -1, -1)], dtype=np.uint8)


def _spell(n: int, width: int, alphabet: str) -> str:
    out = []
    for _ in range(width):
        n, digit = divmod(n, len(alphabet))
        out.append(alphabet[digit])
    if n:
        raise Impossible("a number too large for its field")
    return "".join(reversed(out)).strip()


def _pack_call(call: str) -> int:
    """A 28-bit callsign, with the digit always third; or a 22-bit hash of any other."""
    if not standard(call):
        return _TOKENS + ft8_hash(call)
    a, b, c, *tail = aligned(call)
    n = (" " + ALNUM).index(a) * 36 + ALNUM.index(b)
    return _TOKENS + _HASHES + (n * 10 + int(c)) * 27 ** 3 + number("".join(tail), _TAIL)


def _unpack_call(n: int, calls: Calls) -> str:
    if n < 3:
        return ("DE", "QRZ", "CQ")[n]
    if n < 1003:
        return f"CQ {n - 3:03d}"
    if n < 1003 + 27 ** 4:
        word = _spell(n - 1003, 4, _TAIL)
        if not word or " " in word:
            raise Impossible("a broken CQ word")
        return f"CQ {word}"
    if n < _TOKENS:
        raise Impossible("an unassigned callsign value")
    if n < _TOKENS + _HASHES:
        return calls.name(22, n - _TOKENS)
    n, tail = divmod(n - _TOKENS - _HASHES, 27 ** 3)
    n, digit = divmod(n, 10)
    a, b = divmod(n, 36)
    if a > 36:
        raise Impossible("a callsign out of range")
    call = unaligned(f"{(' ' + ALNUM)[a]}{ALNUM[b]}{digit}{_spell(tail, 3, _TAIL):3}")
    if not call:
        raise Impossible("not a callsign")
    return call


def _pack_cq(words: list[str]) -> tuple[int, list[str]]:
    modifier = words[1] if len(words) > 2 else ""
    if re.fullmatch(r"[0-9]{3}", modifier):
        return 3 + int(modifier), words[2:]
    if re.fullmatch(r"[A-Z]{1,4}", modifier):
        return 1003 + number(modifier.rjust(4), _TAIL), words[2:]
    return 2, words[1:]


def _pack_exchange(words: list[str]) -> tuple[int, int] | None:
    """The R flag and the 15-bit grid, report or word that ends a standard message."""
    roger = len(words) == 2 and words[0] == "R"
    word = words[-1] if words else ""
    if len(words) > 1 + roger:
        return None
    if word in _WORDS and not roger:
        return 0, _GRIDS + _WORDS[word]
    if _GRID4.match(word):
        return int(roger), _pack_grid(word)
    if word.startswith("R") and not roger:
        roger, word = True, word[1:]
    if _REPORT.match(word) and -50 <= int(word) and not 51 <= int(word) <= 70:
        return int(roger), _GRIDS + 35 + int(word) + 101 * (int(word) < -30)
    return None


def _pack_grid(grid: str) -> int:
    a, b = (ord(c) - 65 for c in grid[:2])
    return (a * 18 + b) * 100 + int(grid[2:4])


def _unpack_grid(n: int) -> str:
    square, digits = divmod(n, 100)
    if square >= 324:
        raise Impossible("a locator out of range")
    return f"{chr(65 + square // 18)}{chr(65 + square % 18)}{digits:02d}"


def _fields(*fields: tuple[int, int]) -> np.ndarray:
    return np.concatenate([_bits(value, width) for value, width in fields])


def _pack_standard(words: list[str]) -> np.ndarray | None:
    if words[0] == "CQ":
        first, rest = _pack_cq(words)
    elif words[0] in ("DE", "QRZ"):
        first, rest = ("DE", "QRZ").index(words[0]), words[1:]
    else:
        first, rest = None, words
    named, exchange = rest[:1 + (first is None)], _pack_exchange(rest[1 + (first is None):])
    if exchange is None or len(named) != 1 + (first is None):
        return None
    packed, suffixes = [], set()
    for word in named:
        call, _, suffix = word.partition("/")
        if standard(call) and suffix in ("", "R", "P"):
            packed.append((_pack_call(call), suffix != ""))
            suffixes.add(suffix)
        elif word.startswith("<") and word.endswith(">"):
            packed.append((_TOKENS + ft8_hash(word[1:-1]), False))
        else:
            return None
    if {"R", "P"} <= suffixes or all(w.startswith("<") for w in named):
        return None
    if first is not None:
        packed.insert(0, (first, False))
    (a, a1), (b, b1) = packed
    return _fields((a, 28), (a1, 1), (b, 28), (b1, 1), (exchange[0], 1), (exchange[1], 15),
                   (2 if "P" in suffixes else 1, 3))


def _pack_nonstandard(words: list[str]) -> np.ndarray | None:
    cq = words[0] == "CQ"
    rest = words[1:] if cq else words
    if cq and len(rest) == 1:
        full, hashed, second, word = rest[0], 0, 0, ""
    elif not cq and len(rest) in (2, 3):
        word = rest[2] if len(rest) == 3 else ""
        second = int(rest[1].startswith("<"))
        full, other = rest[1 - second], rest[second].strip("<>")
        hashed = ft8_hash(other, 12) if _spellable(other) else None
    else:
        return None
    if hashed is None or word not in _ROGERS or not _spellable(full):
        return None
    return _fields((hashed, 12), (number(full.rjust(11), NAME), 58), (second, 1),
                   (_ROGERS.index(word), 2), (cq, 1), (4, 3))


def _spellable(call: str) -> bool:
    return 3 <= len(call) <= 11 and all(c in NAME[1:] for c in call) \
        and any(c.isdigit() for c in call) and any(c.isalpha() for c in call)


def pack(text: str) -> np.ndarray:
    """The 77 bits of a message. A callsign in angle brackets goes as a hash.

    Two callsigns or a CQ, with a locator, report, RRR, RR73 or 73; one callsign that
    fits no standard form; or up to 13 characters of anything.
    """
    text = " ".join(text.upper().split())
    words = text.split()
    if words:
        for attempt in (_pack_standard, _pack_nonstandard):
            bits = attempt(words)
            if bits is not None:
                return bits
    if words and len(text) <= 13 and all(c in _TEXT for c in text):
        return _fields((number(text.rjust(13), _TEXT), 71), (0, 3), (0, 3))
    raise ValueError(f"{text!r} does not fit an FT8 message")


class _Reader:
    def __init__(self, bits: np.ndarray) -> None:
        self.value, self.left = int("".join(map(str, bits)), 2), len(bits)

    def take(self, width: int) -> int:
        self.left -= width
        return self.value >> self.left & (1 << width) - 1


def unpack(bits: np.ndarray, calls: Calls | None = None) -> Message:
    """Read a message, and learn any callsign it gives in full.

    Raises `Unread` for a kind not assigned here, `Impossible` for one that is but
    holds a value nobody sends.
    """
    calls = calls if calls is not None else Calls()
    r = _Reader(bits)
    kind = int("".join(map(str, bits[74:77])), 2)
    if kind == 0:
        reader = _SUBTYPES.get(int("".join(map(str, bits[71:74])), 2))
    else:
        reader = _TYPES.get(kind)
    if reader is None:
        raise Unread("an unassigned message type")
    message = reader(r, calls)
    for call in (message.call, message.to):
        if call and not call.startswith("<") and not is_cq(call) and call not in ("DE", "QRZ"):
            calls.learn(call)
    return message


def _message(to: str, call: str, *rest: str, grid: str = "") -> Message:
    return Message(" ".join(w for w in (to, call, *rest) if w),
                   call="" if call == "<...>" else call.strip("<>"),
                   to="" if to == "<...>" else to.strip("<>"), grid=grid)


def _read_text(r: _Reader, calls: Calls) -> Message:
    text = _spell(r.take(71), 13, _TEXT)
    if not text:
        raise Impossible("an empty text")
    return Message(text)


def _read_dxpedition(r: _Reader, calls: Calls) -> Message:
    done, to, sender = (_unpack_call(r.take(28), calls), _unpack_call(r.take(28), calls),
                        calls.name(10, r.take(10)))
    report = f"{2 * r.take(5) - 30:+03d}"
    return Message(f"{done} RR73; {to} {sender} {report}", to=to.strip("<>"),
                   call="" if sender == "<...>" else sender.strip("<>"))


def _read_field_day(more: int):
    def read(r: _Reader, calls: Calls) -> Message:
        to, call = _unpack_call(r.take(28), calls), _unpack_call(r.take(28), calls)
        roger, transmitters, group, section = r.take(1), r.take(4) + 1 + more, r.take(3), r.take(7)
        if group > 5 or section > 84:
            raise Impossible("no such class or section")
        # The article's range for the section and the length of its list disagree by one,
        # so the number is given as sent.
        return _message(to, call, "R" * roger, f"{transmitters}{'ABCDEF'[group]}",
                        f"section {section}")
    return read


def _read_telemetry(r: _Reader, calls: Calls) -> Message:
    return Message(f"{r.take(71):018X}")


def _read_standard(suffix: str):
    def read(r: _Reader, calls: Calls) -> Message:
        named = []
        for _ in range(2):
            call, marked = _unpack_call(r.take(28), calls), r.take(1)
            if marked and not standard(call):
                raise Impossible("a suffix on something that takes none")
            named.append(call + suffix * marked)
        to, call = named
        if call.startswith(("CQ", "DE", "QRZ")) and not standard(call.partition("/")[0]):
            raise Impossible("a message from nobody")
        roger, n = r.take(1), r.take(15)
        if n < _GRIDS:
            grid = _unpack_grid(n)
            return _message(to, call, "R" * roger, grid, grid=grid)
        n -= _GRIDS
        if n in _SPOKEN and not roger:
            return _message(to, call, _SPOKEN[n])
        if not 5 <= n <= 134 or is_cq(to):
            raise Impossible("no such report")
        db = n - 35
        # -31 to -50 go out in the places of +70 to +51.
        return _message(to, call, f"{'R' * roger}{db - 101 if 51 <= db <= 70 else db:+03d}")
    return read


def _read_rtty(r: _Reader, calls: Calls) -> Message:
    thanks = r.take(1)
    to, call = _unpack_call(r.take(28), calls), _unpack_call(r.take(28), calls)
    roger, report, n = r.take(1), 529 + 10 * r.take(3), r.take(13)
    if 8001 <= n < 8001 + len(STATES):
        exchange = STATES[n - 8001]
    elif n < 8000:
        exchange = f"{n:04d}"
    else:
        raise Impossible("no such state or serial number")
    m = _message(to, call, "R" * roger, str(report), exchange)
    return Message("TU; " + m.text, m.call, m.to) if thanks else m


def _read_nonstandard(r: _Reader, calls: Calls) -> Message:
    other, full = calls.name(12, r.take(12)), _spell(r.take(58), 11, NAME)
    second, word, cq = r.take(1), _ROGERS[r.take(2)], r.take(1)
    if not _spellable(full):
        raise Impossible("not a callsign")
    if cq:
        if word:
            raise Impossible("a CQ that signs off")
        return _message("CQ", full)
    return _message(*((full, other) if second else (other, full)), word)


def _read_vhf(r: _Reader, calls: Calls) -> Message:
    to, call = calls.name(12, r.take(12)), calls.name(22, r.take(22))
    roger, report, serial, n = r.take(1), 52 + r.take(3), r.take(11), r.take(25)
    n, sub = divmod(n, 576)
    grid = _unpack_grid(n) + chr(65 + sub // 24) + chr(65 + sub % 24)
    return _message(to, call, "R" * roger, f"{report}{serial:04d}", grid, grid=grid)


_SUBTYPES = {0: _read_text, 1: _read_dxpedition, 3: _read_field_day(0), 4: _read_field_day(16),
             5: _read_telemetry}
_TYPES = {1: _read_standard("/R"), 2: _read_standard("/P"), 3: _read_rtty, 4: _read_nonstandard,
          5: _read_vhf}
