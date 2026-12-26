# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""JS8 messages: a line of text to a run of 72-bit frames, and frames back to messages.

A frame is a heartbeat or CQ, a callsign too long for a directed frame, a directed
command, or a piece of text. Three flag bits beside it mark the first and last frames of
a transmission, and text that fills all 72 bits.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from hfmodem.core.crc import crc16
from hfmodem.harrier import js8_words
from hfmodem.harrier.calls import ALNUM
from hfmodem.harrier.js8_packing import pack_callsign, unpack_callsign
from hfmodem.harrier.js8_words import UNREAD

BITS = 72
FIRST, LAST, DENSE = 1, 2, 4

#: What a directed frame can say, by number. The last introduces plain text.
COMMANDS = ("SNR?", "DIT DIT", "NACK", "HEARING?", "GRID?", ">", "STATUS?", "STATUS", "HEARING",
            "MSG", "MSG TO:", "QUERY", "QUERY MSGS", "QUERY CALL", "ACK", "GRID", "INFO?", "INFO",
            "FB", "HW CPY?", "SK", "RR", "QSL?", "QSL", "CMD", "SNR", "NO", "YES", "73",
            "HEARTBEAT SNR", "AGN?", "")
_ALIASES = {"QUERY MSGS?": "QUERY MSGS", "?": "SNR?"}
#: Commands whose text ends in a check, so that a hole in it shows.
CHECKED = frozenset((">", "MSG", "MSG TO:", "QUERY", "QUERY MSGS", "QUERY CALL", "CMD"))
CQS = ("CQ CQ CQ", "CQ DX", "CQ QRP", "CQ CONTEST", "CQ FIELD", "CQ FD", "CQ CQ", "CQ")
GROUPS = ("@ALLCALL", "@JS8NET", *(f"@DX/{c}" for c in ("NA", "SA", "EU", "AS", "AF", "OC", "AN")),
          *(f"@REGION/{n}" for n in range(1, 4)), *(f"@GROUP/{n}" for n in range(10)),
          "@COMMAND", "@CONTROL", "@NET", "@NTS", *(f"@RESERVE/{n}" for n in range(5)),
          "@APRSIS", "@RAGCHEW", "@JS8", "@EMCOMM", "@ARES", "@MARS", "@AMRRON", "@RACES",
          "@RAYNET", "@RADAR", "@SKYWARN", "@CQ", "@HB", "@QSO", "@QSOPARTY", "@CONTEST",
          "@FIELDDAY", "@SOTA", "@IOTA", "@POTA", "@QRP", "@QRO")

_HEARTBEAT, _NAME, _NAME_TO, _DIRECTED = range(4)
_CALLS = 37 * 36 * 10 * 27 ** 3
_ELSEWHERE = _CALLS + 1
_FIRST_GROUP = _CALLS + 2
_GRIDS = 180 * 180
_COMMAND_AT = _GRIDS + 10
_NO_GRID = (1 << 15) - 1

_NAMING = ALNUM + " /@"
_CHECK = ALNUM + "+-./?"

_LETTER_CODES = dict(zip(
    " ETAOINSHRDLCUMWFGYPB.VK-+?!\"X0J1Q2Z3549867/",
    """01 100 1101 0011 11111 11100 10111 10100 00011 00000 111011 110011 110001 101101 101011
    001011 001001 000101 000011 1111011 1111001 1110100 1100101 1100100 1100001 1100000 1011001
    1011000 1010101 1010100 0010101 0010100 0010001 0010000 0001001 0001000 0000101 0000100
    11110101 11110100 11110001 11110000 11101011 11101010""".split()))
_LETTERS = {code: letter for letter, code in _LETTER_CODES.items()}

_GRID = re.compile(r"[A-R]{2}[0-9]{2}\Z")
_CALL = re.compile(r"(?=[A-Z0-9/]*[0-9])(?=[A-Z0-9/]*[A-Z])[A-Z0-9]+(?:/[A-Z0-9]+){0,2}\Z")
_GROUP = re.compile(r"@[A-Z0-9]{0,2}/?[A-Z0-9]{0,3}/?[A-Z0-9]{0,3}\Z")
_OPENING = re.compile(r"(?:@(?:ALLCALL|HB|CQ) )?(?:(HB|HEARTBEAT)(?! SNR)|(" + "|".join(CQS)
                      + r"))(?: ([A-R]{2}[0-9]{2}))?(?= |$)")
_ADDRESS = re.compile(r"(@?[A-Z0-9/]+)([ >?])")
_ORDER = re.compile("(" + "|".join(
    re.escape(c) + ("" if c.endswith((":", ">")) else r"(?= |$)")
    for c in sorted([c for c in (*COMMANDS, *_ALIASES) if c], key=len, reverse=True)) + ")")
_REPORT = re.compile(r" ?([+-]?[0-9]{1,2})(?= |$)")
_SPEAKER = re.compile(r"([A-Z0-9/]{3,11}): ")


class Impossible(ValueError):
    """Bits no sender would send: a chance match of the check."""


def is_call(text: str) -> bool:
    return bool(_CALL.match(text)) and len(text.replace("/", "")) <= 9


@dataclass(frozen=True)
class Frame:
    """What one frame says. `text` is set only for a piece of text."""
    call: str = ""
    to: str = ""
    command: str | None = None
    number: int | None = None
    grid: str = ""
    text: str | None = None


# Callsigns

def _short(call: str) -> tuple[int, bool] | None:
    """The 28-bit form and its /P flag, or None for a callsign that needs a frame of its own."""
    if call in GROUPS:
        return _FIRST_GROUP + GROUPS.index(call), False
    # No station has these, and they would be read back as 3DA0 and 3X callsigns.
    if re.match("3D0|Q[A-Z]", call):
        return None
    return pack_callsign(call)


def _long(n: int, portable: int) -> str:
    if n == _ELSEWHERE:
        return ""
    if 0 <= n - _FIRST_GROUP < len(GROUPS):
        return GROUPS[n - _FIRST_GROUP]
    call = unpack_callsign(n, bool(portable))
    if call is None:
        raise Impossible("not a callsign")
    return call


def _pack_name(call: str) -> int:
    """Eleven places in 50 bits, of which the fourth and eighth hold only a slash or nothing."""
    text = call
    for at in (3, 7):
        if text[at:at + 1] not in ("", "/"):
            text = text[:at] + " " + text[at:]
    if len(text) > 11:
        raise ValueError(f"{call} is too long for JS8")
    n = 0
    for at, c in enumerate(text.ljust(11)):
        n = n * 2 + (c == "/") if at in (3, 7) else n * 38 + _NAMING.index(c)
    return n


def _unpack_name(n: int) -> str:
    out = []
    for at in range(10, 0, -1):
        n, digit = divmod(n, 2 if at in (3, 7) else 38)
        out.append(" /"[digit] if at in (3, 7) else _NAMING[digit])
    if n >= len(_NAMING):
        raise Impossible("a callsign out of range")
    call = "".join(reversed([*out, _NAMING[n]])).replace(" ", "")
    if not (_CALL.match(call) or _GROUP.match(call)):
        raise Impossible("not a callsign")
    return call


def _pack_grid(grid: str) -> int:
    if not _GRID.match(grid):
        return _NO_GRID
    a, b, c, d = ord(grid[0]) - 65, ord(grid[1]) - 65, int(grid[2]), int(grid[3])
    return (179 - 10 * a - c) * 180 + 10 * b + d


def _unpack_grid(n: int) -> str:
    if n == _NO_GRID:
        return ""
    if n >= _GRIDS:
        raise Impossible("a locator out of range")
    west, north = divmod(n, 180)
    a, c = divmod(179 - west, 10)
    b, d = divmod(north, 10)
    return f"{chr(65 + a)}{chr(65 + b)}{c}{d}"


# Frames

def _fields(*fields: tuple[int, int]) -> int:
    n = 0
    for value, width in fields:
        n = n << width | value
    return n


def _pack_report(report: int | None) -> int:
    return 0 if report is None else min(max(report, -30), 31) + 31


def _named(kind: int, call: str, extra: int, low: int = 0) -> int:
    return _fields((kind, 3), (_pack_name(call), 50), (extra, 16), (low, 3))


def _addressed(to: str, command: str, report: int | None) -> int:
    n = COMMANDS.index(command)
    if command in ("SNR", "HEARTBEAT SNR"):
        n = 1 << 7 | (command != "SNR") << 6 | _pack_report(report)
    return _named(_NAME_TO, to, _COMMAND_AT + n)


def _pack_text(text: str, dense: bool) -> tuple[int, int]:
    """One frame of text, and how many characters it took."""
    choices = [("" if dense else "11", js8_words.words().encode(text))]
    if not dense and all(c in _LETTER_CODES for c in text):
        choices.append(("10", [(_LETTER_CODES[c], 1) for c in text]))
    best, most = "", 0
    for bits, codes in choices:
        took = 0
        for code, count in codes:
            if len(bits) + len(code) >= BITS:
                break
            bits += code
            took += count
        if took > most:
            best, most = bits, took
    return int(best + "0" + "1" * (BITS - 1 - len(best)), 2), most


def _unpack_text(payload: int, dense: bool) -> str:
    bits = f"{payload:0{BITS}b}".rstrip("1")[:-1]
    if dense or bits.startswith("11"):
        text = js8_words.words().decode(bits if dense else bits[2:])
    else:
        text, at = "", 2
        while at < len(bits):
            code = next((bits[at:at + n] for n in range(2, 9) if bits[at:at + n] in _LETTERS), None)
            if code is None:
                raise Impossible("not a letter")
            text += _LETTERS[code]
            at += len(code)
    if not text:
        raise Impossible("an empty text")
    return text


def unpack(payload: int, flags: int) -> Frame:
    if flags & DENSE:
        return Frame(text=_unpack_text(payload, True))
    kind = payload >> 69
    if kind >= 4:
        return Frame(text=_unpack_text(payload, False))
    if kind == _DIRECTED:
        call = _long(payload >> 41 & (1 << 28) - 1, payload >> 7 & 1)
        to = _long(payload >> 13 & (1 << 28) - 1, payload >> 6 & 1)
        report = payload & 63
        return Frame(call, to, COMMANDS[payload >> 8 & 31], report - 31 if report else None)
    name, extra, low = _unpack_name(payload >> 19 & (1 << 50) - 1), payload >> 3 & 0xFFFF, payload & 7
    if kind == _HEARTBEAT:
        grid = _unpack_grid(extra & _NO_GRID)
        if extra >> 15:
            return Frame(name, "@ALLCALL", CQS[low], grid=grid)
        return Frame(name, "@HB", "HEARTBEAT", grid=grid)
    if extra < _COMMAND_AT or extra == _NO_GRID:
        return Frame(name, grid=_unpack_grid(extra))
    n = extra - _COMMAND_AT
    if n >> 8:
        raise Impossible("no such command")
    if n >> 7:
        return Frame(to=name, command="HEARTBEAT SNR" if n >> 6 & 1 else "SNR",
                     number=(n & 63) - 31 if n & 63 else None)
    if n >= len(COMMANDS):
        raise Impossible("no such command")
    return Frame(to=name, command=COMMANDS[n])


# Messages

def check(text: str) -> str:
    """The three characters that end a checked command's text."""
    n = crc16(text.encode("utf-8"), "kermit")
    return _CHECK[n // 41 ** 2] + _CHECK[n // 41 % 41] + _CHECK[n % 41]


def _checked(to: str, command: str | None) -> bool:
    return command in CHECKED and not (to == "@APRSIS" and command in ("MSG", "MSG TO:"))


def split(text: str) -> tuple[str, str, int | None, str] | None:
    """The addressee, command, number and text of a line that begins with a callsign or group."""
    m = _ADDRESS.match(text + " ")
    if not m or not (is_call(m[1]) or _GROUP.match(m[1]) or m[1] in GROUPS):
        return None
    to, rest = m[1], text[m.end(1):]
    order = _ORDER.match(rest.removeprefix(" "))
    if order is None:
        return to, "", None, rest.strip()
    rest = rest.removeprefix(" ")[order.end():]
    command, report = _ALIASES.get(order[1], order[1]), None
    if command in ("SNR", "HEARTBEAT SNR") and (m := _REPORT.match(rest)):
        report, rest = int(m[1]), rest[m.end():]
    return to, command, report, rest.strip()


_SAYABLE = frozenset(js8_words.LETTERS.values())
_NEAREST = str.maketrans("“”‘’–—…", "\"\"''--.")


def sayable(text: str) -> str:
    """`text` in the characters JS8 has: capitals, and the plain letter under an unknown accent."""
    text = text.translate(_NEAREST).upper()
    return "".join(c if c in _SAYABLE else
                   next((d for d in unicodedata.normalize("NFKD", c) if d in _SAYABLE), "?") for c in text)


def pack(text: str, call: str, grid: str = "", *, dense: bool = True) -> list[tuple[int, int]]:
    """The frames that say `text` from `call`, each a 72-bit number and its flags.

    A line that begins with a callsign or a group is directed to it. `HB` and the CQ forms
    may carry a locator. Anything else is plain text with the callsign put before it.
    `dense` text is for every speed but Normal.
    """
    text = re.sub(r"[^\S\n]", " ", sayable(text)).strip()
    call, grid = call.upper(), grid.upper()[:4]
    out: list[tuple[int, int]] = []
    if m := _OPENING.match(text):
        number_, flag = (CQS.index(m[2]), 1) if m[2] else (0, 0)
        out.append((_named(_HEARTBEAT, call, flag << 15 | _pack_grid(m[3] or ""), number_), 0))
        text = text[m.end():].strip()
    elif parts := split(text):
        to, command, report, text = parts
        ours, theirs = _short(call), _short(to)
        if ours and theirs:
            out.append((_fields((_DIRECTED, 3), (ours[0], 28), (theirs[0], 28),
                                (COMMANDS.index(command), 5), (ours[1], 1), (theirs[1], 1),
                                (_pack_report(report), 6)), 0))
        else:
            out += [(_named(_NAME, call, _pack_grid(grid)), 0), (_addressed(to, command, report), 0)]
        if text and _checked(to, command):
            text += " " + check(text)
    elif not text.startswith(call):
        text = f"{call}: {text}"
    while text:
        payload, took = _pack_text(text, dense)
        out.append((payload, DENSE * dense))
        text = text[took:]
    out[0] = out[0][0], out[0][1] | FIRST
    out[-1] = out[-1][0], out[-1][1] | LAST
    return out


@dataclass
class Message:
    """One transmission put back together.

    `whole` means that every frame arrived and the check, where there is one, agrees.
    A hole in the text shows as an ellipsis.
    """
    hz: float
    begun: float
    ended: float
    snr_db: float
    call: str = ""
    to: str = ""
    command: str | None = None
    number: int | None = None
    grid: str = ""
    text: str = ""
    whole: bool = True
    frames: int = 0
    width_hz: float = 50.0

    def __str__(self) -> str:
        head = f"{self.call or '...'}: " if self.call or self.to else ""
        command = self.command or ""
        said = self.to + (command if command == ">" else f" {command}")
        report = "" if self.number is None else f"{self.number:+03d}"
        return " ".join(f"{head}{said} {report} {self.grid} {self.text}".split())


@dataclass
class _Track:
    message: Message
    text: list[str] = field(default_factory=list)
    last: tuple[int, int] = (0, 0)


class Assembler:
    """Frames as they are heard, in any order of frequency, to whole messages.

    A transmission keeps its frequency, so frames within ten hertz of each other in
    following slots may be one message. They are not where the frequency or the time in the
    slot has moved further than one transmitter's does, or where a frame could not come next.
    One that stops short is given up as it is.
    """
    NEAR_HZ = 10.0
    PATIENCE = 4
    STEADY_S = 0.2

    def __init__(self, slot_s: float, spacing_hz: float = 6.25) -> None:
        self.slot_s, self.width_hz = slot_s, 8 * spacing_hz
        self.steady_hz = max(2.0, 0.15 * spacing_hz)
        self._open: list[_Track] = []

    @property
    def busy(self) -> list[Message]:
        """The transmissions still under way."""
        return [t.message for t in self._open]

    def hear(self, at: float, hz: float, snr_db: float, payload: int, flags: int,
             frame: Frame) -> list[Message]:
        """Take a frame that began at time `at`; return what it completes or replaces."""
        done = []
        near = [t for t in self._open if abs(t.message.hz - hz) <= self.NEAR_HZ]
        if any(at - t.message.ended < self.slot_s / 2 and t.last == (payload, flags) for t in near):
            return []
        track = min((t for t in near if self._follows(t.message, at, hz, flags, frame)),
                    key=lambda t: abs(t.message.hz - hz), default=None)
        if track and flags & FIRST:
            done.append(self._close(track, False))
            track = None
        if track is None:
            track = _Track(Message(hz, at, at, snr_db, whole=bool(flags & FIRST), width_hz=self.width_hz))
            if not flags & FIRST:
                track.text.append(UNREAD)
            self._open.append(track)
        m = track.message
        if at - m.ended > 1.5 * self.slot_s:
            m.whole = False
            track.text.append(UNREAD)
        track.last = payload, flags
        m.snr_db = (m.snr_db * m.frames + snr_db) / (m.frames + 1)
        m.hz, m.ended, m.frames = hz, at, m.frames + 1
        if frame.text is not None:
            track.text.append(frame.text)
        else:
            m.call, m.to, m.grid = frame.call or m.call, frame.to or m.to, frame.grid or m.grid
            if frame.command is not None:
                m.command, m.number = frame.command, frame.number
        if flags & LAST:
            done.append(self._close(track, True))
        return done

    def _follows(self, m: Message, at: float, hz: float, flags: int, frame: Frame) -> bool:
        """Whether a frame can be the sender of `m` going on, or starting afresh."""
        slots = round((at - m.ended) / self.slot_s)
        if slots < 1:
            return False
        if flags & FIRST:
            return True
        if abs(hz - m.hz) > self.steady_hz or abs(at - m.ended - slots * self.slot_s) > self.STEADY_S:
            return False
        # Only a long callsign's second frame has an addressee after the first frame.
        return frame.text is not None or m.frames == 1 and not (m.to or m.text or frame.call)

    def expire(self, now: float) -> list[Message]:
        """Give up on transmissions that have been silent for several slots."""
        return [self._close(t, False) for t in list(self._open)
                if now - t.message.ended > self.PATIENCE * self.slot_s]

    def _close(self, track: _Track, ended: bool) -> Message:
        self._open.remove(track)
        m = track.message
        m.text = "".join(track.text).strip()
        m.whole = m.whole and ended
        if m.text and _checked(m.to, m.command):
            body, given = m.text[:-4], m.text[-3:]
            if check(body) == given:
                m.text = body
            else:
                m.whole = False
        if m.command is None and not m.call and (said := _SPEAKER.match(m.text)) and is_call(said[1]):
            m.call, m.text = said[1], m.text[said.end():]
        return m
