# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The 120-bit OHFD message: a callsign, a locator, a power, a count and one of eight payloads.

    K1ABC FN42AB 23dBm #3 caps=QRP,SOTA tag=HELLO     a beacon
    K1ABC-7 FN42AB 23dBm text=US3186                  six characters of text
    K1ABC-11 FN42AB 10dBm balloon alt=12360 temp=-52  a balloon, or another payload by name

Only the callsign is needed. A question mark in a reading means an invalid value.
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
        high = round(self.least + top * self.step, 3)
        reading = float(value)
        if not self.least <= reading <= high:
            raise ValueError(f"{self.name} is {self.least:g} to {high:g}")
        return round((reading - self.least) / self.step)

    def spell(self, n: int) -> str:
        if self.most is not None and n > self.most:
            return "?"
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


class _Altitude(_Field):
    def pack(self, value: str) -> int:
        metres = float(value)
        if not 0 <= metres <= 42640:
            raise ValueError("alt is 0 to 42640 m")
        return round(metres / 20) if metres < 16000 else 800 + round((metres - 16000) / 120)

    def spell(self, n: int) -> str:
        return str(n * 20 if n < 800 else 16000 + (n - 800) * 120)


class _GPS(_Field):
    def pack(self, value: str) -> int:
        return 30 if value == "STALE" else super().pack(value)

    def spell(self, n: int) -> str:
        return "stale" if n == 30 else super().spell(n)


class _Call(_Field):
    def spell(self, n: int) -> str:
        try:
            return _spell_call(n, 6 if self.name == "target" else 3) or "?"
        except Impossible:
            return "?"


_CAPS = _Caps("caps", 8)
_SUFFIX = _Call("suffix", 16)
_VOLTS = _Field("volts", 5, step=.5, unknown=31)
_FREQ = _Field("freq", 15, unknown=32767, most=32321)
_BEACON, _TEXT, _COMPOUND = (0, None), (4, None), (7, 2)
#: Schema and optional subtype, with fields in wire order.
SCHEMAS = {
    _BEACON: ("beacon", (_CAPS, _Text("tag", 30))),
    (1, None): ("balloon", (_GPS("gps", 5, step=2, most=29, unknown=31), _Field("sub", 7, unknown=127, most=99),
                            _Altitude("alt", 10, unknown=1023), _Field("temp", 6, -70, 2, unknown=63),
                            _Field("volts", 6, 1.8, .06, unknown=63), _Field("speed", 4, step=12, unknown=15))),
    (2, None): ("weather", (_Field("volts", 7, step=.2, unknown=127), _Field("temp", 8, -45, .5, unknown=255),
                            _Field("hpa", 7, 930, unknown=127), _Field("humidity", 6, step=2, unknown=63, most=50),
                            _Field("wind", 5, step=2, unknown=31), _Field("alarm", 5))),
    (3, None): ("telemetry", (*(_Field(c, 8) for c in "abcd"), _Field("bits", 6))),
    _TEXT: ("text", (_Field("category", 2), _Text("text", 36))),
    (5, None): ("spot", (_FREQ, _Field("mode", 4), _Field("activity", 19, most=0x7F006, unknown=0x7FFFF))),
    (6, None): ("position", (_Field("lat", 7), _Field("lon", 7), _Field("course", 5, step=12, most=29, unknown=31),
                             _Field("speed", 5, step=2, unknown=31), _VOLTS, _Field("temp", 5, -40, 4, unknown=31),
                             _Field("status", 4, most=8))),
    (7, 0): ("page", (_Call("target", 32), _Field("reason", 3))),
    (7, 1): ("emergency", (_Field("severity", 4, most=3), _Field("needs", 4), _Field("headcount", 4),
                           _VOLTS, _FREQ, _Field("net", 3))),
    _COMPOUND: ("compound", (_SUFFIX, _CAPS, _Field("aux", 11))),
    (7, 7): ("raw", (_Hex("bits", 35),)),
}
_SEND = (_BEACON, (1, None), (2, None), (3, None), _TEXT, (6, None), _COMPOUND, (7, 7))
_NAMES = {SCHEMAS[key][0].upper(): key for key in _SEND}


def kind(bits: int) -> tuple[int, int | None]:
    schema = bits >> 38 & 7
    return schema, (bits >> 35 & 7) if schema == 7 else None


def check_send(bits: int) -> None:
    if kind(bits) not in _SEND:
        raise ValueError("this OHFD message is receive only")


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
    if schema == _COMPOUND and len(call) <= 8:
        raise ValueError("a compound callsign takes 9 to 11 characters")
    name, fields = SCHEMAS[schema]
    bits = number(call[:8].ljust(8), NAME)
    for value, width in ((ssid, 4), (grid, 25), (power, 5), (count, 3), (schema[0], 3)):
        bits = bits << width | value
    if schema[1] is not None:
        bits = bits << 3 | schema[1]
    for field in fields:
        if field is _SUFFIX:
            n = number(call[8:].ljust(3), NAME)
        else:
            value = given.pop(field.name.upper(), None)
            n = field.missing if value is None else field.pack(value)
        bits = bits << field.bits | n
    if given:
        raise ValueError(f"a {name} has no {', '.join(given).lower()}")
    return bits


def ssid(bits: int) -> int:
    return bits >> 74 & 15


def payload(bits: int) -> tuple[int, dict[str, str]]:
    """Read fields in ordinary units. Omit absent readings and mark reserved values with ?."""
    schema, sub = key = kind(bits)
    left, said = (38, {}) if sub is None else (35, {"sub_id": str(sub)})
    for field in SCHEMAS.get(key, ("unknown", ()))[1]:
        left -= field.bits
        n = bits >> left & (1 << field.bits) - 1
        if n != field.unknown:
            said[field.name] = field.spell(n)
    if said.get("mode") == "13":
        said["mode"] = "?"
    return schema, said


#: First frequency in Hz, channel spacing in Hz, number of channels.
_FREQUENCIES = (
    (1_800_000, 100, 2001), (3_500_000, 100, 5001), (5_250_000, 100, 1601),
    (7_000_000, 100, 3001), (10_100_000, 100, 501), (14_000_000, 100, 3501),
    (18_068_000, 100, 1001), (21_000_000, 100, 4501), (24_890_000, 100, 1001),
    (28_000_000, 100, 2001), (28_300_000, 100, 2001), (29_500_000, 5000, 41),
    (50_000_000, 100, 1501), (50_250_000, 100, 1001), (52_500_000, 5000, 21),
    (144_000_000, 100, 3501), (145_200_000, 12500, 33), (146_400_000, 5000, 41),
    (147_420_000, 5000, 34), (433_400_000, 12500, 17), (446_000_000, 5000, 21),
)
_PARKS = "CA GB DE AU JP FR IT ES PL NL SE NZ".split()
_MODES = ("CW", "SSB", "FM", "AM", "OHF500", "OHF2800", "FT8", "FT4", "JS8", "JTTY", "RTTY", "PSK",
          "OLIVIA/MFSK", "?", "mode in text", "QRT")
_NET = ("FM", "SSB", "CW", "OHF500", "OHF2800", "JS8", "WINLINK", "other")
_REASONS = ("QSO request", "mail waiting", "OHF500 now", "sked now", "spot accepted", "spot rejected",
            "check-in received", "emergency ACK")
_STATUS = ("", "OK", "camped", "moving", "delayed", "low battery", "weather hold", "needs help", "SOS")
_CATEGORY = ("text", "spot comment", "net message", "custom text")


def frequency_hz(index: int) -> int | None:
    for start, step, count in _FREQUENCIES:
        if 0 <= index < count:
            return start + step * index
        index -= count
    return None


def _activity(n: int) -> str:
    if n < 0x10000:
        return f"POTA US-{n:04}"
    if n < 0x40000:
        region, park = divmod(n - 0x10000, 1 << 14)
        return f"POTA {_PARKS[region]}-{park:04}"
    if n < 0x50000:
        return f"POTA #{n - 0x40000}"
    if n < 0x7C000:
        return f"SOTA #{n - 0x50000}"
    if n < 0x7F000:
        return f"WWFF #{n - 0x7C000}"
    if n == 0x7F000:
        return "CQ"
    if n <= 0x7F004:
        return f"OHF500 slot {n - 0x7F000}"
    return "OHF2800" if n == 0x7F005 else "see text"


def _reading(name: str, f: dict[str, str]) -> list[str]:
    if name == "unknown":
        return [f"unknown type 7.{f['sub_id']}"]
    if name == "text":
        return [_CATEGORY[int(f["category"])], f["text"]]
    if name == "page":
        return ["page to", f["target"], _REASONS[int(f["reason"])]]
    if name == "raw":
        return ["raw", f["bits"]]
    if name == "telemetry":
        return [name, *(f"{key}={value}" for key, value in f.items())]
    if name in ("spot", "emergency"):
        index = f.get("freq", "?")
        hz = None if index == "?" else frequency_hz(int(index))
        freq = "? kHz" if hz is None else f"{hz / 1000:.1f} kHz"
        if name == "spot":
            mode, ref = f["mode"], f.get("activity")
            activity = "" if ref is None else "activity ?" if ref == "?" else _activity(int(ref))
            return ["spot", freq, "mode ?" if mode == "?" else _MODES[int(mode)], activity]
        level = f["severity"]
        needs = ("power out", "water needed", "medical help", "comms only")
        return [name, {"0": "green", "3": "red"}.get(level, f"level {level}"),
                ", ".join(need for i, need in enumerate(needs) if int(f["needs"]) >> i & 1),
                f"headcount code {f['headcount']}", f"{f['volts']} V" if "volts" in f else "",
                "net", freq, _NET[int(f["net"])]]
    words = [name]
    if name == "balloon":
        gps = f.get("gps")
        words.append("no GPS fix" if gps is None else "stale GPS" if gps == "stale" else f"GPS {gps} s UTC")
        if "sub" in f:
            words.append("grid +" + (f["sub"].zfill(2) if f["sub"] != "?" else "?"))
    if name == "position":
        status = f["status"]
        words.extend([f"lat={f['lat']} lon={f['lon']}", "status ?" if status == "?" else _STATUS[int(status)]])
    units = dict(alt=" m", temp=" °C", volts=" V", speed=" kt", hpa=" hPa", humidity="%", wind=" kt", course="°")
    for key, value in f.items():
        if key in units:
            words.append(("wind " if key == "wind" else "") + value + units[key])
    if name == "weather" and f["alarm"] != "0":
        words.append(f"alarm={f['alarm']}")
    return words


def unpack(bits: int, *, display: bool = False) -> Message:
    """Read the message for a send plan or, with display, for the listener."""
    key = kind(bits)
    name, fields = SCHEMAS.get(key, ("unknown", ()))
    _, said = payload(bits)
    count, power, grid = bits >> 41 & 7, bits >> 44 & 31, bits >> 49 & _NO_GRID
    call = _spell_call(bits >> 78, 8)
    if len(call) < 2 or len(POWERS_DBM) <= power < _NO_POWER:
        raise Impossible("no such callsign or power")
    call += said.get("suffix", "")
    where = "" if grid == _NO_GRID else _unpack_grid(grid)
    dbm = None if power == _NO_POWER else POWERS_DBM[power]
    words = [call + (f"-{n}" if (n := ssid(bits)) else ""), where, "" if dbm is None else f"{dbm}dBm",
             f"#{count}" if count else ""]
    if key not in _SEND or display and key not in (_BEACON, _COMPOUND):
        words.extend(_reading(name, said))
    else:
        if key not in (_BEACON, _TEXT, _COMPOUND):
            words.append(name)
        for field in fields:
            if field is _SUFFIX or field.name not in said:
                continue
            value = said[field.name]
            if field.unknown is not None or field.name == "text" or value != field.spell(0):
                words.append(f"{field.name}={value}")
    target = said.get("target", "")
    return Message(" ".join(filter(None, words)), "" if "?" in call else call, "" if target == "?" else target,
                   grid=where, power_dbm=dbm)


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
