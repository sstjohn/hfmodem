# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""What HFDL bursts carry: squitters (SPDU), and packets of link units (MPDU, LPDU)
with network units (HFNPDU) in them. Every number goes least significant bit first,
except an aircraft's address."""
from __future__ import annotations

from dataclasses import dataclass, field

from hfmodem.core.crc import crc16

from .code import RATES

UPLINK_SLOT, RANDOM_SLOT, RESERVED_SLOT = 0x00, 0xFE, 0xFF
LOGGING_ON = 0xFF                     # an aircraft that has no number yet
AIRCRAFT = range(1, 0xFE)

DATA, ACKED_DATA = 0x0D, 0x1D
LOGON, LOGON_DLS, LOGON_RESUME = 0x8F, 0xBF, 0x4F
CONFIRM, RESUME_CONFIRM = 0x9F, 0x5F
DENIED, LOGOFF = 0x2F, 0x3F
KINDS = {DATA: "data", ACKED_DATA: "acked data", LOGON: "logon", LOGON_DLS: "logon",
         LOGON_RESUME: "logon resume", CONFIRM: "logon confirm", RESUME_CONFIRM: "resume confirm",
         DENIED: "logon denied", LOGOFF: "logoff"}

SYSTEM_TABLE, PERFORMANCE, TABLE_REQUEST, FREQUENCIES, ECHO, ENVELOPED = \
    0xD0, 0xD1, 0xD2, 0xD5, 0xDE, 0xFF

CHANGES = ("none", "channel down", "frequency change coming", "station down")
DENIALS = {1: "no aircraft number free", 2: "reliable link service not supported"}
LOGOFFS = {1: "outside slot", 2: "sent in an uplink slot", 3: "reliable link error",
           4: "unknown aircraft number", 5: "reliable link service not supported", 6: "other"}
SEARCHES = ("first search", "too many nacks", "squitters lost", "disabled", "station changed frequency",
            "station or channel down", "poor uplink", "no change")

SQUITTER_OCTETS = 66


class Bad(ValueError):
    """Octets that are not the unit asked for."""


def seal(p: bytes) -> bytes:
    return bytes(p) + crc16(bytes(p)).to_bytes(2, "little")


def sealed(p: bytes) -> bool:
    return len(p) > 2 and crc16(p[:-2]) == int.from_bytes(p[-2:], "little")


class _Bits:
    """Fields one after another, each least significant bit first."""

    def __init__(self, data: bytes = b"") -> None:
        self.value, self.at = int.from_bytes(data, "little"), 0

    def take(self, n: int) -> int:
        self.at += n
        return self.value >> self.at - n & (1 << n) - 1

    def put(self, n: int, v: int) -> "_Bits":
        if not 0 <= v < 1 << n:
            raise ValueError(f"{v} does not fit {n} bits")
        self.value |= v << self.at
        self.at += n
        return self

    def octets(self) -> bytes:
        return self.value.to_bytes(-(-self.at // 8), "little")


# -- squitters ---------------------------------------------------------------------

@dataclass(frozen=True)
class Station:
    """A ground station as a squitter tells of it."""
    gs: int = 0
    utc: bool = False
    frequencies: int = 0              # bit i for the i-th of the station's in the system table


@dataclass(frozen=True)
class Squitter:
    station: Station
    frame: int                        # of 32 seconds, since midnight
    offset: int = 0                   # slots this channel's frames start after the master frame
    acks: tuple = ((0, 0),) * 24      # (aircraft, a bit for each unit read), oldest slot first
    slots: tuple = (RANDOM_SLOT,) * 12
    others: tuple = (Station(), Station())
    change: int = 0
    priority: int = 0
    table: int = 0                    # version of the system table
    version: int = 0
    rls: bool = False
    iso8208: bool = False
    spare: int = 0

    def encode(self) -> bytes:
        b = _Bits()
        b.put(1, 0).put(1, self.rls).put(2, self.version).put(1, self.spare).put(1, self.iso8208)
        b.put(2, self.change).put(7, self.station.gs).put(1, self.station.utc)
        b.put(12, self.frame).put(4, self.offset)
        for aircraft, units in self.acks:
            b.put(8, aircraft).put(4, units)
        for s in self.slots:
            b.put(8, s)
        b.put(8, self.priority).put(12, self.table).put(20, self.station.frequencies)
        for s in self.others:
            b.put(7, s.gs).put(1, s.utc).put(20, s.frequencies)
        return seal(b.octets())


def _squitter(p: bytes) -> Squitter:
    if not sealed(p[:SQUITTER_OCTETS]) or len(p) < SQUITTER_OCTETS:
        raise Bad("squitter check failed")
    b = _Bits(p)
    b.take(1)
    rls, version, spare, iso, change = (b.take(n) for n in (1, 2, 1, 1, 2))
    gs, utc, frame, offset = (b.take(n) for n in (7, 1, 12, 4))
    acks = tuple((b.take(8), b.take(4)) for _ in range(24))
    slots = tuple(b.take(8) for _ in range(12))
    priority, table, frequencies = b.take(8), b.take(12), b.take(20)
    others = tuple(Station(b.take(7), bool(b.take(1)), b.take(20)) for _ in range(2))
    return Squitter(Station(gs, bool(utc), frequencies), frame, offset, acks, slots, others, change,
                    priority, table, version, bool(rls), bool(iso), spare)


# -- link units --------------------------------------------------------------------

def _reversed(p: bytes) -> bytes:
    return bytes(int(f"{b:08b}"[::-1], 2) for b in p)


@dataclass(frozen=True)
class Unit:
    kind: int
    icao: int | None = None
    number: int = 0                   # the aircraft number a confirm assigns
    reason: int = 0
    payload: bytes = b""

    def encode(self) -> bytes:
        body = bytes([self.kind])
        if self.icao is not None:
            body += _reversed(self.icao.to_bytes(3, "big"))
        if self.kind in (CONFIRM, RESUME_CONFIRM):
            body += bytes([self.number, 0, 0, 0])
        elif self.kind in (DENIED, LOGOFF):
            body += bytes([self.reason])
        return seal(body + self.payload)

    @property
    def name(self) -> str:
        return KINDS.get(self.kind, f"type {self.kind:02X}") if self.kind & 1 else "numbered data"


def unit(p: bytes) -> Unit:
    if not sealed(p):
        raise Bad("unit check failed")
    kind, p = p[0], p[1:-2]
    if kind in (DATA, ACKED_DATA) or kind not in KINDS:
        return Unit(kind, payload=p)
    size = {CONFIRM: 7, RESUME_CONFIRM: 7, DENIED: 4, LOGOFF: 4}.get(kind, 3)
    if len(p) < size:
        raise Bad("unit too short")
    icao = int.from_bytes(_reversed(p[:3]), "big")
    if kind in (CONFIRM, RESUME_CONFIRM):
        return Unit(kind, icao, number=p[3], payload=p[size:])
    return Unit(kind, icao, reason=p[3] if size == 4 else 0, payload=p[size:])


def _odd(v: int, bit: int) -> int:
    return v | (bit if v.bit_count() % 2 == 0 else 0)


def _rate(code: int) -> int:
    return RATES[code - 1] if 1 <= code <= 4 else 0


@dataclass(frozen=True)
class Down:
    """A burst from an aircraft."""
    gs: int
    aircraft: int
    units: tuple = ()                 # Unit, or None where the check failed
    want: int = 300                   # bit/s it asks the ground station to send at
    slots: int = 0                    # it asks for besides
    high: bool = False                # for messages of high priority
    utc: bool = False

    def encode(self) -> bytes:
        units = [u.encode() for u in self.units]
        if not 1 <= len(units) <= 15:
            raise ValueError("a burst holds 1 to 15 units")
        head = bytes([_odd(3 | len(units) << 2, 0x80), self.gs | self.utc << 7, self.aircraft,
                      self.slots | self.high << 6, RATES.index(self.want) + 1, 0])
        return seal(head + bytes(len(u) - 1 for u in units)) + b"".join(units)


@dataclass(frozen=True)
class Up:
    """A burst from a ground station: for each aircraft its number, the bit/s it is
    to send at, and its units."""
    gs: int
    to: tuple = ()
    utc: bool = False

    def encode(self) -> bytes:
        if not 1 <= len(self.to) <= 8:
            raise ValueError("a burst addresses 1 to 8 aircraft")
        head, body = bytes([_odd(1 | len(self.to) - 1 << 4, 0x80), self.gs | self.utc << 7]), b""
        for aircraft, rate, units in self.to:
            if len(units) > 15:
                raise ValueError("an aircraft gets at most 15 units a burst")
            units = [u.encode() for u in units]
            head += bytes([aircraft, _odd(RATES.index(rate) + 1 << 1 | len(units) << 4, 1)])
            head += bytes(len(u) - 1 for u in units)
            body += b"".join(units)
        return seal(head) + body


def _units(p: bytes, sizes) -> tuple:
    out = []
    for n in sizes:
        try:
            out.append(unit(p[:n + 1]) if len(p) > n else None)
        except Bad:
            out.append(None)
        p = p[n + 1:]
    return tuple(out)


def parse(p: bytes) -> Squitter | Down | Up:
    """The burst these octets are. Whatever follows it in the burst is ignored."""
    if len(p) < 8:
        raise Bad("too short")
    if not p[0] & 1:
        return _squitter(p)
    gs, utc = p[1] & 0x7F, bool(p[1] >> 7)
    if p[0] & 2:
        end = 6 + (p[0] >> 2 & 15)
        if not sealed(p[:end + 2]):
            raise Bad("header check failed")
        asked = 0 if p[3] & 0x80 else p[3] & 7
        return Down(gs, p[2], _units(p[end + 2:], p[6:end]), _rate(p[4] & 7), asked,
                    not p[3] & 0x80 and bool(p[3] & 0x40), utc)
    end, heads = 2, []
    for _ in range((p[0] >> 4 & 7) + 1):
        if end + 2 > len(p):
            raise Bad("too short")
        n = p[end + 1] >> 4
        heads.append((p[end], _rate(p[end + 1] >> 1 & 7), p[end + 2:end + 2 + n]))
        end += 2 + n
    if not sealed(p[:end + 2]):
        raise Bad("header check failed")
    body, to = p[end + 2:], []
    for aircraft, rate, sizes in heads:
        to.append((aircraft, rate, _units(body, sizes)))
        body = body[sum(sizes) + len(sizes):]
    return Up(gs, tuple(to), utc)


def whole(p: bytes) -> bool:
    """Whether every check in a burst is good."""
    try:
        b = parse(p)
    except Bad:
        return False
    if isinstance(b, Squitter):
        return True
    groups = (b.units,) if isinstance(b, Down) else (units for _, _, units in b.to)
    return all(u is not None for units in groups for u in units)


# -- network units -----------------------------------------------------------------

_FULL = 0x7FFFF


def _put_position(b: _Bits, position) -> None:
    for v, most in zip(position or (180.0, 180.0), (90, 180)):
        if position is not None and not -most <= v <= most:
            raise ValueError(f"no such position: {position}")
        b.put(20, round(v * _FULL / 180) & 0xFFFFF)


def _take_position(b: _Bits):
    lat, lon = ((v - (v >> 19 << 20)) * 180 / _FULL for v in (b.take(20), b.take(20)))
    return (lat, lon) if abs(lat) <= 90 else None


def _flight(text: str) -> bytes:
    if not text.isascii() or len(text) > 6:
        raise ValueError("a flight is at most six characters")
    return text.ljust(6).encode()


@dataclass(frozen=True)
class Report:
    """The start of performance and frequency data."""
    flight: str
    position: tuple | None
    seconds: int                      # UTC, of the day, in twos

    def _head(self, kind: int) -> bytes:
        b = _Bits()
        _put_position(b, self.position)
        return bytes([0xFF, kind]) + _flight(self.flight) + b.put(16, self.seconds // 2).octets()


def _report(p: bytes) -> tuple:
    b = _Bits(p[8:15])
    position = _take_position(b)
    return "".join(chr(c & 0x7F) for c in p[2:8]).strip(), position, b.take(16) * 2


@dataclass(frozen=True)
class Performance(Report):
    """Counts are for 300, 600, 1200 and 1800 bit/s; pairs are this leg's and the last's."""
    leg: int = 0
    gs: int = 0
    frequency: int = 0
    searches: tuple = (0, 0)
    disabled_s: tuple = (0, 0)
    received: tuple = (0, 0, 0, 0)
    damaged: tuple = (0, 0, 0, 0)
    squitters: int = 0
    missed: int = 0
    sent: tuple = (0, 0, 0, 0)
    delivered: tuple = (0, 0, 0, 0)
    cause: int = 0                    # of the last change; the high four bits are not known
    version: int = 1
    utc: bool = False                 # the station keeps UTC

    def encode(self) -> bytes:
        b = _Bits().put(8, self.version).put(8, self.leg).put(7, self.gs).put(1, self.utc)
        b.put(8, self.frequency)
        for now, last in (self.searches, self.disabled_s):
            b.put(16, last).put(16, now)
        for n in self.received[::-1] + self.damaged[::-1]:
            b.put(8, min(n, 255))
        b.put(16, self.squitters).put(8, min(self.missed, 255))
        for n in self.sent[::-1] + self.delivered[::-1]:
            b.put(8, min(n, 255))
        return self._head(PERFORMANCE) + b.put(8, self.cause).octets()


@dataclass(frozen=True)
class Frequencies(Report):
    """For each ground station, whether it keeps UTC and which of its frequencies the
    aircraft hears and is tuned to, a bit for each in the order of the system table."""
    stations: tuple = ()

    def encode(self) -> bytes:
        b = _Bits()
        for gs, utc, heard, tuned in self.stations[:6]:
            b.put(7, gs).put(1, utc).put(20, heard).put(20, tuned)
        return self._head(FREQUENCIES) + b.octets()


@dataclass(frozen=True)
class TablePart:
    version: int
    part: int
    parts: int
    data: bytes

    def encode(self) -> bytes:
        return bytes([0xFF, SYSTEM_TABLE, self.parts - 1 << 4 | self.part]) \
            + _Bits().put(4, 0).put(12, self.version).octets() + self.data


@dataclass(frozen=True)
class TableRequest:
    parts: int                        # a bit for each

    def encode(self) -> bytes:
        return bytes([0xFF, TABLE_REQUEST]) + self.parts.to_bytes(2, "little")


@dataclass(frozen=True)
class Other:
    """Enveloped data, which is ACARS, and anything not known here."""
    kind: int | None
    data: bytes

    def encode(self) -> bytes:
        return (b"" if self.kind is None else bytes([0xFF, self.kind])) + self.data


def network(p: bytes) -> Performance | Frequencies | TablePart | TableRequest | Other:
    if len(p) < 2 or p[0] != 0xFF:
        return Other(None, p)
    kind = p[1]
    if kind == PERFORMANCE and len(p) >= 47:
        u16 = [int.from_bytes(p[k:k + 2], "little") for k in (19, 21, 23, 25, 35)]
        four = [tuple(p[k:k + 4][::-1]) for k in (27, 31, 38, 42)]
        return Performance(*_report(p), p[16], p[17] & 0x7F, p[18], (u16[1], u16[0]), (u16[3], u16[2]),
                           four[0], four[1], u16[4], p[37], four[2], four[3], p[46], p[15], bool(p[17] >> 7))
    if kind == FREQUENCIES and len(p) >= 15:
        rows = []
        for k in range(15, len(p) - 5, 6):
            b = _Bits(p[k:k + 6])
            rows.append((b.take(7), bool(b.take(1)), b.take(20), b.take(20)))
        return Frequencies(*_report(p), tuple(rows))
    if kind == SYSTEM_TABLE and len(p) >= 5:
        return TablePart(int.from_bytes(p[3:5], "little") >> 4, p[2] & 15, (p[2] >> 4) + 1, p[5:])
    if kind == TABLE_REQUEST and len(p) >= 4:
        return TableRequest(int.from_bytes(p[2:4], "little"))
    return Other(kind, p[2:])


# -- the system table --------------------------------------------------------------

@dataclass(frozen=True)
class Ground:
    """A ground station in the system table. ``channels`` are (Hz, slot offset), highest
    frequency first."""
    gs: int
    position: tuple
    channels: tuple
    utc: bool = True
    version: int = 0


@dataclass(frozen=True)
class Table:
    version: int = 0
    grounds: tuple = field(default=())

    def encode(self) -> bytes:
        out = b""
        for g in self.grounds:
            b = _Bits().put(7, g.gs).put(1, g.utc)
            _put_position(b, g.position)
            b.put(3, g.version).put(5, len(g.channels))
            for hz, slot in g.channels:
                for digit in f"{round(hz / 100):06d}"[::-1]:
                    b.put(4, int(digit))
                b.put(8, slot)
            out += b.octets()
        return out

    def parts(self, size: int = 200) -> list[TablePart]:
        data = self.encode()
        cut = [data[k:k + size] for k in range(0, len(data), size)] or [b""]
        if len(cut) > 16:
            raise ValueError("the system table is longer than sixteen parts")
        return [TablePart(self.version, k, len(cut), p) for k, p in enumerate(cut)]

    def ground(self, gs: int) -> Ground | None:
        return next((g for g in self.grounds if g.gs == gs), None)


def table(parts: dict[int, TablePart]) -> Table:
    """The table that all of its parts make."""
    data, grounds = b"".join(parts[k].data for k in sorted(parts)), []
    while len(data) >= 7 and any(data):
        b = _Bits(data)
        gs, utc, position, version, count = b.take(7), b.take(1), _take_position(b), b.take(3), b.take(5)
        if len(data) < 7 + 4 * count:
            raise Bad("system table cut short")
        channels = []
        for _ in range(count):
            digits = [b.take(4) for _ in range(6)]
            if max(digits) > 9:
                raise Bad("system table frequency")
            channels.append((sum(d * 10 ** k for k, d in enumerate(digits)) * 100, b.take(8) & 15))
        grounds.append(Ground(gs, position, tuple(channels), bool(utc), version))
        data = data[7 + 4 * count:]
    return Table(next(iter(parts.values())).version, tuple(grounds))
