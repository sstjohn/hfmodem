# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Maritime DSC calls as characters.

The ten-bit character is selcall's. A call here is its DX characters from the
doubled format specifier to the last of the three end characters, with the
error check after the first of them.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import xor

AREA, DISTRESS, GROUP, ALL_SHIPS, INDIVIDUAL, AUTOMATIC = 102, 112, 114, 116, 120, 123
ROUTINE, CONNECTION, SAFETY, URGENCY = 100, 106, 108, 110
SIMPLEX, DUPLEX, END_OF_CALL, DATA, FEC, ARQ = 100, 101, 105, 106, 113, 115
UNABLE, J3E, DISTRESS_ACK, DISTRESS_RELAY, TEST, POSITION = 104, 109, 110, 112, 118, 121
NONE = 126
ACK_RQ, ACK_BQ, EOS = 117, 122, 127
ENDS = (ACK_RQ, ACK_BQ, EOS)
PHASE_DX = 125
PHASE_RX = tuple(range(111, 103, -1))
MAX_CHARS = 44

FORMATS = {AREA: "area", DISTRESS: "distress", GROUP: "group", ALL_SHIPS: "all ships",
           INDIVIDUAL: "individual", AUTOMATIC: "automatic"}
CATEGORIES = {ROUTINE: "routine", CONNECTION: "connection", SAFETY: "safety",
              URGENCY: "urgency", DISTRESS: "distress"}
FIRST = {SIMPLEX: "F3E/G3E", DUPLEX: "F3E/G3E duplex", 103: "polling", UNABLE: "unable to comply",
         END_OF_CALL: "end of call", DATA: "data", J3E: "J3E", DISTRESS_ACK: "distress acknowledgment",
         DISTRESS_RELAY: "distress relay", FEC: "FEC telex", ARQ: "ARQ telex", TEST: "test",
         POSITION: "position", NONE: ""}
SECOND = {100: "no reason given", 101: "congestion", 102: "busy", 103: "queued", 104: "barred",
          105: "no operator", 106: "operator unavailable", 107: "equipment disabled",
          108: "channel unusable", 109: "mode unusable", 110: "neutral transport",
          111: "medical transport", 112: "pay phone", 113: "facsimile",
          **{120 + n: f"{n} tries left" for n in range(6)}, NONE: ""}
NATURES = {100: "fire", 101: "flooding", 102: "collision", 103: "grounding", 104: "listing",
           105: "sinking", 106: "adrift", 107: "undesignated", 108: "abandoning",
           109: "piracy", 110: "overboard", 112: "epirb"}


@dataclass(frozen=True)
class Call:
    format: int
    frm: str
    #: An MMSI; for an area, (north, west, degrees south, degrees east); empty
    #: when the format itself says who is called.
    to: str | tuple = ""
    category: int = ROUTINE
    first: int = NONE
    second: int = NONE
    #: What the called station receives on, then what it sends on: hertz, a
    #: channel as sent, or None.
    frequencies: tuple = (None, None)
    position: tuple | None = None
    number: str = ""
    end: int = EOS
    distressed: str = ""
    nature: int | None = None
    time: str = ""
    subsequent: int = J3E
    #: Receive only.
    check_ok: bool = True
    erasures: int = 0

    @property
    def distress(self) -> bool:
        """An alert, an acknowledgment of one or a relay of one."""
        return self.format == DISTRESS or self.category == DISTRESS \
            or self.first in (DISTRESS_ACK, DISTRESS_RELAY)

    @property
    def kind(self) -> str:
        if self.format == DISTRESS:
            return "distress"
        if self.first == DISTRESS_RELAY and self.end == ACK_BQ:
            return "distress relay acknowledgment"
        if self.first == DISTRESS_ACK and self.frm == self.distressed:
            return "distress cancel"
        return {DISTRESS_ACK: "distress acknowledgment", DISTRESS_RELAY: "distress relay",
                TEST: "test", POSITION: "position", UNABLE: "unable"}.get(self.first, "call")


def _pairs(digits: str) -> list[int]:
    return [int(digits[i:i + 2]) for i in range(0, len(digits), 2)]


def _digits(chars) -> str:
    if any(c is None or c > 99 for c in chars):
        raise ValueError("not digits")
    return "".join(f"{c:02d}" for c in chars)


def mmsi_chars(mmsi: str) -> list[int]:
    if not (isinstance(mmsi, str) and mmsi.isascii() and mmsi.isdigit() and len(mmsi) == 9):
        raise ValueError(f"an MMSI is nine digits, not {mmsi!r}")
    return _pairs(mmsi + "0")


def _quadrant(lat: float, lon: float) -> int:
    return (2 if lat < 0 else 0) + (1 if lon < 0 else 0)


def _signed(quadrant: str, lat: float, lon: float) -> tuple[float, float]:
    if quadrant not in "0123":
        raise ValueError("no such quadrant")
    q = int(quadrant)
    return (-lat if q & 2 else lat), (-lon if q & 1 else lon)


def position_chars(position) -> list[int]:
    if position is None:
        return [99] * 5
    lat, lon = position
    if not (abs(lat) <= 90 and abs(lon) <= 180):
        raise ValueError(f"no such position: {lat} {lon}")
    a, o = round(abs(lat) * 60), round(abs(lon) * 60)
    return _pairs(f"{_quadrant(lat, lon)}{a // 60:02d}{a % 60:02d}{o // 60:03d}{o % 60:02d}")


def chars_position(chars) -> tuple[float, float] | None:
    d = _digits(chars)
    if d == "9" * 10:
        return None
    lat, lon = int(d[1:3]) + int(d[3:5]) / 60, int(d[5:8]) + int(d[8:]) / 60
    if lat > 90 or lon > 180 or int(d[3:5]) > 59 or int(d[8:]) > 59:
        raise ValueError("no such position")
    return _signed(d[0], lat, lon)


def _area_chars(area) -> list[int]:
    north, west, south, east = area
    if not (abs(north) <= 90 and abs(west) <= 180 and 0 <= south <= 99 and 0 <= east <= 99) \
            or any(v != int(v) for v in area):
        raise ValueError(f"an area is whole degrees, not {area!r}")
    return _pairs(f"{_quadrant(north, west)}{abs(int(north)):02d}{abs(int(west)):03d}"
                  f"{int(south):02d}{int(east):02d}")


def _chars_area(chars) -> tuple:
    d = _digits(chars)
    return (*_signed(d[0], int(d[1:3]), int(d[3:6])), int(d[6:8]), int(d[8:]))


def covers(area, position) -> bool:
    """Whether a position is in an area, which runs south and east of its corner."""
    north, west, south, east = area
    lat, lon = position
    return north - south <= lat <= north and (lon - west) % 360 <= east


def _frequency_chars(frequencies, first: int) -> list[int]:
    fine = first in (FEC, ARQ, UNABLE) and any(f % 100 for f in frequencies
                                               if isinstance(f, (int, float)))
    step, out = 10 if fine else 100, []
    for f in frequencies:
        if f is None:
            out += [NONE] * (3 + fine)
        elif isinstance(f, str) or f % step or not 0 < f < 30e6:
            raise ValueError(f"a frequency is a multiple of {step} Hz below 30 MHz, not {f}")
        else:
            out += _pairs(f"4{int(f) // 10:07d}" if fine else f"{int(f) // 100:06d}")
    return out


def _take_frequency(m: list) -> tuple:
    head, rest = m[:3], m[3:]
    if head == [NONE] * 3:
        return None, rest
    d = _digits(head)
    if d[0] == "4":
        return int(d[1:] + _digits(m[3:4])) * 10, m[4:]
    if d[0] in "012":
        return int(d) * 100, rest
    if d[0] == "3":
        return f"channel {int(d[1:])}", rest
    return (f"VHF {int(d[2:])}" if d[0] == "9" else d), rest


def time_chars(time: str) -> list[int]:
    if not time:
        return [88, 88]
    if not (len(time) == 4 and time.isascii() and time.isdigit()
            and time[:2] < "24" and time[2:] < "60"):
        raise ValueError(f"a time is HHMM in UTC, not {time!r}")
    return _pairs(time)


def _chars_time(chars) -> str:
    return "" if chars in ([], [88, 88], [NONE, NONE]) else _digits(chars)


def _event_chars(c: Call) -> list[int]:
    if c.nature not in NATURES:
        raise ValueError(f"no such distress: {c.nature!r}")
    return [c.nature] + position_chars(c.position) + time_chars(c.time) + [c.subsequent]


def encode(c: Call) -> list[int]:
    """The DX characters of a call."""
    if c.end not in ENDS:
        raise ValueError(f"no such end: {c.end}")
    if c.format == DISTRESS:
        body = mmsi_chars(c.frm) + _event_chars(c)
    elif c.format in (AREA, GROUP, ALL_SHIPS, INDIVIDUAL):
        body = {AREA: _area_chars, ALL_SHIPS: lambda _: []}.get(c.format, mmsi_chars)(c.to)
        body += [c.category] + mmsi_chars(c.frm) + [c.first]
        if c.distress:
            body += (mmsi_chars(c.distressed) if c.distressed else [NONE] * 5) + _event_chars(c)
        else:
            body.append(c.second)
            if c.first == POSITION and c.end == ACK_BQ:
                body += [NONE] * 8 if c.position is None else \
                    position_chars(c.position) + [NONE] + time_chars(c.time)
            elif c.position is not None:
                body += [55] + position_chars(c.position)
            else:
                body += _frequency_chars(c.frequencies, c.first)
    else:
        raise ValueError(f"no such format to send: {c.format}")
    dx = [c.format, c.format] + body + [c.end]
    return dx + [reduce(xor, dx[1:]), c.end, c.end]


def air_chars(dx: list[int]) -> list[int]:
    """The phasing sequence, then the DX characters with each repeated five later."""
    rx = [*PHASE_RX, *dx[:-2]]
    return [c for pair in zip([PHASE_DX] * 6 + dx, rx) for c in pair]


def end_at(dx: list, bare: list) -> int | None:
    """Where the call's first end character is, once the last has been read.

    ``bare`` is each character from its DX copy alone: the last two end
    characters have no other."""
    m = len(dx) - 4
    if m < 13:
        return None
    votes = [dx[m], bare[m + 2], bare[m + 3]]
    return m if any(votes.count(e) >= 2 and dx[m] in (e, None) for e in ENDS) else None


def decode(dx: list) -> Call | None:
    """A call from its DX characters (None where unread), or None if who sent
    it cannot be told."""
    if len(dx) < 17:
        return None
    formats = [c for c in dx[:2] if c in FORMATS]
    if not formats or formats[0] != formats[-1] \
            or len(formats) < 2 and formats[0] in (DISTRESS, ALL_SHIPS):
        return None
    fmt = formats[0]
    tail = [dx[-4], dx[-2], dx[-1]]
    end = next((e for e in ENDS if tail.count(e) >= 2), None)
    if end is None and fmt == DISTRESS and len(dx) == 20:
        end = EOS
    if end is None:
        return None
    body, check = dx[2:-4], dx[-3]
    lost = sum(c is None for c in body) + (check is None)
    ok = not lost and reduce(xor, body, fmt ^ end) == check
    f = dict(format=fmt, end=end, erasures=lost, check_ok=ok)
    try:
        if fmt == DISTRESS:
            f |= dict(frm=_digits(body[:5])[:9], category=DISTRESS)
            rest = body[5:]
        else:
            n = 0 if fmt == ALL_SHIPS else 5
            if n:
                f["to"] = _chars_area(body[:5]) if fmt == AREA else _digits(body[:5])[:9]
            f |= dict(category=body[n], frm=_digits(body[n + 1:n + 6])[:9], first=body[n + 6])
            rest = body[n + 7:]
        if f["category"] not in CATEGORIES:
            return None
    except (ValueError, IndexError):
        return None
    try:
        f |= _message(fmt, f, rest)
    except (ValueError, IndexError):
        f["check_ok"] = False
    return Call(**f)


def _message(fmt: int, f: dict, m: list) -> dict:
    if f["category"] == DISTRESS:
        out = {}
        if fmt != DISTRESS:
            out["distressed"] = "" if m[:5] == [NONE] * 5 else _digits(m[:5])[:9]
            m = m[5:]
        return out | dict(nature=m[0], position=chars_position(m[1:6]),
                          time=_chars_time(m[6:8]), subsequent=m[8])
    out, m = dict(second=m[0]), m[1:]
    if fmt == AUTOMATIC:
        at = min(m.index(c) for c in (105, 106) if c in m)
        out["number"] = _digits(m[at + 1:])[m[at] == 105:]
        if f["first"] == END_OF_CALL and f["end"] != ACK_RQ:
            return out
        m = m[:at]
    if m[0] == 55:
        return out | dict(position=chars_position(m[1:6]), time=_chars_time(m[6:8]))
    if f["first"] == POSITION and f["end"] == ACK_BQ and m[0] != NONE:
        return out | dict(position=chars_position(m[:5]), time=_chars_time(m[6:8]))
    rx, m = _take_frequency(m)
    tx, _ = _take_frequency(m) if m else (None, m)
    return out | dict(frequencies=(rx, tx))
