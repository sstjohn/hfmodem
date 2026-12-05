# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Passive SafecomLink-style envelopes and advertised-station history.

The application check algorithm is unknown. A syntactically complete envelope
always has an unverified check, independently of its transport's packet CRC.
"""
from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from dataclasses import dataclass, replace
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .rup import Observation


@dataclass(frozen=True)
class BeaconTag:
    raw: str
    rank: int
    status_letter: str
    services: str


def beacon_tag(raw: str) -> BeaconTag | None:
    if not re.fullmatch(r'[0-9][A-P]', raw):
        return None
    bits = ord(raw[1]) - ord('A')
    names = ((1, 'VMail'), (2, 'email'), (4, 'AI'), (8, 'BBS'))
    services = ' '.join(name for bit, name in names if bits & bit) or 'none'
    return BeaconTag(raw, int(raw[0]), raw[1], services)


def safe_text(data: bytes, *, broadcast: bool = False) -> str:
    try:
        text = data.decode("utf-8" if broadcast else "cp437")
    except UnicodeDecodeError:
        text = data.decode("cp437")
    return "".join(c if c.isprintable() else f"\\x{ord(c):02x}" for c in text)


@dataclass(frozen=True)
class Envelope:
    raw: bytes
    fields: tuple[bytes, bytes, bytes, bytes, bytes]
    first_heard: float
    last_heard: float
    source: str = ""
    frequency_hz: float | None = None
    check_status: str = "unverified"
    epoch: int = 0

    @property
    def type(self) -> bytes:
        return self.fields[0]

    @property
    def sender(self) -> bytes:
        return self.fields[1]

    @property
    def locator(self) -> str | None:
        data = self.fields[3]
        if self.type == b"1" and re.fullmatch(rb"[A-Ra-r]{2}[0-9]{2}(?:[A-Xa-x]{2})?", data):
            return data.decode("ascii").upper()
        return None

    @property
    def cq_slot(self) -> tuple[bytes, int] | None:
        if self.type == b"2" and (m := re.fullmatch(rb"(.+)-([0-9]+)", self.sender)):
            return m[1], int(m[2])
        return None

    @property
    def body(self) -> bytes | None:
        if self.type != b"3":
            return None
        try:
            return base64.b64decode(self.fields[3], validate=True)
        except (ValueError, binascii.Error):
            return None

    def render(self) -> str:
        meaning = {b"1": "Beacon", b"2": "CQ", b"3": "Broadcast"}.get(self.type, "Envelope")
        text = f"{meaning} {safe_text(self.sender)}  {safe_text(self.raw)}"
        tag = beacon_tag(safe_text(self.fields[2])) if self.type == b"1" else None
        if tag:
            text += f"  rank {tag.rank} services {tag.services}"
        if self.cq_slot:
            text += f"  possible slot {self.cq_slot[1]}"
        if self.body is not None:
            text += f"  {safe_text(self.body, broadcast=True)}"
        elif self.type == b"3":
            text += "  invalid Base64"
        return text + "  check unverified"


@dataclass(frozen=True)
class Fragment:
    raw: bytes
    reason: str
    first_heard: float
    last_heard: float
    source: str
    epoch: int = 0


class Parser:
    """Bounded five-field framing, independent of packet and repeat timing."""

    def __init__(self, *, max_bytes: int = 4096, timeout: float = 30):
        if max_bytes < 2 or timeout <= 0:
            raise ValueError("invalid envelope limits")
        self.max_bytes, self.timeout = max_bytes, timeout
        self._buf = bytearray()
        self._opened = None
        self._source = None
        self._epoch = 0
        self._last = 0.0

    def gap(self, reason: str, now: float | None = None) -> list[Fragment]:
        out = []
        if self._buf:
            out.append(Fragment(bytes(self._buf), reason, self._opened,
                                self._last if now is None else now, self._source, self._epoch))
        self._buf.clear()
        self._opened = None
        return out

    def advance(self, now: float):
        if self._opened is not None and now - self._opened >= self.timeout:
            return self.gap("expiry", now)
        return []

    def feed(self, data: bytes, now: float, *, source: str = "",
             frequency_hz: float | None = None, epoch: int = 0) -> list[Envelope | Fragment]:
        out = self.advance(now)
        if self._buf and (source != self._source or epoch != self._epoch):
            out.extend(self.gap("source/epoch", now))
        for c in data:
            if c == ord("<"):
                out.extend(self.gap("fresh opener", now))
                self._opened, self._source, self._epoch = now, source, epoch
            elif not self._buf:
                self._opened, self._source, self._epoch = now, source, epoch
            if len(self._buf) >= self.max_bytes:
                out.extend(self.gap("overflow", now))
                continue
            self._buf.append(c)
            self._last = now
            if c == ord(">"):
                raw = bytes(self._buf)
                fields = tuple(raw[1:-1].split(b"|"))
                if (raw.startswith(b"<") and len(fields) == 5
                        and len(fields[-1]) == 1 and 0x20 <= fields[-1][0] <= 0x7e):
                    out.append(Envelope(raw, fields, self._opened, now, source, frequency_hz, epoch=epoch))
                    self._buf.clear()
                    self._opened = None
                else:
                    out.extend(self.gap("malformed" if raw.startswith(b"<") else "orphan", now))
        return out


@dataclass(frozen=True)
class Station:
    advertised_call: bytes
    first_heard: float
    last_heard: float
    frequency_hz: float | None
    source: str
    last_type: bytes
    locator: str | None
    tentative_slot: int | None
    raw_metadata: tuple[bytes, bytes]
    check_status: str
    occurrences: int
    first_epoch: int = 0
    epoch: int = 0
    p1_beacon: Envelope | None = None
    rup_beacon: Observation | None = None

    def age(self, now: float, epoch: int | None = None) -> float | None:
        if epoch is not None and epoch != self.epoch:
            return None
        return max(0, now - self.last_heard)


class StationList:
    """Bounded station history of P1 envelope occurrences and RUP beacons."""

    def __init__(self, max_stations: int = 256):
        if max_stations <= 0:
            raise ValueError("station limit must be positive")
        self.max_stations = max_stations
        self.entries: OrderedDict[bytes, Station] = OrderedDict()

    def heard(self, message: Envelope) -> Station:
        call = message.sender
        old = self.entries.pop(call, None)
        slot = message.cq_slot
        first = message.first_heard
        if old:
            first = min(first, old.first_heard) if old.first_epoch == message.epoch else old.first_heard
        station = Station(call, first,
                          message.last_heard, message.frequency_hz, message.source,
                          message.type, message.locator, slot[1] if slot else None,
                          (message.fields[2], message.fields[3]), message.check_status,
                          old.occurrences + 1 if old else 1,
                          old.first_epoch if old else message.epoch, message.epoch,
                          message if message.type == b'1' else old.p1_beacon if old else None,
                          old.rup_beacon if old else None)
        return self._store(call, station, old)

    def heard_rup(self, observation: Observation, fs: int, frequency_hz=None) -> Station | None:
        if observation.call is None:
            return None
        call = observation.call.encode('ascii')
        old = self.entries.pop(call, None)
        first, last = observation.first_sample / fs, observation.end_sample / fs
        if old:
            first = min(first, old.first_heard) if old.first_epoch == observation.epoch else old.first_heard
        station = Station(call, first, last,
                          frequency_hz, observation.source, b'1', observation.locator, None,
                          (observation.tag.raw.encode('ascii'), (observation.locator or '').encode('ascii')),
                          'CRC valid', old.occurrences + 1 if old else 1,
                          old.first_epoch if old else observation.epoch, observation.epoch,
                          old.p1_beacon if old else None, observation)
        return self._store(call, station, old)

    def _store(self, call, station, old):
        # RUP's longer acquisition window can deliver an older beacon after P1.
        if old and old.epoch == station.epoch and old.last_heard > station.last_heard:
            station = replace(old, first_heard=station.first_heard,
                              occurrences=station.occurrences,
                              p1_beacon=station.p1_beacon, rup_beacon=station.rup_beacon)
        self.entries[call] = station
        while len(self.entries) > self.max_stations:
            self.entries.popitem(last=False)
        return station
