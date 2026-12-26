# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The two ends of an HFDL channel: an aircraft that logs on, and the ground station
that keeps its time and shares out its slots.

Neither knows of audio or of a clock. Each is told what was received and when
(``receive``), and is asked for each slot in turn whether it has something to send
(``burst``). Slots are counted from the start of a frame numbered 0, thirteen to a
frame. Messages are ACARS; the direct link service is the only one spoken.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from . import acars, code as C, pdu as D

FRAME_S = 32.0
SLOTS = 13
SLOT_S = FRAME_S / SLOTS
DAY_FRAMES = 2700
UNITS = 4                             # a burst from an aircraft, one acknowledgment bit each
TRIES = 6                             # of one message, and in a row before the link is given up
LOST_FRAMES = 5
SILENT_FRAMES = 40
POLL_FRAMES = 8
AGAIN_FRAMES = 3
RESPONSE = "_\x7f"
LINK_TEST = "Q0"                      # tells the ground the registration, after a logon

#: S/N in 3 kHz, as the receiver reports it, from which each speed is asked for.
SPEEDS = ((15.0, 1800), (8.0, 1200), (3.0, 600))


@dataclass
class Event:
    kind: str
    icao: int = 0
    text: str = ""
    block: acars.Block | None = None
    pdu: object = None


def ack_index(slot: int, frame: int) -> int:
    """Where the squitter of ``frame`` acknowledges ``slot``; it does if 0 to 23."""
    f, k = divmod(slot, SLOTS)
    return (f - frame + 3) * 12 + k - 11


def granted(sq: D.Squitter, frame: int) -> dict[int, int]:
    """The slots a squitter hands out."""
    return {frame * SLOTS + (3 + i if i < 10 else 4 + i): code for i, code in enumerate(sq.slots)}


def ack_bits(units) -> int:
    ok = [u is not None for u in units]
    if len(ok) > UNITS:
        ok = [all(ok[k:k + 2]) for k in range(0, len(ok), 2)]
    return sum(good << k for k, good in enumerate(ok[:4]))


def acked(bits: int, k: int, count: int) -> bool:
    return bool(bits >> (k // 2 if count > UNITS else k) & 1)


def speed(snr_db: float) -> int:
    return next((rate for least, rate in SPEEDS if snr_db >= least), 300)


def fitting(size: int, rate: int, slots: int) -> C.Mode | None:
    """The mode for this many octets: at ``rate`` or below if it can be, the fewest
    slots first."""
    order = [r for r in C.RATES[::-1] if r <= rate] + [r for r in C.RATES if r > rate]
    for r in order:
        for s in range(1, slots + 1):
            if C.mode(r, s).octets >= size:
                return C.mode(r, s) if r >= rate or s == slots else \
                    next(C.mode(q, s) for q in order if C.mode(q, s).octets >= size)
    return None


def _split(text: str, one: int, most: int) -> list[str]:
    if len(text) <= one:
        return [text]
    return [text[k:k + most] for k in range(0, len(text), most)]


def _enveloped(b: acars.Block, kind: int = D.DATA) -> D.Unit:
    return D.Unit(kind, payload=D.Other(D.ENVELOPED, b.encode()).encode())


#: Octets that a block takes besides its text.
BLOCK = len(_enveloped(acars.Block("", RESPONSE)).encode())


@dataclass(eq=False)
class _Out:
    """Something waiting to go, or gone and not yet acknowledged."""
    unit: D.Unit
    what: "Sending | None" = None
    block: str = ""
    tries: int = 0
    sent: int = 0                     # frame
    once: bool = False                # not worth repeating


@dataclass(eq=False)
class Sending:
    """A message on its way, in one or more blocks."""
    label: str
    text: str
    left: int = 0
    blocks: int = 0
    out: list = field(default_factory=list)
    failed: bool = False


class _Joiner:
    """Messages put together from their blocks, each taken once."""

    def __init__(self) -> None:
        self.parts: dict[str, dict[str, acars.Block]] = {}
        self.last = ""
        self.done: list[str] = []

    def restart(self, fresh: bool) -> None:
        """Forget a message that is only partly here, so that it can come whole, and
        the last block too if the other end no longer knows it."""
        if self.parts or fresh:
            self.parts, self.last = {}, ""

    def take(self, b: acars.Block) -> acars.Block | None:
        if not b.down:
            if b.block == self.last:
                return None
            self.last = b.block
            held = self.parts.setdefault("", {})
            held[str(len(held))] = b
        else:
            key = b.flight + b.number[:3]
            if key in self.done:
                return None
            held = self.parts.setdefault(key, {})
            held[b.number[3:]] = b
            final = [k for k, p in held.items() if not p.more]
            if not final or len(held) != ord((final[0] or "A")[0]) - 64:
                return None
            self.done = self.done[-20:] + [key]
        if b.more and not b.down:
            return None
        parts = self.parts.pop("" if not b.down else key)
        return replace(b, text="".join(parts[k].text for k in sorted(parts, key=lambda k: (len(k), k))),
                       more=False)


class _End:
    def __init__(self, tell) -> None:
        self.tell = tell or (lambda event: None)
        self.zero: float | None = None

    def start(self, slot: int) -> float:
        return self.zero + slot * SLOT_S

    def slot_at(self, t: float) -> int:
        return round((t - self.zero) / SLOT_S)


# -- the aircraft ------------------------------------------------------------------

class Aircraft(_End):
    OFF, LOGGING_ON, ON = "off", "logging on", "logged on"

    def __init__(self, icao: int, registration: str, flight: str = "", *, gs: int = 0,
                 position: tuple | None = None, tell=None, rng: random.Random | None = None) -> None:
        super().__init__(tell)
        self.icao, self.registration, self.flight = icao, registration.upper(), ""
        D.Unit(D.LOGON_DLS, icao).encode()
        self.fly(flight)
        self.only = gs
        self.position = None
        if position is not None:
            self.move(position)
        self.rng = rng or random.Random()
        self.state = self.OFF
        self.squitter: D.Squitter | None = None
        self.frame = -1               # of the last squitter, counted on past midnight
        self.number = self.last_number = 0
        self.rate = 300               # to send at
        self.want = 300               # to be sent at
        self.map: dict[int, int] = {}
        self.queue: list[_Out] = []
        self.flying: dict[int, tuple[int, list[_Out]]] = {}
        self.pick: int | None = None  # the random-access slot to use
        self.wait = 0                 # frame before which not to log on
        self.attempts = 0
        self.wanted = False
        self.was_on = False
        self.joiner = _Joiner()
        self.blocks = self.messages = self.leg = 0
        self.table_parts: dict[int, D.TablePart] = {}
        self.table: D.Table | None = None
        self.asked_table = float("-inf")   # frame
        self.unheard = 0              # bursts in a row that nobody acknowledged
        self.count = {k: {r: 0 for r in C.RATES} for k in ("received", "damaged", "sent", "delivered")}
        self.squitters = self.missed = self.searches = 0

    # -- asked for -----------------------------------------------------------------

    def move(self, position: tuple) -> None:
        D.Performance("", position, 0).encode()
        self.position = position

    def fly(self, flight: str) -> None:
        acars.Block(self.registration, RESPONSE, block="0", flight=flight.upper()).encode()
        self.flight = flight.upper()

    def log_on(self) -> None:
        self.wanted = True
        self.attempts = self.wait = 0

    def log_off(self) -> None:
        if self.state != self.ON:
            self.wanted = False
            self._state(self.OFF)
            return
        self.queue.append(_Out(D.Unit(D.LOGOFF, self.icao, reason=6)))

    def send(self, text: str, label: str = "H1") -> Sending:
        if not text.isascii() or not text:
            raise ValueError("a message is plain text")
        return self._send(text, label)

    def _send(self, text: str, label: str) -> Sending:
        room = acars.MOST_TEXT - 10
        one, most = (max(1, min(room, C.mode(self.rate, s).octets - 9 - BLOCK - 11)) for s in (1, 2))
        parts = _split(text, one, most)
        if len(parts) > 26:
            raise ValueError("the message is too long")
        what = Sending(label, text, len(parts), len(parts))
        number = f"M{self.messages % 100:02d}"
        blocks = [acars.Block(self.registration, label, part, str((self.blocks + k) % 10),
                              number=number + chr(65 + k), flight=self.flight, more=k < len(parts) - 1)
                  for k, part in enumerate(parts)]
        what.out = [_Out(_enveloped(b, D.ACKED_DATA), what) for b in blocks]
        self.messages += 1
        self.blocks += len(parts)
        self.queue += what.out
        return what

    # -- told ----------------------------------------------------------------------

    def receive(self, at: float, data: bytes, snr_db: float = 0.0, rate: int = 300) -> None:
        try:
            p = D.parse(data)
        except D.Bad:
            return
        if isinstance(p, D.Squitter):
            if not self.only or p.station.gs == self.only:
                self._squitter(at, p, snr_db)
        elif isinstance(p, D.Up) and self.squitter and p.gs == self.squitter.station.gs:
            for number, speed_, units in p.to:
                self._uplink(number, speed_, units, rate)

    def _squitter(self, at: float, sq: D.Squitter, snr_db: float) -> None:
        new = self.squitter is None
        if not new and sq.station.gs != self.squitter.station.gs:
            self._reset("another ground station")
            new = True
        if new:
            self.wait = min(self.wait, sq.frame)
        frame = sq.frame if new else self.frame + max(1, round((at - self.start(self.frame * SLOTS)) / FRAME_S))
        if not new and frame % DAY_FRAMES != sq.frame:
            self._reset("the ground station's frames jumped")
            frame, new = sq.frame, True
        self.squitters += 1
        self.missed += 0 if new else frame - self.frame - 1
        self.squitter, self.frame = sq, frame
        self.zero = at - frame * FRAME_S
        self.want = speed(snr_db)
        self.map = {n: c for n, c in self.map.items() if n > frame * SLOTS} | granted(sq, frame)
        self.tell(Event("SQUITTER", pdu=sq))
        self._acknowledged()
        self.pick = None
        if self.state == self.OFF and self.wanted and frame >= self.wait and sq.change != 3:
            self.searches += self.attempts == 0
            self.attempts += 1
            self.wait = frame + AGAIN_FRAMES + self.rng.randrange(min(8, 1 << self.attempts))
            self.pick = self._random()
        elif self.state == self.LOGGING_ON and frame >= self.wait:
            self._state(self.OFF)
        elif self.state == self.ON:
            if (sq.table and (self.table is None or self.table.version != sq.table)
                    and not 0 <= frame - self.asked_table < 2 * POLL_FRAMES):
                self.asked_table = frame
                self.queue.append(_Out(D.Unit(D.DATA, payload=D.TableRequest(self._missing(sq.table)).encode())))
            tries = max((o.tries for o in self.queue), default=0)
            if self.queue and self.number not in self.map.values() and self.rng.random() < 1 / (1 + tries):
                self.pick = self._random()

    def _missing(self, version: int) -> int:
        have = [p for p in self.table_parts.values() if p.version == version]
        return sum(1 << k for k in range(have[0].parts) if k not in self.table_parts) if have else 0xFFFF

    def _random(self) -> int | None:
        free = [n for n, c in self.map.items() if c == D.RANDOM_SLOT and n >= self.frame * SLOTS + 3]
        return self.rng.choice(free) if free else None

    def _acknowledged(self) -> None:
        for n in [n for n in self.flying if ack_index(n, self.frame) <= 23]:
            i = ack_index(n, self.frame)
            number, out = self.flying.pop(n)
            who, bits = self.squitter.acks[i] if i >= 0 else (0, 0)
            got = [who == number and acked(bits, k, len(out)) for k in range(len(out))]
            self.unheard = 0 if any(got) else self.unheard + 1
            for o, good in reversed(list(zip(out, got))):
                if good:
                    self._arrived(o)
                elif not o.once:
                    self._again(o)
        if self.unheard >= TRIES:
            self._reset("no acknowledgment")

    def _arrived(self, o: _Out) -> None:
        if o.unit.kind == D.LOGOFF:
            self.wanted = self.was_on = False
            self._reset("asked for")
        if o.what is not None:
            o.what.left -= 1
            if not o.what.left and o.what.text:
                self.tell(Event("DELIVERED", self.icao, o.what.text))

    def _again(self, o: _Out) -> None:
        o.tries += 1
        if o.what is not None and o.what.failed:
            return
        if o.tries < 2 * TRIES:
            self.queue.insert(0, o)
        elif o.what is not None:
            o.what.failed = True
            self.queue = [q for q in self.queue if q.what is not o.what]
            if o.what.text:
                self.tell(Event("FAILED", self.icao, o.what.text))

    def _uplink(self, number: int, rate: int, units, at_rate: int) -> None:
        mine = self.state == self.ON and number in (0, self.number)
        if mine:
            for u in units:
                self.count["received" if u else "damaged"][at_rate] += 1
        for u in units:
            if u is None:
                continue
            if u.icao == self.icao:
                if u.kind in (D.CONFIRM, D.RESUME_CONFIRM) and self.state != self.OFF and u.number in D.AIRCRAFT:
                    if self.state != self.ON:
                        self.joiner.restart(u.number != self.last_number)
                        waiting, self.queue = self.queue, []
                        self._send("", LINK_TEST)
                        self.queue += waiting
                    self.number, self.rate, self.attempts, self.unheard = u.number, rate or 300, 0, 0
                    self.was_on, self.last_number = True, u.number
                    self._state(self.ON, f"aircraft number {u.number}")
                elif u.kind == D.DENIED:
                    self.wait = self.frame + 4 * AGAIN_FRAMES
                    self._state(self.OFF, D.DENIALS.get(u.reason, f"reason {u.reason}"))
                elif u.kind == D.LOGOFF:
                    self._reset(D.LOGOFFS.get(u.reason, f"reason {u.reason}"))
            elif mine and u.kind in (D.DATA, D.ACKED_DATA):
                self.rate = rate or self.rate
                self._network(D.network(u.payload))

    def _network(self, q) -> None:
        if isinstance(q, D.TablePart):
            if any((p.version, p.parts) != (q.version, q.parts) for p in self.table_parts.values()):
                self.table_parts.clear()
            self.table_parts[q.part] = q
            if len(self.table_parts) == q.parts:
                try:
                    self.table = D.table(self.table_parts)
                    self.tell(Event("TABLE", pdu=self.table))
                except D.Bad:
                    pass
                self.table_parts.clear()
        elif isinstance(q, D.Other) and q.kind == D.ENVELOPED:
            b = acars.parse(q.data)
            if b is None or not b.good or b.registration != self.registration or b.label == RESPONSE:
                return
            answer = acars.Block(self.registration, RESPONSE, "", str(self.blocks % 10), b.block,
                                 number=f"S{self.messages % 100:02d}A", flight=self.flight)
            self.blocks += 1
            self.messages += 1
            self.queue.insert(0, _Out(_enveloped(answer, D.ACKED_DATA)))
            whole = self.joiner.take(b)
            if whole is not None:
                self.tell(Event("MESSAGE", self.icao, whole.text, whole))

    # -- asked ---------------------------------------------------------------------

    def burst(self, n: int) -> tuple[bytes, C.Mode] | None:
        if self.zero is None:
            return None
        if n // SLOTS - self.frame > LOST_FRAMES:
            self.lost("squitters lost")
            return None
        code, after = self.map.get(n), self.map.get(n + 1)
        if self.state == self.OFF:
            if n != self.pick:
                return None
            kind = D.LOGON_RESUME if self.was_on else D.LOGON_DLS
            u = D.Unit(kind, self.icao, payload=self._frequencies().encode())
            self._state(self.LOGGING_ON)
            return self._down([u], D.LOGGING_ON, 0, 300, 1)
        if self.state != self.ON or not (code == self.number or n == self.pick):
            return None
        slots = 2 if code == after == self.number and (n + 1) % SLOTS else 1
        out, size, best = [], 9, None
        while self.queue and len(out) < UNITS:
            o = self.queue[0]
            size += len(o.unit.encode()) + 1 - (not out)
            m = fitting(size, self.rate, slots)
            if m is None or out and m.rate > self.rate:
                break
            best = m
            out.append(self.queue.pop(0))
        waiting = sum(len(o.unit.encode()) + 1 for o in self.queue)
        if not out:
            out = [_Out(D.Unit(D.DATA, payload=self._performance().encode()), once=True)]
            best = fitting(9 + len(out[0].unit.encode()), self.rate, slots)
        want = 0 if not waiting else 2 if waiting + 9 > C.mode(self.rate).octets else 1
        if slots == 2 and best.slots == 2:
            self.map.pop(n + 1)
        self.flying[n] = self.number, out
        return self._down([o.unit for o in out], self.number, want, best.rate, best.slots)

    def _down(self, units, number: int, slots: int, rate: int, length: int):
        self.count["sent"][rate] += 1
        p = D.Down(self.squitter.station.gs, number, tuple(units), self.want, slots)
        return p.encode(), C.mode(rate, length)

    def _seconds(self) -> int:
        return int(self.squitter.frame * FRAME_S + self.squitter.offset * SLOT_S) % 86400

    def _performance(self) -> D.Performance:
        four = {k: tuple(v[r] for r in C.RATES) for k, v in self.count.items()}
        return D.Performance(self.flight, self.position, self._seconds(), self.leg,
                             self.squitter.station.gs, 0, (self.searches, 0), squitters=self.squitters & 0xFFFF,
                             missed=self.missed, utc=self.squitter.station.utc, **four)

    def _frequencies(self) -> D.Frequencies:
        sq = self.squitter
        return D.Frequencies(self.flight, self.position, self._seconds(),
                             ((sq.station.gs, sq.station.utc, sq.station.frequencies, sq.station.frequencies),))

    def _state(self, state: str, why: str = "") -> None:
        if state != self.state:
            self.state = state
            self.tell(Event("STATE", self.icao, state + (f": {why}" if why else "")))

    def lost(self, why: str) -> None:
        """No longer in time with any ground station."""
        self._reset(why)
        self.squitter = self.zero = None
        self.map.clear()

    def _reset(self, why: str) -> None:
        waiting = [o for _, out in self.flying.values() for o in out] + self.queue
        self.flying.clear()
        whole = dict.fromkeys(o.what for o in waiting if o.what and o.what.text and not o.what.failed)
        self.queue = []
        for what in whole:
            what.left = what.blocks
            self.queue += what.out
        self.number, self.pick, self.attempts, self.unheard = 0, None, 0, 0
        self.wait = self.frame + 1
        self._state(self.OFF, why)


# -- the ground station ------------------------------------------------------------

@dataclass(eq=False)
class Logged:
    """An aircraft that is logged on."""
    icao: int
    number: int
    want: int = 300                   # bit/s it asks to be sent at
    rate: int = 300                   # bit/s it is told to send at
    heard: int = 0                    # frame
    asked: int = 0                    # slots
    registration: str = ""
    flight: str = ""
    position: tuple | None = None
    queue: list = None                # of _Out: blocks, sent one at a time
    joiner: _Joiner = None
    block: str = ""                   # the last one queued


class Ground(_End):
    UPLINK = (4, 5)
    MORE_UPLINK = (7, 8, 11, 12)
    PAIRS = ((7, 8), (11, 12), (14, 15))

    def __init__(self, gs: int, *, zero: float | None, frequencies: int = 1, offset: int = 0, utc: bool = False,
                 table: D.Table | None = None, tell=None) -> None:
        super().__init__(tell)
        self.station = D.Station(gs, utc, frequencies)
        self.offset = offset
        self.zero = zero
        self.table = table or D.Table()
        self.change = 0
        self.plan: dict[int, int] = {}
        self.log: dict[int, tuple[int, int]] = {}
        self.aircraft: dict[int, Logged] = {}
        self.once: list[tuple[int, int, D.Unit]] = []
        self.blocks = 0
        self.last = 0                 # aircraft number given out

    def by_icao(self, icao: int) -> Logged | None:
        return next((a for a in self.aircraft.values() if a.icao == icao), None)

    def find(self, name: str) -> Logged:
        """An aircraft by address, registration or flight."""
        for a in self.aircraft.values():
            if name.upper() in (f"{a.icao:06X}", a.registration, a.flight):
                return a
        raise ValueError(f"{name} is not logged on")

    def send(self, to: Logged, text: str, label: str = "H1") -> Sending:
        if not to.registration:
            raise ValueError("the aircraft's registration is not known yet: it has sent no message")
        if not text.isascii() or not text:
            raise ValueError("a message is plain text")
        what = Sending(label, text)
        to.queue += self._blocks(to, what)
        return what

    def _blocks(self, to: Logged, what: Sending) -> list[_Out]:
        most = min(acars.MOST_TEXT, C.mode(to.want, 2).octets - 7 - BLOCK - 1)
        parts = _split(what.text, most, most)
        what.left = what.blocks = len(parts)
        out = []
        for k, part in enumerate(parts):
            name = self._letter(to.block)
            to.block = name
            b = acars.Block(to.registration, what.label, part, name, more=k < len(parts) - 1)
            out.append(_Out(_enveloped(b), what, name))
        return out

    def _letter(self, last: str = "") -> str:
        """The next block's, never the one before it to the same aircraft: the
        aircraft would take it for a repeat."""
        self.blocks += 1
        if last == chr(64 + (self.blocks % 26 or 26)):
            self.blocks += 1
        return chr(64 + (self.blocks % 26 or 26))

    def log_off(self, a: Logged, reason: int = 6) -> None:
        self.once.append((D.LOGGING_ON, a.want, D.Unit(D.LOGOFF, a.icao, reason=reason)))
        self._drop(a, D.LOGOFFS.get(reason, ""))

    # -- told ----------------------------------------------------------------------

    def receive(self, at: float, data: bytes, snr_db: float = 0.0, rate: int = 300) -> None:
        try:
            p = D.parse(data)
        except D.Bad:
            return
        n = self.slot_at(at)
        if not isinstance(p, D.Down) or p.gs != self.station.gs:
            return
        a = self.aircraft.get(p.aircraft)
        if a is None and p.aircraft != D.LOGGING_ON:
            self.tell(Event("UNKNOWN", text=f"aircraft number {p.aircraft}"))
            return
        self.log[n] = p.aircraft, ack_bits(p.units)
        if a is not None:
            a.want, a.rate, a.heard, a.asked = p.want or 300, speed(snr_db), n // SLOTS, p.slots
        for u in p.units:
            if u is None:
                continue
            if p.aircraft == D.LOGGING_ON and u.kind in (D.LOGON, D.LOGON_DLS, D.LOGON_RESUME):
                a = self._log_on(u, p.want or 300, speed(snr_db), n // SLOTS)
                if a and u.payload:
                    self._network(a, D.network(u.payload))
            elif a is None:
                continue
            elif u.kind == D.LOGOFF:
                self._drop(a, D.LOGOFFS.get(u.reason, ""))
            elif u.kind in (D.DATA, D.ACKED_DATA):
                self._network(a, D.network(u.payload))

    def _log_on(self, u: D.Unit, want: int, rate: int, frame: int) -> Logged | None:
        a = self.by_icao(u.icao)
        if a is None:
            free = [k for k in D.AIRCRAFT if k not in self.aircraft]
            number = next((k for k in free if k > self.last), free[0] if free else None)
            if number is None:
                self.once.append((D.LOGGING_ON, want, D.Unit(D.DENIED, u.icao, reason=1)))
                return None
            self.last = number
            a = self.aircraft[number] = Logged(u.icao, number, queue=[], joiner=_Joiner())
            self.tell(Event("LOGON", a.icao, f"aircraft number {number}"))
        elif a.queue and a.queue[0].what.left < a.queue[0].what.blocks:
            what = a.queue[0].what
            a.queue = self._blocks(a, what) + [o for o in a.queue if o.what is not what]
        a.want, a.rate, a.heard = want, rate, frame
        a.asked = max(a.asked, 1)
        kind = D.RESUME_CONFIRM if u.kind == D.LOGON_RESUME else D.CONFIRM
        self.once = [o for o in self.once if o[2].icao != a.icao]
        self.once.append((D.LOGGING_ON, want, D.Unit(kind, a.icao, number=a.number)))
        return a

    def _drop(self, a: Logged, why: str) -> None:
        for what in {o.what for o in a.queue if o.what}:
            self.tell(Event("FAILED", a.icao, what.text))
        self.aircraft.pop(a.number, None)
        self.once = [o for o in self.once if o[0] != a.number]
        self.tell(Event("LOGOFF", a.icao, why))

    def _network(self, a: Logged, q) -> None:
        if isinstance(q, D.Report):
            a.flight, a.position = q.flight or a.flight, q.position or a.position
            self.tell(Event("REPORT", a.icao, pdu=q))
        elif isinstance(q, D.TableRequest):
            for part in self.table.parts(120):
                if q.parts >> part.part & 1:
                    self.once.append((a.number, a.want, D.Unit(D.DATA, payload=part.encode())))
        elif isinstance(q, D.Other) and q.kind == D.ENVELOPED:
            b = acars.parse(q.data)
            if b is None or not b.good:
                return
            a.registration, a.flight = b.registration, b.flight or a.flight
            if a.queue and a.queue[0].tries and b.ack == a.queue[0].block:
                o = a.queue.pop(0)
                o.what.left -= 1
                if not o.what.left:
                    self.tell(Event("DELIVERED", a.icao, o.what.text))
            if b.label == RESPONSE:
                return
            answer = acars.Block(a.registration, RESPONSE, "", self._letter(), b.block, empty=True)
            self.once.append((a.number, a.want, _enveloped(answer)))
            whole = a.joiner.take(b)
            if whole is not None and whole.text:
                self.tell(Event("MESSAGE", a.icao, whole.text, whole))

    # -- asked ---------------------------------------------------------------------

    def burst(self, n: int) -> tuple[bytes, C.Mode] | None:
        frame, k = divmod(n, SLOTS)
        if k == 0:
            self._tidy(frame)
            return self._squitter(frame).encode(), C.mode(300)
        if self.plan.pop(n, None) != D.UPLINK_SLOT:
            return None
        both = self.plan.get(n + 1) == D.UPLINK_SLOT and (n + 1) % SLOTS
        packed = self._pack(frame, 2 if both else 1)
        if packed and packed[1].slots == 2:
            self.plan.pop(n + 1)
        return packed

    def _due(self, frame: int) -> list:
        out = [(number, rate, u, None) for number, rate, u in self.once]
        for a in self.aircraft.values():
            if a.queue and (not a.queue[0].tries or frame - a.queue[0].sent >= AGAIN_FRAMES):
                out.append((a.number, a.want, a.queue[0].unit, a.queue[0]))
        return out

    def _pack(self, frame: int, slots: int) -> tuple[bytes, C.Mode] | None:
        due = self._due(frame)
        if not due:
            return None
        rate, to, size, mode = due[0][1], [], 4, None
        for number, want, u, out in due:
            if want < rate:
                continue
            last = next((t for t in to if t[0] == number and number != D.LOGGING_ON), None)
            grown = size + len(u.encode()) + (1 if last else 3)
            m = fitting(grown, rate, slots)
            if m is None or to and m.rate > rate or last is None and len(to) == 8 or last and len(last[2]) == 15:
                continue
            size, mode = grown, m
            if last:
                last[2].append(u)
            else:
                a = self.aircraft.get(number) or self.by_icao(u.icao)
                to.append((number, a.rate if a else 300, [u]))
            if out is None:
                self.once.remove((number, want, u))
            else:
                out.tries += 1
                out.sent = frame
        if not to:
            return None
        return D.Up(self.station.gs, tuple((k, r, tuple(us)) for k, r, us in to), self.station.utc).encode(), mode

    def _tidy(self, frame: int) -> None:
        self.log = {n: v for n, v in self.log.items() if n >= (frame - 3) * SLOTS}
        for a in list(self.aircraft.values()):
            if frame - a.heard > SILENT_FRAMES:
                self._drop(a, "not heard")
            elif a.queue and a.queue[0].tries >= TRIES and frame - a.queue[0].sent >= AGAIN_FRAMES:
                self.log_off(a)

    def _squitter(self, frame: int) -> D.Squitter:
        first = frame * SLOTS
        slots = {k: D.RANDOM_SLOT for k in range(3, 16) if k != SLOTS}
        slots |= dict.fromkeys(self.UPLINK, D.UPLINK_SLOT)
        waiting = sum(len(u.encode()) for _, _, u, _ in self._due(frame))
        slots |= dict.fromkeys(self.MORE_UPLINK[:2 * (waiting // 300)], D.UPLINK_SLOT)
        for a in sorted(self.aircraft.values(), key=lambda a: (-a.asked, a.heard)):
            want = a.asked or (frame - a.heard >= POLL_FRAMES)
            pair = next((p for p in self.PAIRS if all(slots[k] == D.RANDOM_SLOT for k in p)), None)
            if not want:
                continue
            if want > 1 and pair:
                slots |= dict.fromkeys(pair, a.number)
            else:
                one = next((k for p in self.PAIRS for k in p if slots[k] == D.RANDOM_SLOT), None)
                if one is None:
                    break
                slots[one] = a.number
            a.asked = 0
        self.plan = {n: c for n, c in self.plan.items() if n > first} | {first + k: c for k, c in slots.items()}
        acks = tuple(self.log.get((frame - 3 + (i + 10) // 12) * SLOTS + (i + 10) % 12 + 1, (0, 0))
                     for i in range(24))
        return D.Squitter(self.station, frame % DAY_FRAMES, self.offset, acks, tuple(slots.values()),
                          change=self.change, table=self.table.version)
