# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""FT8 contacts by typing: a list of who is heard, and one contact at a time with a station
the operator picks.

A contact goes on by itself through its reports, because each answer is due two seconds
after the last one ends. It is only ever begun by the operator, it stops when the
other station stops answering, and nothing begins after it.
"""
from __future__ import annotations

import datetime as dt
import queue

from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.rig import RigError
from hfmodem.harrier.contact import ROGERS, Contact, addressed, report, said
from hfmodem.harrier.message import is_cq, pack
from hfmodem.harrier.slot import Heard

#: How often one message goes out before a contact is left.
TRIES = 5
#: Slots to wait for a station that is working somebody else.
WAIT = 16
CQS = 5
#: Slots a finished contact may still ask us to repeat.
LINGER = 6
#: Half the audio a signal needs to itself, and where to look for it.
CLEAR_HZ, LOW_HZ, HIGH_HZ = 60, 500, 2500

HELP = """cq [N]        call CQ, N times (default 5); it stops when somebody answers
3, or a call  work the station with that number, or with that callsign
send TEXT     send this in the next slot, or as the next message of the contact
stop          stop sending now, and leave the contact or the CQ
log           log the contact as it stands
offset HZ     the audio frequency we send on
band M        go to the usual FT8 dial on another band
all           list everybody heard, or only those to work
quit          leave"""


def clear_hz(taken: list[float]) -> float:
    """The middle of the widest space between the signals heard."""
    edges = [LOW_HZ - CLEAR_HZ, *sorted(hz for hz in taken if LOW_HZ < hz < HIGH_HZ), HIGH_HZ + CLEAR_HZ]
    return max((b - a, (a + b) / 2) for a, b in zip(edges, edges[1:]))[1] // 1


class Terminal:
    def __init__(self, air, log, lines: queue.Queue, *, grid: str, spell, cq: str,
                 hz: float | None = None, tune=None, heard=lambda h: None, say=print):
        self.air, self.log, self.lines, self.grid = air, log, lines, grid
        self.spell, self.cq_text, self.tune, self.report, self.say = spell, cq, tune, heard, say
        self.hz, self.chosen = hz or 1500.0, hz is not None
        self.stations: dict[str, Heard] = {}
        self.numbers: list[str] = []
        self.taken: dict[int, list[float]] = {}
        self.contact: Contact | None = None
        self.logged = False
        self.waiting = False
        self.waited_from: int | None = None
        self.gave_up = ""
        self.cqs = 0
        self.cq_parity = None
        self.once = ""
        self.all = False
        self.done = False
        self.last = self.keyed = self.ended = -1
        self.manual = self.next_check = None
        self._prepared = None

    # -- the loop

    def run(self) -> None:
        self.say(f"sending on {self.hz:.0f} Hz; type help for the commands")
        while not self.done and not self.air.stopped:
            self.step()
            self.air.wait(0.02)

    def step(self) -> None:
        self.take(self.air.listen())
        while not self.done:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                break
            try:
                typed, line = line if isinstance(line, tuple) else (self.air.clock(), line)
                self.command(line, typed)
            except (ValueError, RigError, OSError) as exc:
                self.say(str(exc))
        if self.air.halted.is_set():
            self.clear()
            return
        self.take(self.air.received())
        slot = self.air.open_slot()
        if self.next_check is not None:
            if slot is None and self.air.clock() > self.air.begins(self.next_check) + self.air.mode.start_s:
                slot = self.next_check
            if slot is not None:
                self.next_check = slot + 1
        if slot is not None and slot != self.last and not self.done and (text := self.due(slot)):
            self.last = slot
            self.transmit(text, slot)
        if not self.done:
            self.prepare()

    def prepare(self):
        if self.once:
            self.air.prepare(self.once, self.hz)
        if self.cqs:
            self.air.prepare(self.cq_text, self.hz)
        c = self.contact
        if not c or not c.text:
            return
        self.air.prepare(c.text, self.hz)
        plan = c.text, self.hz, c.sent, c.received, self.stations[c.them].snr_db
        if self._prepared == plan:
            return
        self._prepared = plan
        if not c.sent:
            word = "R" + report(self.stations[c.them].snr_db)
        elif c.received:
            word = "73"
        else:
            word = "RR73"
        self.air.prepare(addressed(c.us, c.them, word), self.hz)

    def due(self, slot: int) -> str:
        """What goes out in this slot, if anything."""
        c = self.contact
        if not self.waiting:
            self.waited_from = None
        elif self.waited_from is None:
            self.waited_from = slot
        elif slot - self.waited_from > WAIT:
            self.say(f"{c.them} is still working somebody else; stopped")
            self.clear()
        if c and slot % 2 == c.parity:
            return ""
        if self.once:
            return self.once
        if c and c.text and not self.waiting:
            if c.tries < TRIES:
                return c.text
            if c.text != self.gave_up:
                self.say(f"no answer from {c.them} to {c.text}, sent {TRIES} times; stopped")
            self.gave_up, c.text = c.text, ""
            return ""
        if self.cqs and self.cq_parity in (None, slot % 2):
            self.cq_parity = slot % 2
            return self.cq_text
        return ""

    def transmit(self, text: str, slot: int) -> None:
        once, cq = bool(self.once), not self.once and text == self.cq_text
        self.once = ""
        self.say(f"sending {text}" + (f" ({self.cqs - 1} more)" if cq else ""))
        try:
            went = self.air.send(text, slot, self.hz, manual=slot == self.manual)
        except (BurstInvalidated, RigError) as exc:
            self.say("stopped" if self.air.halted.is_set() else f"not sent: {exc}")
            self.clear()
            return
        if not went:
            return
        self.keyed = slot
        if cq:
            self.cqs -= 1
        elif self.contact and (not once or text == self.contact.text):
            self.contact.went(self.air.begins(slot))
            self.ended = slot

    def clear(self) -> None:
        self.cqs, self.once, self.waiting = 0, "", False
        self.manual = self.next_check = None
        self.air.partner = None
        if self.contact:
            self.contact.text = ""

    # -- who is heard

    def take(self, heard: list[Heard]) -> None:
        if not heard:
            return
        for h in heard:
            slot = round(h.slot / self.air.mode.slot_s)
            self.report(h)
            if h.dial_hz is not None and h.dial_hz != self.air.dial_hz:
                continue
            self.taken = {s: hz for s, hz in self.taken.items() if s > slot - 4}
            self.taken.setdefault(slot, []).append(h.offset_hz + 25)
            ours = h.to == self.air.call
            if h.call:
                if h.call in self.stations and self.stations[h.call].slot > h.slot:
                    continue
                self.stations[h.call] = h
            open_ = bool(h.call) and (ours or is_cq(h.to) or said(h) in (*ROGERS, "73"))
            partner = self.contact is not None and h.call == self.contact.them
            if self.all or open_ or partner:
                self.say(self.spell(h) + (f"   [{self.number(h.call)}]" if open_ else ""))
            if partner and self.air.partner is not None:
                self.air.partner = h
                if slot < self.keyed:
                    self.say(f"{h.call} decoded after keying, leaving that transmission unchanged")
                self.answered(h, slot)
            elif ours and self.cqs:
                self.cqs = 0
                self.say(f"{h.call} answers; type {self.number(h.call)} to work them")

    def answered(self, h: Heard, slot: int) -> None:
        c = self.contact
        if c.text and self.waiting != c.busy(h):
            self.waiting = not self.waiting
            self.say(f"{c.them} is working somebody else; waiting" if self.waiting else f"{c.them} is free")
        # A finished contact only answers a station that did not get our last word.
        if not c.text and slot > self.ended + LINGER or not c.hear(h):
            return
        if c.made and not self.logged:
            self.write()
        if said(h) == "73":
            self.say(f"{c.them} is done")

    def number(self, call: str) -> int:
        if call not in self.numbers:
            self.numbers.append(call)
        return self.numbers.index(call) + 1

    # -- what is typed

    def command(self, line: str, typed=None) -> None:
        word, _, rest = line.strip().partition(" ")
        word, rest = word.lower(), rest.strip()
        if not word:
            return
        if word in ("quit", "q"):
            self.done = True
        elif word == "stop":
            self.air.halted.clear()
            self.clear()
            self.say("nothing more goes out until you say")
        elif word == "cq":
            self.call_cq(int(rest) if rest else CQS)
            self.schedule(typed)
        elif word == "send":
            pack(rest)
            self.once = " ".join(rest.upper().split())
            self.schedule(typed)
        elif word == "log":
            if self.contact is None:
                raise ValueError("no contact to log")
            self.write()
        elif word == "offset":
            hz = float(rest)
            if not 200 <= hz <= 2900:
                raise ValueError("the offset is between 200 and 2900 Hz")
            self.hz, self.chosen = hz, True
            self.say(f"sending on {hz:.0f} Hz")
        elif word == "band" and self.tune:
            self.clear()
            self.tune(int(rest))
            self.contact, self.taken = None, {}
            self.stations.clear()
            self.numbers.clear()
            self.say(f"dial {self.air.dial_hz / 1e3:g} kHz")
        elif word == "all":
            self.all = not self.all
            self.say("listing everybody" if self.all else "listing those to work")
        elif word == "help":
            self.say(HELP)
        else:
            self.work(word)
            self.schedule(typed)

    def schedule(self, typed):
        self.manual = self.air.open_slot(typed)
        self.next_check = self.manual if self.manual is not None else self.air.next_slot(typed)

    def call_cq(self, times: int) -> None:
        if times < 1:
            raise ValueError("cq takes a number of calls, 1 or more")
        self.clear()
        self.contact, self.cqs, self.cq_parity = None, times, None
        self.choose_hz()

    def work(self, who: str) -> None:
        if who.isdigit():
            if not 1 <= int(who) <= len(self.numbers):
                raise ValueError(f"no station has the number {who}")
            call = self.numbers[int(who) - 1]
        else:
            call = who.upper()
        if call not in self.stations:
            raise ValueError(f"{who} is not a command or a station heard; type help")
        h = self.stations[call]
        self.clear()
        self.contact = Contact.with_(h, self.air.call, self.grid, self.air.mode.slot_s)
        self.air.partner = h
        self.logged, self.waiting, self.gave_up = False, self.contact.busy(h), ""
        self.choose_hz()
        self.say(f"working {call} on {h.offset_hz:.0f} Hz; first: {self.contact.text or 'nothing more to say'}")

    def choose_hz(self) -> None:
        if not self.chosen and self.taken:
            self.hz = clear_hz([hz for slot in self.taken.values() for hz in slot])

    def write(self) -> None:
        c = self.contact
        self.log.start(c.them, at=dt.datetime.fromtimestamp(c.started or self.air.clock(), dt.timezone.utc))
        _, record = self.log.record(mode=self.air.mode.name.upper(), freq_hz=round(self.air.dial_hz + self.hz),
                                    rst_sent=c.sent, rst_rcvd=c.received, their_grid=c.their_grid)
        self.logged = True
        try:
            self.log.write(record)
            self.say(f"logged {c.them} {c.their_grid} sent {c.sent or '-'} received {c.received or '-'}")
        except OSError as exc:
            kept = self.log.keep(self.log.kept() + [record])
            self.say(f"NOT LOGGED: {exc}; " + (f"set aside in {self.log.held}" if kept else f"write it down: {record}"))


def read(stream, lines: queue.Queue, halt, clock) -> None:
    """Hand typed lines to the terminal. `stop` and `quit` also take us off the air here,
    since the terminal is busy for as long as it is sending."""
    for line in stream:
        if line.strip().lower() in ("stop", "quit", "q"):
            halt()
        lines.put((clock(), line))
    halt()
    lines.put("quit")

