# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One JS8 station's side of the conversation: what it answers, relays and stores, and a
link to one other station made of ordinary directed messages.

JS8 has no connection and no acknowledgement of plain text. A link here is an agreement
kept at this end alone: lines go out as directed messages of whole words, one at a time,
and a message that arrives with a hole is asked for again with `AGN?`. The other station
may run any JS8 program and needs to do nothing but type.

Nothing here knows about audio or the radio. `js8_modem` gives it messages and the time,
and takes from it the next thing to send.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from hfmodem.harrier import js8_words
from hfmodem.harrier.js8 import NORMAL, SPEEDS, Speed
from hfmodem.harrier.js8_message import COMMANDS, Message, is_call, pack, sayable, split
from hfmodem.harrier.js8_words import UNREAD

#: Frames in one message. A hole costs the whole message, so long text goes in several.
MESSAGE_FRAMES = 10
#: A peer keeps to its frequency within this.
NEAR_HZ = 10.0
#: Times one message is asked for again, and times a call is sent.
ASKS, CALLS = 3, 3
#: Slots without an answer before a call is sent again.
ANSWER_SLOTS = 5
#: Seconds: how long the same request is taken for a repeat, how often one station's query
#: to everybody is answered, and how long a station counts as heard.
REPEAT_S, ALLCALL_S, HEARD_S = 60, 55 * 60, 3600
#: Seconds a message waits for a slot before it is dropped: an answer, and anything else.
ANSWER_LIFE_S, LIFE_S = 120, 300
#: Automatic answers to one station within so many seconds, and repeats of one link message.
ANSWERS, ANSWERS_S, REPEATS = 8, 600, 5
#: After a link ends, or our operator sends a station a line, its text is no call for this
#: long: it may still be sending, or answering. `BBS` alone always is a call.
TALKED_S = 600
#: The parts of the passband, in hertz, for heartbeats and for the rest, and where the rest
#: goes when nobody is there.
_BEATS, _TALK, _MIDDLE = (500, 1000), (1000, 2500), 1500
_MARGIN_HZ, _LATELY_S = 20, 300

SLOW_NOTICE = "(JS8 IS SLOW. MISSED AN ANSWER? SEND AGN?)"
#: What they typed waits this long after our last frame, for whoever reads the link to see it out.
SETTLE_S = 1.0
#: Commands that are only words. On a link they are what the other station typed.
_WORDS = frozenset(("DIT DIT", "NACK", "STATUS", "HEARING", "GRID", "INFO", "FB", "HW CPY?", "RR",
                    "QSL?", "QSL", "NO", "YES", ""))
_OVER = frozenset(("SK", "73"))
#: What stations answer unasked, and what they answer it to. An answer is never answered.
_ANSWERS = frozenset(("SNR", "HEARTBEAT SNR", "GRID", "INFO", "STATUS", "HEARING", "YES", "NO", "ACK"))
_ASKING = frozenset(c for c in COMMANDS if c.endswith("?")) | {">", "MSG", "MSG TO:", "QUERY", "QUERY MSGS",
                                                               "QUERY CALL"}
_COLLECTED = re.compile(r" FROM [A-Z0-9/]+(?: NEXT MSG ID \d+)?$")
_HOP = re.compile(r"([A-Z0-9/]+)[> ](?=\S)")
_FROM = re.compile(r"\s\*DE\*\s+([A-Z0-9/]+)")


@dataclass(eq=False)
class Over:
    """One transmission: a line as an operator would type it, addressee first."""
    text: str
    speed: Speed
    hz: float | None = None
    #: Belongs to the link, and how much of the link's text it carries.
    link: Link | None = None
    carries: int = 0
    #: Sent because another station asked, and not by the operator.
    auto: bool = False
    #: Tells the other station that a link has ended.
    goodbye: bool = False
    #: When it is dropped if it has not gone out.
    until: float | None = None


@dataclass(eq=False)
class Link:
    call: str
    speed: Speed
    #: We called them.
    ours: bool
    up: bool = False
    hz: float = 0.0
    text: str = ""
    more: bool = False
    #: The other station has been told how slow this is.
    noticed: bool = False
    #: The last thing they said, until we have sent something after it.
    said: str | None = None
    #: Lines typed while we still had something to send, which come after it.
    typed: list[str] = field(default_factory=list)
    clear_at: float = 0.0
    last: Over | None = None
    asks: int = 0
    #: Times they have been sent `last` again.
    repeats: int = 0
    calls: int = 0
    not_before: float = 0.0
    waiting_since: float = float("inf")


@dataclass
class Seen:
    at: float
    snr_db: float
    hz: float
    grid: str = ""


class Inbox:
    """Messages left here, for this station or for another to collect, in one JSON file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.messages: list[dict] = []
        if self.path and self.path.exists():
            self.messages = json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, to: str, sender: str, text: str, at: float, *, via: str = "") -> int:
        n = max((m["id"] for m in self.messages), default=0) + 1
        self.messages.append(dict(id=n, to=to, sender=sender, text=text, at=round(at), via=via,
                                  delivered=False))
        self._keep()
        return n

    def waiting(self, call: str) -> list[dict]:
        return [m for m in self.messages if not m["delivered"] and base(m["to"]) == base(call)]

    def delivered(self, message: dict) -> None:
        message["delivered"] = True
        self._keep()

    def _keep(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps(self.messages, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(part, self.path)


def base(call: str) -> str:
    """The callsign without what is put before or after it."""
    return max((p for p in call.split("/") if is_call(p)), key=len, default=call)


def answers(command: str | None, text: str) -> bool:
    """Whether a message is one that a station sends by itself when it is asked."""
    return command in _ANSWERS or command == "MSG" and bool(_COLLECTED.search(text))


def flowed(text: str) -> str:
    """Lines as one run of text. A short line was ended on purpose, so it ends in a stop."""
    out = ""
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.strip(" \t>")
        if not line:
            continue
        out += ("" if not out else " " if out[-1] in ".,:;?!-" else
                " " if len(out) - out.rfind("\x00") > 60 and line[0].islower() else ". ") + "\x00" + line
    return out.replace("\x00", "")


class Js8Station:
    """`observe(kind, *values)` hears of: `connected` (call), `disconnected` (why), `text`
    (what the linked station typed), `buffer` (characters still to send), `heard` (message,
    speed) and `say` (a line for the operator)."""

    def __init__(self, call: str = "", grid: str = "", *, inbox: Inbox | None = None,
                 observe: Callable[..., None] = lambda kind, *values: None) -> None:
        self.call, self.grid = call.upper(), grid.upper()[:4]
        self.info = self.status = ""
        self.inbox, self.observe = inbox or Inbox(), observe
        #: Groups whose messages are for this station too.
        self.groups: set[str] = set()
        #: Whether a call may open a link, and whether queries and relays are answered unasked.
        self.listening = False
        self.answers: Callable[[], bool] = lambda: False
        #: While true nothing another station sends is answered, heartbeats included.
        self.silent: Callable[[], bool] = lambda: False
        self.relays = True
        #: Seconds between heartbeats; none are sent until this is set.
        self.heartbeat_s = 0.0
        self.speed = NORMAL
        #: Asked before a link begins, since the station may be busy in another mode.
        self.admit: Callable[[], bool] = lambda: True
        #: Seconds of the longest frame the station can key, and the key limit a frame needs.
        self.longest_s: Callable[[], float] = lambda: math.inf
        self.needs_s: Callable[[float], float] = lambda duration: duration
        self.link: Link | None = None
        self.seen: dict[str, Seen] = {}
        self._queue: deque[Over] = deque()
        self._last: Over | None = None
        self._answered: dict[tuple, float] = {}
        self._answers: dict[str, deque[float]] = {}
        self._talked: dict[str, float] = {}
        #: When, where and how wide the transmissions heard lately were.
        self._lately: deque[tuple[float, float, float]] = deque(maxlen=200)
        self._now = 0.0
        self._beat_at = 0.0
        self._told_list = False

    def fits(self, speed: Speed) -> bool:
        """Whether a frame at `speed` is within what the station can key."""
        return speed.signal.duration_s <= self.longest_s()

    def _at(self, speed: Speed) -> Speed:
        """`speed`, or the next faster one that the station can key."""
        return next((s for s in SPEEDS.values() if s.signal.duration_s <= speed.signal.duration_s and self.fits(s)),
                    speed)

    def limit(self, speed: Speed) -> str:
        """The setting that admits frames at `speed`."""
        return f"set [rig] max_key_s to {math.ceil(self.needs_s(speed.signal.duration_s))} or more to use {speed.name}"

    def _answer_at(self, call: str, speed: Speed, now: float) -> Speed:
        """The speed to answer `call` at. The operator hears when it is not theirs."""
        ours = self._at(speed)
        if ours is not speed and self._first(("speed", call, speed.name), ANSWERS_S, now):
            self.observe("say", f"answering {call} at {ours.name}, not their {speed.name}: they may not hear us "
                                f"on a weak path; {self.limit(speed)}")
        return ours

    # What is heard

    def hear(self, m: Message, speed: Speed, now: float) -> None:
        self._now = now
        if m.call and m.call == self.call:
            return
        self._lately.append((now, m.hz, m.width_hz))
        if m.call:
            was = self.seen.get(m.call)
            self.seen[m.call] = Seen(now, m.snr_db, m.hz, m.grid or (was.grid if was else ""))
            self.observe("heard", m, speed)
        link = self.link
        theirs = link is not None and (m.call == link.call or not m.call and abs(m.hz - link.hz) <= NEAR_HZ)
        if not m.whole:
            if theirs and link.up and (not m.to or self._ours(m.to)):
                self._again(link)
            elif m.call and self._ours(m.to):
                self.observe("say", f"part of a message from {m.call}: {m}")
            return
        if not m.call or not self._ours(m.to):
            return
        if UNREAD in m.text and not js8_words.words().whole:
            self._no_list(m)
            return
        if theirs:
            self._linked(link, m, speed, now)
        elif base(m.to) == base(self.call) and (m.command in _WORDS or m.command is None) and str(m.text or m.command):
            self._called(m, speed)
        else:
            self._asked(m, speed, now)

    def _ours(self, to: str) -> bool:
        return bool(to) and (base(to) == base(self.call) or to == "@ALLCALL" or to in self.groups
                             or to == "@HB" and self.heartbeat_s > 0)

    def _no_list(self, m: Message) -> None:
        if not self._told_list:
            self._told_list = True
            self.observe("say", js8_words.MISSING)
        self.observe("say", f"{m.call} sent words this station has no list for: {m}")

    def _called(self, m: Message, speed: Speed) -> None:
        """Somebody typed a line to us with no link up. A word that is also a command opens none:
        it may be the answer of a station with nobody at it."""
        said, now = self._typed(m), self._now
        plain = not m.command and (self._talked.get(base(m.call), 0) <= now or said == "BBS")
        if self.link is not None or not plain or not self.listening or not self.admit():
            self.observe("say", f"{m.call}: {said}")
            if (self.link is not None and plain and self.answers() and self._first(("busy", m.call), ALLCALL_S, now)
                    and self._allowed(m.call, now)):
                self.send(f"{m.call} NO BUSY NOW, PLEASE TRY LATER", self._answer_at(m.call, speed, now), hz=m.hz, auto=True)
        else:
            self.link = link = Link(m.call, self._answer_at(m.call, speed, now), ours=False, up=True, hz=m.hz, said=said)
            self.observe("connected", link.call)
            self.observe("text", said)

    @staticmethod
    def _typed(m: Message) -> str:
        report = "" if m.number is None else f"{m.number:+03d}"
        return " ".join(f"{m.command or ''} {report} {m.text}".split())

    def _linked(self, link: Link, m: Message, speed: Speed, now: float) -> None:
        link.hz, link.speed, link.asks, link.waiting_since = m.hz, self._answer_at(link.call, speed, now), 0, float("inf")
        if not link.up:
            link.up = True
            self._queue = deque(o for o in self._queue if o.link is not link)
            self.observe("connected", link.call)
            if m.command == "SNR":
                return
        if m.command == "AGN?":
            if link.last is not None and link.repeats < REPEATS and all(o.link is not link for o in self._queue):
                link.repeats += 1
                self._queue.append(Over(link.last.text, link.speed, link=link))
        elif m.command in _OVER and not m.text:
            self._leave(link)
            self.observe("disconnected", f"{link.call} said {m.command}")
        elif m.command is None or m.command in _WORDS:
            said = self._typed(m)
            if said.endswith("..."):
                # The next piece follows, and they cannot hear us while they send it.
                link.not_before = max(link.not_before, now + ANSWER_SLOTS * speed.signal.slot_s)
            elif link.ours:
                link.not_before = now
            # Somebody who called us and sends a line again before our answer means it once.
            if said and (link.ours or said != link.said):
                link.said = said
                link.typed.append(said)
                self._deliver(link, now)
        else:
            self._asked(m, speed, now)

    def _deliver(self, link: Link, now: float) -> None:
        if link.typed and not self._unsent(link) and now >= link.clear_at:
            typed, link.typed = link.typed, []
            for said in typed:
                self.observe("text", said)

    def _unsent(self, link: Link) -> int:
        return len(link.text) + sum(o.carries for o in self._queue if o.link is link)

    def _again(self, link: Link) -> None:
        if link.asks == ASKS:
            self.observe("say", f"{link.call}: a message did not come through after {ASKS} requests")
        link.asks += 1
        if link.asks <= ASKS and not any(o.text.endswith(" AGN?") for o in self._queue):
            self._queue.appendleft(Over(f"{link.call} AGN?", link.speed, link=link))

    # Queries, relays and stored messages

    def _first(self, key: tuple, within_s: float, now: float) -> bool:
        """Whether this has not been answered in the last while."""
        self._answered = {k: until for k, until in self._answered.items() if until > now}
        if key in self._answered:
            return False
        self._answered[key] = now + within_s
        return True

    def _asked(self, m: Message, speed: Speed, now: float) -> None:
        everybody = base(m.to) != base(self.call)
        if m.command != "HEARTBEAT":
            self.observe("say", str(m))
        if m.command == "MSG" and not everybody:
            self.inbox.add(self.call, m.call, m.text, now)
        if self.silent() or not self.answers() and m.command != "HEARTBEAT":
            return
        if everybody and not self._first((m.to, m.command, m.call), ALLCALL_S, now):
            return
        reply = self._reply(m, m.call, everybody, now)
        if not reply or not self._allowed(m.call, now):
            return
        speed = self._answer_at(m.call, speed, now)
        # Whoever asked listens where they sent, and answers to a call for everybody would collide there.
        hz = self._clear_hz(now, speed, _BEATS) if m.command == "HEARTBEAT" else None if everybody else m.hz
        self.send(reply, speed, hz=hz, auto=True)

    def _allowed(self, call: str, now: float) -> bool:
        """Whether `call` may have another automatic answer, which this then counts."""
        lately = self._answers.setdefault(base(call), deque())
        while lately and now - lately[0] >= ANSWERS_S:
            lately.popleft()
        if len(lately) >= ANSWERS:
            if self._first(("enough", call), ANSWERS_S, now):
                self.observe("say", f"{call} has had {ANSWERS} answers in {ANSWERS_S // 60} minutes; no more for a while")
            return False
        lately.append(now)
        return True

    def _reply(self, m: Message, back: str, everybody: bool, now: float) -> str:
        """What to answer `m` with; `back` is the way to its sender, calls joined by `>`."""
        command, text = m.command, m.text
        if answers(command, text):
            return ""
        if command == "HEARTBEAT":
            if not self.heartbeat_s:
                return ""
            left = self.inbox.waiting(m.call)
            return (f"{back} HEARTBEAT SNR {self._report(m)}" + (f" MSG ID {left[0]['id']}" if left else ""))
        if command == "QUERY CALL":
            wanted = text.rstrip("?").strip()
            seen = next((s for c, s in self.seen.items() if base(c) == base(wanted)
                         and now - s.at < HEARD_S), None)
            return (f"{back} YES {round(seen.snr_db):+03d} ({_age(now - seen.at)})" if seen else
                    "" if everybody else f"{back} NO")
        if command == "QUERY MSGS":
            left = self.inbox.waiting(m.call)
            more = f" +{len(left) - 1}" if len(left) > 1 else ""
            return f"{back} YES MSG ID {left[0]['id']}{more}" if left else "" if everybody else f"{back} NO"
        if everybody:
            return ""
        if command == "SNR?":
            return f"{back} SNR {self._report(m)}"
        if command == "GRID?":
            return f"{back} GRID {self.grid}" if self.grid else ""
        if command == "INFO?":
            return f"{back} INFO {self.info}" if self.info else ""
        if command == "STATUS?":
            return f"{back} STATUS {self.status}" if self.status else ""
        if command == "HEARING?":
            recent = sorted((c for c, s in self.seen.items() if now - s.at < HEARD_S and c != m.call),
                            key=lambda c: -self.seen[c].at)
            return " ".join((back, "HEARING", *recent[:4]))
        if command == "AGN?":
            return self._last.text if self._last and self._repeatable(self._last.text) else ""
        if command == "MSG":
            return f"{back} ACK"
        if command == "MSG TO:":
            to, _, body = text.partition(" ")
            if not is_call(to) or not body:
                return ""
            if self._first(("store", m.call, to, body), REPEAT_S, now):
                self.inbox.add(base(to), m.call, body, now, via=self.call)
            return f"{back} ACK"
        if command == "QUERY" and (wanted := re.match(r"MSG (\d+)", text)):
            message = next((x for x in self.inbox.waiting(m.call) if x["id"] == int(wanted[1])), None)
            if message is None:
                return f"{back} NO"
            self.inbox.delivered(message)
            left = self.inbox.waiting(m.call)
            return (f"{back} MSG {message['text']} FROM {message['sender']}"
                    + (f" NEXT MSG ID {left[0]['id']}" if left else ""))
        if command == ">":
            return self._relay(m, now)
        return ""

    @staticmethod
    def _repeatable(text: str) -> bool:
        """Whether `text` asks nothing, so that another station will not answer the repeat."""
        said = split(text)
        return not text.startswith(("HB", "HEARTBEAT")) and (
            said is None or said[1] not in _ASKING or answers(said[1], said[3]))

    def _relay(self, m: Message, now: float) -> str:
        if not self.relays or not self._first(("relay", m.call, m.text), REPEAT_S, now):
            return ""
        if (hop := _HOP.match(m.text)) and is_call(hop[1]):
            return f"{hop[1]}>{m.text[hop.end():]} *DE* {m.call}"
        if m.text.startswith("ACK"):
            return ""
        path = ">".join((m.call, *reversed(_FROM.findall(m.text))))
        body = _FROM.sub("", m.text).strip()
        self.observe("say", f"{path.split('>')[-1]} by relay: {body}")
        asked = split(f"{self.call} {body}")
        if asked and asked[1] in COMMANDS and asked[1] not in ("", ">"):
            within = Message(m.hz, m.begun, m.ended, m.snr_db, path.split(">")[-1], self.call,
                             asked[1], asked[2], text=asked[3])
            if within.command == "MSG":
                self.inbox.add(self.call, within.call, within.text, now, via=m.call)
            if answers(within.command, within.text):
                return ""
            if reply := self._reply(within, path, False, now):
                return reply
        return f"{path} ACK"

    @staticmethod
    def _report(m: Message) -> str:
        return f"{min(max(round(m.snr_db), -30), 31):+03d}"

    # What to send

    def send(self, text: str, speed: Speed | None = None, *, hz: float | None = None,
             auto: bool = False) -> None:
        """Send one line as typed: a callsign first makes it a directed message."""
        over = Over(sayable(text), self._at(speed or self.speed), hz, auto=auto)
        self._queue.append(over)
        self._talking(over)

    def _talking(self, over: Over) -> None:
        if not over.auto and (said := split(over.text)):
            self._talked[base(said[0])] = self._now + TALKED_S

    def connect(self, call: str) -> None:
        """Ask a station for a report. Whatever it answers, it is there and listening."""
        call = call.upper()
        if not is_call(call):
            raise ValueError(f"{call} is not a callsign JS8 can carry")
        if self.link is not None:
            raise ValueError(f"already talking with {self.link.call}")
        if not self.admit():
            raise ValueError("the station is busy in another mode")
        self.link = Link(call, self._at(self.speed), ours=True, calls=1)
        self._queue.append(Over(f"{call} SNR?", self.link.speed, link=self.link))

    def write(self, text: str) -> None:
        """Text for the linked station. It goes when they are not sending."""
        if self.link is None or not self.link.up:
            raise ConnectionError("no JS8 link")
        if flowed(text):
            self.link.text += text
        self._buffer()

    def clear(self) -> None:
        if self.link is not None:
            self.link.text, self.link.more = "", False
            self._queue = deque(o for o in self._queue if o.link is not self.link)
            self._buffer()

    def end(self, why: str = "", *, say: bool = True) -> None:
        """Leave the link. `SK` tells the other station so, in one frame."""
        link = self.link
        if link is None:
            return
        self._leave(link)
        if link.up and say:
            self._queue.appendleft(Over(f"{link.call} SK", link.speed, link.hz, goodbye=True))
        self.observe("disconnected", why)

    def _leave(self, link: Link) -> None:
        self.link = None
        self._queue = deque(o for o in self._queue if o.link is not link)
        self._talked[base(link.call)] = self._now + TALKED_S

    @property
    def idle(self) -> bool:
        """Whether the station is done with its contact. What else waits goes out without one."""
        return self.link is None and not any(o.goodbye for o in self._queue)

    def tidy(self, now: float, sending: Over | None = None) -> None:
        """Drop what has waited too long for a slot, except what is going out now."""
        self._now = now
        for over in list(self._queue):
            if over.until is None:
                over.until = now + (2 * over.speed.signal.slot_s if over.goodbye else
                                    ANSWER_LIFE_S if over.auto else LIFE_S)
            elif now >= over.until and over is not sending and over in self._queue:
                self._drop(over)

    def unsent(self, over: Over) -> None:
        """The station refused `over`. Only a goodbye is not tried again, since it holds the contact."""
        if over.goodbye and over in self._queue:
            self._drop(over)

    def _drop(self, over: Over) -> None:
        self._queue.remove(over)
        if over.link is None:
            self.observe("say", f"not sent, and dropped: {over.text}")
        elif over.link is self.link:
            self.end(f"nothing could be sent to {over.link.call} for {LIFE_S // 60} minutes", say=False)

    def _wait(self) -> None:
        """Start the lives of our own messages again: they waited for a good reason."""
        for over in self._queue:
            if not over.auto and not over.goodbye:
                over.until = None

    def next(self, now: float, receiving: list[Message] = ()) -> Over | None:
        """What to send in the next slot, if anything; `receiving` is still coming in."""
        link = self.link
        self._lately.extend((now, m.hz, m.width_hz) for m in receiving
                            if (now, m.hz, m.width_hz) not in self._lately)
        if link is not None:
            self._deliver(link, now)
            if any(m.call == link.call or abs(m.hz - link.hz) <= NEAR_HZ for m in receiving):
                self._wait()
                return None
            if not link.up and now - link.waiting_since > ANSWER_SLOTS * link.speed.signal.slot_s:
                if link.calls >= CALLS:
                    self.end(f"{link.call} did not answer")
                else:
                    link.calls, link.waiting_since = link.calls + 1, float("inf")
                    self._queue.append(Over(f"{link.call} SNR?", link.speed, link=link))
            if not self._queue and link.text and now >= link.not_before:
                self._queue.append(self._piece(link))
        if self.silent():
            self._queue = deque(o for o in self._queue if not o.auto or o.text.startswith("HB"))
        if self._queue:
            over = self._queue[0]
            if over.hz is None:
                known = over.link.hz if over.link is not None else 0
                over.hz = known or self._clear_hz(now, over.speed, _TALK, _MIDDLE)
            return over
        if self.heartbeat_s and now >= self._beat_at and link is None:
            self._beat_at = now + self.heartbeat_s
            speed = self._at(self.speed if self.speed.name in ("slow", "normal", "fast") else NORMAL)
            self._queue.append(Over(f"HB {self.grid}".strip(), speed, self._clear_hz(now, speed, _BEATS), auto=True))
            return self._queue[0]
        return None

    def _clear_hz(self, now: float, speed: Speed, part: tuple[int, int], best: float | None = None) -> float:
        """An offset in `part` that nobody heard lately is on: the one nearest `best`, or the
        one farthest from them all where there is no such offset or no `best`."""
        width = 8 * speed.signal.spacing_hz
        lately = [(hz, w) for at, hz, w in self._lately if now - at < _LATELY_S]

        def room(hz: float) -> float:
            return min((max(x - hz - width, hz - x - w) for x, w in lately), default=math.inf)

        places = range(part[0], max(part[0] + 1, round(part[1] - width) + 1), 50)
        clear = [hz for hz in places if room(hz) >= _MARGIN_HZ]
        if best is not None and clear:
            return float(min(clear, key=lambda hz: abs(hz - best)))
        return float(max(places, key=room))

    def _piece(self, link: Link) -> Over:
        text = sayable(flowed(link.text))
        if not link.noticed and not link.ours:
            text = f"{text} {SLOW_NOTICE}" if len(text) < 100 else f"{SLOW_NOTICE} {text}"
        link.noticed = True
        # A first word that is also a JS8 command would make the other program act on it.
        if not link.ours and (order := split(f"{link.call} {text}")) and order[1] and order[1] not in ("YES", "NO"):
            text = "- " + text
        words = text.split(" ")
        n = len(words)
        while n > 1 and self._frames(link, " ".join(words[:n])) > MESSAGE_FRAMES:
            n = max(1, min(n - 1, n * MESSAGE_FRAMES // self._frames(link, " ".join(words[:n]))))
        rest = " ".join(words[n:])
        size, link.text = max(1, len(link.text) - len(rest)), rest and rest + "\n"
        link.more = bool(rest)
        return Over(f"{link.call} {' '.join(words[:n])}{' ...' if rest else ''}", link.speed,
                    link=link, carries=size)

    def _frames(self, link: Link, text: str) -> int:
        return len(pack(f"{link.call} {text}", self.call, dense=link.speed.dense))

    def frames(self, over: Over) -> list[tuple[int, int]]:
        return pack(over.text, self.call, self.grid, dense=over.speed.dense)

    def sent(self, over: Over, now: float) -> None:
        """The whole of `over` has gone out; `now` is the end of its last slot."""
        if over in self._queue:
            self._queue.remove(over)
        self._wait()
        link = over.link
        if link is None:
            self._last = over
            self._talking(over)
            return
        if not link.up:
            link.waiting_since = now
        elif over.text.endswith(" AGN?"):
            # One the operator typed is for a message that did come, or for none.
            link.said = None if over.carries else link.said
        else:
            link.last, link.said = over, None
            link.repeats = 0 if over.carries else link.repeats
            # A slot left open lets them ask for this piece again before the next.
            link.not_before = now + (link.speed.signal.slot_s if link.more else 0)
        if link is self.link:
            link.clear_at = now + SETTLE_S
            self._buffer()

    def _buffer(self) -> None:
        self.observe("buffer", self._unsent(self.link))


def _age(seconds: float) -> str:
    return f"{seconds:.0f}S" if seconds < 60 else f"{seconds / 60:.0f}M"
