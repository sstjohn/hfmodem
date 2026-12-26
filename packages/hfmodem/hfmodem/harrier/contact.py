# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One FT8 contact: what to send next, given what the other station has said.

The exchange is the usual one: a call with a locator, a report, a report with R, RR73
and 73. Either station may begin it at any step.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from hfmodem.harrier.calls import standard
from hfmodem.harrier.message import is_cq, pack
from hfmodem.harrier.slot import Heard

_REPORT = re.compile(r"(R?)([+-][0-9]{2})\Z")
ROGERS = ("RRR", "RR73")


def addressed(us: str, them: str, word: str) -> str:
    """`THEM US WORD`, with a callsign hashed where the two do not both fit."""
    for to, call in ((them, us), (them, f"<{us}>"), (f"<{them}>", us)):
        text = " ".join(filter(None, (to, call, word)))
        try:
            bits = pack(text)
        except ValueError:
            continue
        if bits[71:].any():     # none set is free text, which names nobody
            return text
    raise ValueError(f"no FT8 message carries {them}, {us} and {word}")


def report(snr_db: float) -> str:
    return f"{min(max(round(snr_db), -50), 49):+03d}"


def said(h: Heard) -> str:
    """The last word of a message between two stations, or "" where it names only them."""
    words = h.message.split()
    return words[-1] if len(words) > 2 and not is_cq(h.to) else ""


@dataclass
class Contact:
    """A contact the operator chose to begin. `text` is what we send next, "" when we are done."""
    us: str
    grid: str
    them: str
    #: The other station's slots are the even ones (0) or the odd ones (1).
    parity: int
    their_grid: str = ""
    #: When we first called them.
    started: float = 0.0
    sent: str = ""
    received: str = ""
    text: str = ""
    #: How often each text has gone out.
    times: Counter = field(default_factory=Counter)
    #: Both reports have been given and at least one of us has said so.
    made: bool = False

    @classmethod
    def with_(cls, h: Heard, us: str, grid: str, slot_s: float) -> "Contact":
        """Begin with a station heard calling CQ, calling us, or finishing with somebody else.

        Two callsigns that both need a message to themselves cannot trade reports: ValueError."""
        try:
            addressed(us, h.call, "R-01")
        except ValueError:
            raise ValueError(f"FT8 has no message to give {h.call} a report from {us}: "
                             "one of the two callsigns has to be a standard one") from None
        c = cls(us, grid, h.call, round(h.slot / slot_s) % 2, h.grid)
        if h.to != us or not c.hear(h):
            c.say(grid[:4].upper() if standard(us) and standard(h.call) else "")
        return c

    def say(self, word: str) -> None:
        self.text = addressed(self.us, self.them, word)

    @property
    def tries(self) -> int:
        return self.times[self.text]

    def busy(self, h: Heard) -> bool:
        """Whether a message shows the other station in the middle of a contact with somebody else."""
        return (h.call == self.them and h.to not in ("", self.us) and not is_cq(h.to)
                and said(h) not in (*ROGERS, "73"))

    def hear(self, h: Heard) -> bool:
        """Take in a message from the other station to us; False if it is not one."""
        if h.call != self.them or h.to != self.us:
            return False
        self.their_grid = h.grid or self.their_grid
        word = said(h)
        if word == "73":
            self.made |= bool(self.sent and self.received)
            self.text = ""
        elif word in ROGERS:
            self.made |= bool(self.sent and self.received)
            self.say("73")
        elif m := _REPORT.match(word):
            self.received = m[2]
            if m[1] and self.sent:
                self.made = True
                self.say("RR73")
            else:
                self.sent = self.sent or report(h.snr_db)
                self.say("R" + self.sent)
        else:
            self.sent = self.sent or report(h.snr_db)
            self.say(self.sent)
        return True

    def went(self, at: float = 0.0) -> None:
        """`text` has gone out, in the slot that began at `at`."""
        self.started = self.started or at
        self.times[self.text] += 1
        if self.text.endswith((" 73", " RR73")):
            self.text = ""
