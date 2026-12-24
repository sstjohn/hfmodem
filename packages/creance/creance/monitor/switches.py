# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Which decoders a monitor runs, switched while it runs.

A mode is what the operator names: ``p1``, ``p4``, ``vara``. A decoder serves
one or more modes and decodes while any of them is on; one with none on is fed
nothing and costs nothing. Every surface that runs several decoders over one
capture reads the same :class:`Switches`, and the command language is the same
everywhere: ``p4 on``, ``p4 off``, ``p4 only``, ``p4`` alone to flip it,
``all``, and nothing for the state. ``/mon`` and ``/monitor`` may lead.
"""

from __future__ import annotations

from typing import Iterable

#: The order the state is said in; modes outside it follow in their own order.
ORDER = ("p1", "p2", "p3", "p4", "robust", "vara", "ardop", "rtty")
ALIASES = {"pactor1": "p1", "pactor2": "p2", "pactor3": "p3", "pactor4": "p4",
           "rup": "robust", "lead": "robust", "kestrel": "vara", "besra": "ardop",
           "lanner": "rtty"}
PREFIXES = ("/mon", "/monitor")
ACTIONS = ("on", "off", "only")


def _rank(mode: str) -> tuple[int, str]:
    return (ORDER.index(mode), "") if mode in ORDER else (len(ORDER), mode)


class Switches:
    """The modes a monitor knows and the ones on. ``on`` is replaced whole, so a
    decoder's thread reads it without a lock."""

    def __init__(self, modes: Iterable[str]) -> None:
        self.known = tuple(sorted(set(modes), key=_rank))
        self.on = frozenset(self.known)

    def wants(self, served: Iterable[str]) -> frozenset[str]:
        return self.on.intersection(served)

    def set(self, mode: str, action: str | None = None) -> None:
        """``on``, ``off``, ``only``, or None to flip; ``all`` turns every mode on."""
        if mode == "all":
            self.on = frozenset(self.known)
            return
        mode = ALIASES.get(mode, mode)
        if mode not in self.known:
            raise ValueError(f"no {mode} decoder here; this monitor has "
                             + " ".join(self.known))
        if action is None:
            action = "off" if mode in self.on else "on"
        self.on = (frozenset({mode}) if action == "only" else
                   self.on | {mode} if action == "on" else self.on - {mode})

    def command(self, text: str) -> str:
        """Apply one typed command and say the state it leaves."""
        words = text.lower().split()
        if words[:1] and words[0] in PREFIXES:
            words = words[1:]
        if len(words) > 2 or (len(words) == 2 and words[1] not in ACTIONS):
            raise ValueError("say MODE on|off|only, MODE to flip it, or all")
        if words:
            self.set(*words)
        return self.status()

    def status(self) -> str:
        if self.on == set(self.known):
            return "decoding all"
        on = [m for m in self.known if m in self.on]
        off = [m for m in self.known if m not in self.on]
        return f"decoding {_said(on) or 'nothing'}; off {_said(off)}"


def _said(modes: Iterable[str]) -> str:
    return " ".join(m.upper() for m in modes)
