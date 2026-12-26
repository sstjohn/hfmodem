# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Who a SITOR-A call is for: the four or seven signals a station number becomes.

A four-digit coast station number or a five-digit ship number is called with four
signals, a nine-digit identity with seven, which also bring automatic identification.
AMTOR stations choose their letters directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

#: The twenty identification signals, in the order of their numbers.
SIGNALS = "VXQKMPCYFSTBUEOIRZDA"

# The first digit of a ship number is sent as which one or two of its other digits
# take their signal from the second half of the table.
_HIGH = [{0}, {1}, {2}, {3}, *map(set, combinations(range(4), 2))]


def _signals(number: str) -> str:
    if len(number) == 9:
        n = int(number)
        return "".join(SIGNALS[n // 20 ** k % 20] for k in reversed(range(7)))
    high = _HIGH[int(number[0])] if len(number) == 5 else ()
    return "".join(SIGNALS[int(d) + 10 * (k in high)] for k, d in enumerate(number[-4:]))


def _number(signals: str) -> str:
    if any(c not in SIGNALS for c in signals):
        return ""
    values = [SIGNALS.index(c) for c in signals]
    if len(values) == 7:
        n = 0
        for v in values:
            n = 20 * n + v
        return f"{n:09d}" if n < 10 ** 9 else ""
    high = {k for k, v in enumerate(values) if v >= 10}
    digits = "".join(str(v % 10) for v in values)
    if not high:
        return digits
    return f"{_HIGH.index(high)}{digits}" if high in _HIGH else ""


@dataclass(frozen=True)
class Identity:
    signals: str

    @classmethod
    def parse(cls, text: str) -> Identity:
        """A number of 4, 5 or 9 digits, four letters, or seven identification letters."""
        t = text.strip().upper()
        if t.isascii() and t.isdigit() and len(t) in (4, 5, 9):
            return cls(_signals(t))
        if t.isascii() and t.isalpha() and (len(t) == 4 or len(t) == 7 and set(t) <= set(SIGNALS)):
            return cls(t)
        raise ValueError(f"{text!r} is not a number of 4, 5 or 9 digits, four letters, "
                         f"or seven of the letters {SIGNALS}")

    @classmethod
    def of(cls, callsign: str) -> Identity:
        """The four letters AMTOR stations take from a callsign: the first and the last
        three, the first repeated if there are not enough."""
        # Of VE3/W1AW and KH6/K1A, the part that is a callsign: the longest of those that end in a letter.
        parts = callsign.upper().split("-")[0].split("/")
        letters = "".join(c for c in max(parts, key=lambda p: (p[-1:].isalpha(), len(p))) if c.isalpha())
        if not letters:
            raise ValueError(f"{callsign!r} has no letters to be called by")
        return cls(letters[0] + letters.rjust(3, letters[0])[-3:])

    @property
    def number(self) -> str:
        return _number(self.signals)

    def __str__(self) -> str:
        return f"{self.number} ({self.signals})" if self.number else self.signals

    @property
    def checks(self) -> str:
        """The three check-sum signals of a seven-signal identity."""
        v = [SIGNALS.index(c) for c in self.signals]
        return "".join(SIGNALS[sum(v[k:k + 3]) % 20] for k in (0, 2, 4))
