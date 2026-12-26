# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Repeated copies of one P4 long, added as data symbols before decoding.

A repeat carries the same body as the copy before it, so its symbols add: a
robust long's differential ones, a normal long's equalised ones over their
noise. Every copy is kept as received. A sum is made afresh for the copy being
read, from the earlier copies that match it, so reading one copy twice or late
never counts it twice.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import p4longdecode
from .p4observation import Kind, P4Timing

CYCLE_S = P4Timing().period(Kind.LONG)
MAX_COPIES = 8
MAX_MISSED = 3
SAME_PACKET = 6.
"""Standard deviations of correlation that call two copies one packet.

On 13 flights, 12-05 to 12-21, repeats measured 7.3 and up, and different text
5.1 and down. Different packets that share idle fill reach 25, so a sum's frame
must pass `supports` as well."""
SUPPORT = .45
"""Least support a copy gives, in every coding region, to the frame read from it.

On the same flights a copy supported its own packet by .55 or more and another
packet by .33 or less; noise that passed CRC and padding had .24 or less."""


def least_support(size, copies):
    """The same for a region of `size` symbols and a frame read from a sum.

    The more copies a packet took the weaker each is. Another packet's codeword
    agrees by chance as well, by more in a small region: idle packets of
    different text or counter reach .39 in SL3's 58 symbols and .10 in SL2's 174."""
    return min(SUPPORT, max(.25+2/np.sqrt(size), 2*SUPPORT/np.sqrt(copies)))


@dataclass(frozen=True)
class Copy:
    at: int
    symbols: np.ndarray
    """Data symbols in air order, times their inverse noise."""
    weight: np.ndarray | None = None
    """The inverse noise; None where only the symbols' ratios matter."""
    opens: bool = False
    """The header is a new packet's or a new form's, not a repeat's."""
    level: int | None = None


def likeness(a, b):
    power = np.vdot(a, a).real * np.vdot(b, b).real
    return float(np.vdot(a, b).real / np.sqrt(power / (2*len(a)))) if power else 0.


class Copies:
    """The recent copies of one long form."""

    def __init__(self, fs, timing=P4Timing()):
        self.timing = timing
        self.fs = fs
        self.rows = []
        self._read = None

    def read(self, at, coded, geometry):
        """The copy near `at` gave this codeword."""
        at = max((row.at for row in self.rows if abs(row.at-at) < self.fs), default=None)
        if at is not None and (self._read is None or at >= self._read[0]):
            self._read = at, coded, geometry

    def add(self, copy, own=None):
        """Keep this copy, and return the run of one packet that it ends.

        `own` gives the members of this copy alone at a level. A copy that does
        not support the last packet read may be another packet, and is summed
        with none of the copies up to that read.
        """
        cycle = self.timing.period(Kind.LONG)*self.fs
        after = -np.inf
        if self._read is not None and own is not None and copy.at-self._read[0] >= self.fs//20:
            at, coded, g = self._read
            if any(supports(m.fields, coded, g) for m in own(g.speedlevel)):
                self._read = copy.at, coded, g
            else:
                after = at
        self.rows = sorted(
            [row for row in self.rows if abs(row.at-copy.at) >= self.fs//20
             and abs(row.at-copy.at) < (MAX_COPIES+MAX_MISSED)*cycle] + [copy],
            key=lambda row: row.at)
        run, total = [copy], copy.symbols
        for row in reversed([row for row in self.rows if after < row.at < copy.at]):
            if run[0].opens or len(run) == MAX_COPIES:
                break
            cycles = round((run[0].at-row.at)/cycle)
            if cycles > 1+MAX_MISSED:
                break
            if (abs(run[0].at-row.at-cycles*cycle) <= self.fs//50
                    and likeness(row.symbols, total) >= SAME_PACKET):
                run.insert(0, row)
                total = total+row.symbols
            elif row.opens:
                break
        return tuple(run)

    def nearest_raster(self, at, step):
        """The point a whole number of steps from `at` that is nearest to a
        kept copy's raster, or None with no copy to say."""
        if not self.rows:
            return None
        cycle = self.timing.period(Kind.LONG)*self.fs
        last = self.rows[-1].at
        due = last+round((at-last)/cycle)*cycle
        return round((due-at)/step)

    def forget(self, spoiled):
        self.rows = [row for row in self.rows if not spoiled(row.at)]


def level(run):
    return next((copy.level for copy in reversed(run) if copy.level is not None), None)


def supports(fields, coded, geometry, copies=1):
    """Whether one copy's own fields bear out a decoded codeword.

    Every region of its own packet is as strong as the others. One with only
    the counter changed keeps the text's symbols and loses the parity."""
    support = []
    for _, lo, hi in geometry.regions:
        total = np.sum(abs(fields[lo:hi]))
        support.append(fields[lo:hi] @ (1-2.*coded[lo:hi])/total if total else 0.)
    return all(value >= max(least_support(hi-lo, copies), max(support)/2)
               for value, (_, lo, hi) in zip(support, geometry.regions))


class Trial:
    """One small search ahead of the full domain, checked against the copy."""

    def __init__(self, members, own=None, copies=1):
        self.search = p4longdecode.LongSearch(members)
        self.own = tuple(m.fields for m in (members if own is None else own))
        self.copies = copies

    def advance(self, deadline):
        """The search's result, with an unsupported frame taken out of it."""
        return checked(self.search.advance(deadline=deadline), self.search.members, self.own,
                       self.copies)


def checked(result, members, own, copies=1):
    if result.frame is None:
        return result
    index = result.selected_provenance.member_index
    g = members[index].geometry
    if supports(own[index], p4longdecode.codeword(result.frame, g), g, copies):
        return result
    return p4longdecode.unread(result)
