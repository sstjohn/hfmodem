# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Shared P4 receive coordinates and immutable evidence records."""

from dataclasses import dataclass
from enum import StrEnum
from . import p4frame

WORD_HORIZON_S = 0.275
RESPONSE_S = 0.935
"""Centre of the 0.90-0.97 s bracket after our packet's start where a peer's word
answers it: VE3KPG answers at +0.944-0.950, N9VC reaches +0.968."""
LONG_RESPONSE_S = 3.403
# Stock answers start 0.925 s after a short-class packet and 3.425 s after a
# long or chirp, as heard there. Each is read up to 45 ms later than that, the
# round trip to a peer about 4,200 miles away, and the read falls equally far
# ahead of our next key in both classes.
LONG_RESPONSE_LATE_S = .067
REQUEST_RESPONSE_LATE_S = .045
# Peer words on the 11-14..11-17 tapes sit within 3.7 Hz of its packets' carrier.
PEER_WORD_CFO_HZ = 10.


class Kind(StrEnum):
    WORD = "word"
    BODY = "body"
    SHORT = "short"
    LONG = "long"
    NORMAL = "normal"
    CHIRP = "chirp"


@dataclass(frozen=True)
class P4Timing:
    """Only the caller spends the extra time before answering a packet."""
    cycle_s: float = 1.25
    calling: bool = True

    def __post_init__(self):
        if self.cycle_s not in (1.25, 1.4):
            raise ValueError("unknown P4 cycle")

    def period(self, kind):
        return round(3*self.cycle_s, 2) if kind in (Kind.LONG, Kind.CHIRP) else self.cycle_s

    @property
    def path_s(self):
        return self.cycle_s - 1.25 if self.calling else 0.

    def _extra(self, kind):
        return self.period(kind) - (3.75 if kind in (Kind.LONG, Kind.CHIRP) else 1.25)

    def _key(self, kind, calling):
        base = 3.425 if kind in (Kind.LONG, Kind.CHIRP) else .925
        return base + self._extra(kind) if calling else base

    def ours(self, kind):
        return self._key(kind, self.calling)

    @property
    def repeat_shift_s(self):
        """From a long's answer slot to that of its announcement's third repeat."""
        return round(self.ours(Kind.SHORT) + 2*self.cycle_s - self.ours(Kind.LONG), 3)

    def peer_key(self, kind):
        return self._key(kind, not self.calling)

    def theirs(self, kind):
        """Centre of the receive window, relative to our key."""
        base = LONG_RESPONSE_S if kind in (Kind.LONG, Kind.CHIRP) else RESPONSE_S
        return base if self.calling else base + self._extra(kind)

    def after_our_word(self, kind):
        return round(self.period(kind) - self.ours(kind), 3)

    def after_their_word(self, kind):
        return round(self.period(kind) - self.peer_key(kind), 3)

    def in_window(self, delta, fs, slack=.035):
        return -round(slack*fs) <= delta <= round((slack + self.path_s)*fs)

    def packet_span(self, cycle, fs):
        # The extra time extends the quiet gap after the same waveform.
        kind = Kind.LONG if cycle == round(self.period(Kind.LONG)*fs) else Kind.SHORT
        return cycle - round((.410 + self._extra(kind))*fs)

    def reply_drain(self):
        return self.peer_key(Kind.LONG) + self.period(Kind.LONG) + self.cycle_s


class Registered(StrEnum):
    NEW = "new"
    ENRICHED = "enriched"
    DUPLICATE = "duplicate"
    CONFIRMED = "confirmed"
    CONTRADICTED = "contradicted"
    EXPIRED = "expired"
    EXTENDED = "extended"


@dataclass(frozen=True)
class Observation:
    kind: Kind
    fs: int
    origin: int
    first_chip: int
    stream_sample: int
    duration_s: float
    cfo_hz: float
    coherence: float
    slot: int | None = None
    provisional: bool = False
    symbols_read: int = 0
    extent_s: float | None = None
    word: str | None = None
    score: float = 0.0
    shift: int = 0
    after: int | None = None
    frame: p4frame.Frame | None = None
    header: str | None = None
    value: int | None = None
    walsh_peak: int | None = None
    lattice: float = 0.0
    chirp: object | None = None
    weak: bool = False
    unexpected: bool = False
    placed: bool = False
    peer_raster_tail: bool = False
    sf8: bool = False
    speedlevel: str | None = None
    word_span_supported: bool = False
    form: str | None = None
    late_decode: bool = False
    # Independent channel-bit agreement with the immediately preceding physical
    # copy, in this form and on its raster. This is never CRC/source credit.
    repeat_of: int | None = None


@dataclass(frozen=True)
class RegisteredObservation:
    observation: Observation
    outcome: Registered
    replaced: Observation | None = None
    answered: int | None = None
    responds_to: int | None = None
    response_generation: int | None = None
    response_slot: int | None = None
    response_owner: object | None = None
    peer_watch_generation: int | None = None
    # Only historical watch refinements need this current primary-read proof.
    primary_packet_due: int | None = None
