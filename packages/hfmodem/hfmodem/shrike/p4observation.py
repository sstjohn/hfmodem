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
