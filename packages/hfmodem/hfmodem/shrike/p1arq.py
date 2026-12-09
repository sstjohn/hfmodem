# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""PACTOR-1's alternating acknowledgements and receive commitments."""

from dataclasses import dataclass
from enum import Enum, auto

from .pactor1 import CS_ACK_A, CS_ACK_B, CS_SPEED


@dataclass(frozen=True)
class AckPhase:
    counter: int
    word: int

    def at(self, counter: int) -> int:
        return self.word ^ ((counter - self.counter) & 1)


class SpeedExchange(Enum):
    READY = auto()
    FIRST_100 = auto()
    TRIAL_200 = auto()


@dataclass(frozen=True)
class KeyedBlock:
    baud: int
    announcement: int


@dataclass
class SendTurn:
    phase: AckPhase | None = None
    previous_word: int | None = None
    speed: SpeedExchange = SpeedExchange.READY

    def setup(self, word: int) -> None:
        self.previous_word = word
        if word == CS_SPEED:
            self.restart_at_100(1)
        else:
            self.phase = AckPhase(1, CS_ACK_B)

    def restart_at_100(self, counter: int, *, reject: bool = True) -> None:
        if reject:
            self.phase = AckPhase(counter, CS_ACK_A)
        self.speed = SpeedExchange.FIRST_100

    def expected(self, counter: int, *, breakin: bool = False) -> int:
        if breakin:
            return CS_ACK_A
        return counter & 1 if self.phase is None else self.phase.at(counter)

    def settle(self, counter: int, word: int) -> None:
        self.phase = AckPhase(counter, word)
        self.speed = SpeedExchange.READY

    def observe(self, word: int) -> bool:
        held = word == self.previous_word
        self.previous_word = word
        return held


@dataclass(frozen=True)
class AcceptedBlock:
    counter: int
    ack: int
    recut: bool
    final: bool


@dataclass
class RejectedBlock:
    held_counter: int | None = None


@dataclass
class ReceiveTurn:
    accepted: AcceptedBlock | None = None
    rejected: RejectedBlock | None = None
    opening: AckPhase | None = None
    initial_reply: int = CS_ACK_B

    @property
    def owed(self) -> int:
        if self.rejected is not None:
            return CS_SPEED
        if self.accepted is not None:
            return self.accepted.ack
        return self.initial_reply

    def repeats_goodbye(self, counter: int) -> bool:
        last = self.accepted
        return last is not None and last.final and last.counter == counter

    def accept(self, counter: int, *, final: bool = False) -> None:
        last = self.accepted
        if self.rejected is not None:
            self.accepted = AcceptedBlock(counter, CS_ACK_A, True, final)
            self.rejected = None
        elif last is not None and last.counter == counter:
            self.accepted = AcceptedBlock(counter, last.ack, last.recut, final)
        else:
            phase = (AckPhase(last.counter, last.ack) if last is not None
                     else self.opening)
            ack = counter & 1 if phase is None else phase.at(counter)
            self.accepted = AcceptedBlock(counter, ack, False, final)
