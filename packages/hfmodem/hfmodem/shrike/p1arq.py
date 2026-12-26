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
    new_100: bool = False


@dataclass
class RejectedBlock:
    held_counter: int | None = None


@dataclass(frozen=True)
class ReceiveSpeed:
    clean: int = 0
    multiplier: int = 1
    requested_on: int | None = None
    missed: bool = False
    risen_on: int | None = None


@dataclass
class ReceiveTurn:
    accepted: AcceptedBlock | None = None
    rejected: RejectedBlock | None = None
    opening: AckPhase | None = None
    initial_reply: int = CS_ACK_B
    speed: ReceiveSpeed = ReceiveSpeed()

    def speed_reply(self, baud: int, *, read: bool, after: int | None) -> tuple[int, ReceiveSpeed]:
        """Plan the word and the speed state it commits. Keep the ordinary ACK in phase."""
        block, speed = self.accepted, self.speed
        if block is None or block.final or self.rejected is not None:
            return self.owed, ReceiveSpeed()
        if baud == 200:
            risen = speed.requested_on not in (None, block.counter) or speed.risen_on == block.counter
            return block.ack, ReceiveSpeed(risen_on=block.counter if risen else None)
        if speed.requested_on is not None:
            backoff = min(8, speed.multiplier * 2)
            if block.counter != speed.requested_on:
                # The peer advanced at 100 Bd. Its first new block counts.
                return block.ack, ReceiveSpeed(int(read and block.new_100), backoff)
            if read:
                return CS_SPEED, speed
            if not speed.missed:
                return CS_SPEED, ReceiveSpeed(multiplier=speed.multiplier,
                                              requested_on=block.counter, missed=True)
            return block.ack, ReceiveSpeed(multiplier=backoff)
        if not read:
            return block.ack, ReceiveSpeed(multiplier=speed.multiplier)
        if not block.new_100:
            return block.ack, speed
        clean = speed.clean + 1
        if not block.recut and after is not None and clean >= after * speed.multiplier:
            return CS_SPEED, ReceiveSpeed(multiplier=speed.multiplier, requested_on=block.counter)
        return block.ack, ReceiveSpeed(clean, speed.multiplier)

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

    def accept(self, counter: int, *, final: bool = False, new_100: bool = False) -> None:
        last = self.accepted
        if self.rejected is not None:
            ack, recut = CS_ACK_A, True
            self.rejected = None
        elif last is not None and last.counter == counter:
            ack, recut = last.ack, last.recut
        else:
            phase = (AckPhase(last.counter, last.ack) if last is not None
                     else self.opening)
            ack = counter & 1 if phase is None else phase.at(counter)
            recut = False
        self.accepted = AcceptedBlock(counter, ack, recut, final, new_100)
