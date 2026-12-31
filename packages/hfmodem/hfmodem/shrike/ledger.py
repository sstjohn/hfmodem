# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Original-byte provenance for the PACTOR character stream.

The ARQ still schedules in wire bytes. Moving a field between its queue and
inflight packet does not move this ledger: only peer settlement or explicit
retirement does. A partially settled escape retains its original byte until
the complete representation has been confirmed.
"""
from collections import deque
from dataclasses import dataclass

from .compress import transparent, SB, RUN_PREFIX
from .spec import IDLE


@dataclass
class _Span:
    remaining: int
    original: bytes
    atomic: bool = True


class PayloadLedger:
    def __init__(self):
        self.spans = deque()
        self.held = deque()
        self.waiting = deque()     # accepted host bytes the link has yet to take
        self.accepted = self.confirmed = self.discarded = 0
        self.wire_pending = 0
        self._passed = self._behind = 0
        self._gap = None

    @property
    def pending(self):
        return self.accepted - self.confirmed - self.discarded

    @property
    def in_order(self):
        """The acknowledged prefix, stopping at the first unanswered turn."""
        return self.confirmed if self._gap is None else self._gap

    @property
    def reached(self):
        """How far into the host's stream the peer's acknowledgements have come. Bytes
        a changeover left unanswered count once something after them is confirmed."""
        return self.confirmed + self._passed

    @property
    def unconfirmed(self):
        return b"".join((*(span.original for span in (*self.held, *self.spans)),
                         *self.waiting))

    def hold(self):
        """Retain this turn without credit; later replies settle independently.

        A peer changeover can end a turn whose last field was re-cut and whose
        delivery remains ambiguous. None of that turn may be sent under the
        next turn's counters, or settled by acknowledgements of later writes.
        """
        size = sum(len(span.original) for span in self.spans)
        if size and self._gap is None:
            self._gap = self.confirmed
        self._behind += size
        self.held.extend(self.spans)
        self.spans.clear()
        self.wire_pending = 0

    def settle_held(self) -> bytes:
        """Credit every held turn."""
        out = b"".join(span.original for span in self.held)
        self.held.clear()
        self._passed = self._behind = 0
        self.confirmed += len(out)
        self._gap = None
        return out

    def accept(self, original: bytes):
        """Take host bytes that wait until the link's encryption is known."""
        self.accepted += len(original)
        self.waiting.append(original)

    def withdraw(self) -> None:
        """Discard what still waits."""
        while self.waiting:
            self.discarded += len(self.waiting.pop())

    def queue(self, wire: bytes, original: bytes | None = None, *, waited: bool = False):
        """`waited` says that `accept` has counted `original` already."""
        if original is None:
            if wire:
                self.spans.append(_Span(len(wire), b""))
        else:
            if transparent(original) != wire:
                raise ValueError("host provenance does not match transparent stream")
            if not waited:
                self.accepted += len(original)
            start = 0
            for index, byte in enumerate(original):
                if byte not in (SB, RUN_PREFIX, IDLE):
                    continue
                if start < index:
                    blob = original[start:index]
                    self.spans.append(_Span(len(blob), blob, False))
                self.spans.append(_Span(2, original[index:index + 1]))
                start = index + 1
            if start < len(original):
                blob = original[start:]
                self.spans.append(_Span(len(blob), blob, False))
        self.wire_pending += len(wire)

    def settle(self, n: int) -> bytes:
        if not 0 <= n <= self.wire_pending:
            raise ValueError("settlement exceeds pending wire bytes")
        self.wire_pending -= n
        out = bytearray()
        while n:
            span = self.spans[0]
            take = min(n, span.remaining)
            if not span.atomic:
                out += span.original[:take]
                span.original = span.original[take:]
            span.remaining -= take
            n -= take
            if not span.remaining:
                out += self.spans.popleft().original
        if out:
            self._passed, self._behind = self._passed + self._behind, 0
        self.confirmed += len(out)
        return bytes(out)

    def boundary_after(self, offset: int) -> int:
        """Do not purge half of a character already offered to the peer."""
        if not 0 <= offset <= self.wire_pending:
            raise ValueError("invalid retirement offset")
        end = 0
        for span in self.spans:
            if end >= offset:
                break
            if not span.atomic and end + span.remaining >= offset:
                return offset
            end += span.remaining
        return end

    def boundary_before(self, offset: int) -> int:
        """Largest complete character boundary no later than `offset`."""
        if not 0 <= offset <= self.wire_pending:
            raise ValueError("invalid boundary offset")
        end = 0
        for span in self.spans:
            next_end = end + span.remaining
            if next_end > offset:
                return end if span.atomic else offset
            end = next_end
        return end

    def discard(self, start: int, stop: int):
        if not 0 <= start <= stop <= self.wire_pending:
            raise ValueError("invalid retirement range")
        kept, offset, count = deque(), 0, 0
        for span in self.spans:
            end = offset + span.remaining
            if start <= offset and end <= stop:
                count += len(span.original)
            else:
                if offset < stop and end > start:
                    if span.atomic:
                        raise ValueError("retirement splits a character")
                    prefix = max(0, start - offset)
                    suffix = max(0, end - stop)
                    if prefix:
                        kept.append(_Span(prefix, span.original[:prefix], False))
                    if suffix:
                        kept.append(_Span(suffix, span.original[-suffix:], False))
                    count += span.remaining - prefix - suffix
                else:
                    kept.append(span)
            offset = end
        self.spans = kept
        self.wire_pending -= stop - start
        self.discarded += count

    def retire(self):
        self.withdraw()
        self.discard(0, self.wire_pending)
        self.discarded += sum(len(span.original) for span in self.held)
        self.held.clear()
