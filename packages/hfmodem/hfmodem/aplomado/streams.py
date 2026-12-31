# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Retain a transfer's byte ranges across changes of frame number and gear."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import NamedTuple

from . import frames as f
from .messages import CHAT, FILE, MAIL, MAX_FILE


@dataclass(eq=False)
class Transfer:
    stream: int
    epoch: int
    data: bytearray = field(default_factory=bytearray)
    urgent: bool = False
    last: bool = False
    finished: bool = False
    offset: int = 0
    spans: list = field(default_factory=list)

    def gaps(self):
        at = self.offset
        for start, stop in self.spans:
            yield at, start
            at = stop
        if at < len(self.data) or self.last and not self.finished and at == self.offset:
            yield at, len(self.data)

    def credit(self, start, stop, last):
        spans = []
        self.finished |= last
        for a, b in sorted([*self.spans, (start, stop)]):
            if a <= self.offset:
                self.offset = max(self.offset, b)
            elif spans and a <= spans[-1][1]:
                spans[-1] = spans[-1][0], max(spans[-1][1], b)
            else:
                spans.append((a, b))
        self.spans = spans


class Piece(NamedTuple):
    transfer: Transfer
    start: int
    stop: int
    part: f.Part


class Outbox:
    def __init__(self):
        self.queues = defaultdict(deque)
        self.epoch = defaultdict(int)
        self.given = defaultdict(int)
        self.completed = defaultdict(int)

    def write(self, stream, data, last, urgent):
        if stream in (MAIL, CHAT) and last:
            raise ValueError('mail and chat stay open')
        if not 0 <= stream <= 255 or stream in (3, 4, 6):
            raise ValueError('unsupported stream')
        queue = self.queues[stream]
        if not queue or queue[-1].last:
            queue.append(Transfer(stream, self.epoch[stream]))
        tx = queue[-1]
        tx.data.extend(data)
        tx.urgent |= urgent
        tx.last = last
        self.given[stream] += len(data)
        if last:
            self.epoch[stream] ^= 1

    def progress(self, stream):
        """Contiguous delivery and bytes acknowledged beyond the first hole."""
        offset = self.completed[stream]
        if not self.queues[stream]:
            return offset, 0
        tx = self.queues[stream][0]
        return offset + tx.offset, sum(b - a for a, b in tx.spans)

    def waiting(self):
        return sum(b - a for q in self.queues.values() for tx in q for a, b in tx.gaps())

    def ready(self):
        return any(q and next(q[0].gaps(), None) for q in self.queues.values())

    def cut(self, size, count, methods, room):
        """Only the first transfer of each stream may be on the air."""
        active = sorted((q[0] for q in self.queues.values() if q), key=lambda t: (not t.urgent, t.stream))
        pieces = []
        used = 27
        for tx in active:
            for start, end in tx.gaps():
                while True:
                    space = room - (used + 12 if pieces else 28)
                    if space <= 0:
                        return pieces
                    stop = min(end, start + size, start + space)
                    bits, packed = f.compress(bytes(tx.data[start:stop]), methods)
                    bits |= tx.epoch << 7 | (f.URGENT if tx.urgent else 0)
                    if tx.last and stop == len(tx.data):
                        bits |= f.LAST
                    part = f.Part(tx.stream, bits, start, packed)
                    pieces.append(Piece(tx, start, stop, part))
                    used += len(packed) + 12
                    if tx.urgent or len(pieces) == count:
                        return pieces
                    start = stop
                    if start == end:
                        break
        return pieces

    def credit(self, pieces, mask):
        for index, (tx, start, stop, part) in enumerate(pieces):
            queue = self.queues[tx.stream]
            if not mask >> index & 1 or not queue or tx is not queue[0]:
                continue
            tx.credit(start, stop, bool(part.flags & f.LAST))
            if tx.finished and tx.offset == len(tx.data):
                queue.popleft()
                self.completed[tx.stream] += tx.offset

    def resume(self, stream, offset):
        if self.queues[stream]:
            tx = self.queues[stream][0]
            if 0 <= offset <= len(tx.data):
                tx.offset, tx.spans, tx.finished = offset, [], False
                return True
        return False

    def abort(self, stream, epoch):
        self.completed[stream] = self.progress(stream)[0]
        self.queues[stream].clear()
        self.epoch[stream] = epoch


def newer(a, b):
    return 0 < (a - b) % 65536 < 32768


@dataclass
class Incoming:
    epoch: int = 0
    sequence: int | None = None
    floor: int | None = None
    resuming: bool = False
    aborted: bool = False
    offset: int = 0
    held: dict = field(default_factory=dict)
    end: int | None = None
    file: bytearray = field(default_factory=bytearray)

    @property
    def complete(self):
        return self.offset == self.end

    def take(self, sequence, part, deliver):
        """Trim overlaps, including a retry cut across a previously held part."""
        epoch = part.flags >> 7
        if self.aborted and epoch != self.epoch:
            return True
        if self.floor is not None and not newer(sequence, self.floor):
            return True
        if epoch != self.epoch and self.sequence is not None and not newer(sequence, self.sequence):
            return True
        data = part.plain()
        start = part.offset
        stop = start + len(data)
        if part.stream == FILE and stop > MAX_FILE + f.LIMIT + 4:
            return False
        if epoch != self.epoch or self.resuming and start == 0:
            self.floor, self.epoch = self.sequence, epoch
            self.offset, self.end = 0, None
            self.held.clear()
            self.file.clear()
        if self.complete:
            return True
        if start > self.offset and stop - self.offset > 1 << 20:
            return False
        self.resuming = self.aborted = False
        if self.sequence is None or newer(sequence, self.sequence):
            self.sequence = sequence
            if self.floor is not None and (sequence - self.floor) % 65536 > 16384:
                self.floor = (sequence - 16384) % 65536
        previous_end = self.end
        if part.flags & f.LAST:
            self.end = stop
        if part.stream == FILE and self.end is not None:
            previous_held = self.held.copy()
        if stop > self.offset and len(data) > len(self.held.get(start, b'')):
            self.held[start] = data
        before = self.offset
        out = bytearray()
        for at in sorted(self.held):
            if at > self.offset:
                break
            out.extend(self.held.pop(at)[self.offset-at:])
            self.offset = before + len(out)
        if out or self.complete:
            if part.stream == FILE:
                self.file.extend(out)
            try:
                deliver(part.stream, bytes(out), self.complete)
            except ValueError:
                if part.stream != FILE or not self.complete:
                    raise
                # A repeat must offer the same final bytes to storage again.
                self.offset, self.end, self.held = before, previous_end, previous_held
                del self.file[before:]
                return False
        return True
