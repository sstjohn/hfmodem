# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Cauchy erasure coding and the two eight-block windows."""
from dataclasses import dataclass, field
from functools import cache
from zlib import crc32

import numpy as np

from .frames import Segment


class BadBlock(ValueError):
    pass


@cache
def field_tables():
    powers = np.empty(255, np.uint8)
    value = 1
    for i in range(255):
        powers[i] = value
        value = (value << 1) ^ (0x11d if value >= 128 else 0)
    log = np.zeros(256, int)
    log[powers] = np.arange(255)
    product = powers[(log[:, None]+log) % 255]
    product[0] = product[:, 0] = 0
    return product, powers[-log]


def coefficients(k, indices):
    _, inverse = field_tables()
    parity = np.array(indices)[:, None]-k
    return inverse[parity ^ np.arange(256-k, 256)]


def pieces(source, start, count):
    product, _ = field_tables()
    k = len(source)
    indices = (np.arange(count)+start) % 256
    out = np.empty((count, len(source[0])), np.uint8)
    mask = indices >= k
    raw = np.frombuffer(b"".join(source), np.uint8).reshape(k, -1)
    out[~mask] = raw[indices[~mask]]
    if mask.any():
        matrix = coefficients(k, indices[mask])
        out[mask] = np.bitwise_xor.reduce(product[matrix[:, :, None], raw], axis=1)
    return tuple(row.tobytes() for row in out)


def recover(k, received):
    missing = [i for i in range(k) if i not in received]
    if missing:
        product, inverse = field_tables()
        parity = [i for i in received if i >= k][:len(missing)]
        matrix = coefficients(k, parity)
        raw = np.array([list(received[i]) for i in parity], np.uint8)
        for i in range(k):
            if i in received:
                raw ^= product[matrix[:, i, None], np.frombuffer(received[i], np.uint8)]
        aug = np.column_stack((matrix[:, missing], raw))
        # Every square submatrix of this Cauchy matrix is nonsingular.
        for i in range(len(missing)):
            pivot = product[inverse[aug[i, i]], aug[i]]
            aug ^= product[aug[:, i, None], pivot]
            aug[i] = pivot
        for i, row in zip(missing, aug):
            received[i] = row[len(missing):].tobytes()
    return b"".join(received[i] for i in range(k))


def checksum(seed, number, k, data):
    return crc32(seed.to_bytes(4, "little")+bytes([number & 255, k])+data).to_bytes(4, "little")


@dataclass
class Incoming:
    k: int
    fill: int
    have: dict = field(default_factory=dict)
    data: bytes | None = None

    @property
    def need(self):
        return max(0, self.k-len(self.have))


class Reader:
    def __init__(self, seed):
        self.seed = seed
        self.delivered = 0
        self.base = 0
        self.window = {}

    def state(self):
        needs = tuple(self.window[i].need if i in self.window else 127 for i in range(self.base, self.base+8))
        first = self.window.get(self.base)
        gap = next((i for i in range(first.k) if i not in first.have), 255) if first else 255
        return self.base & 15, needs, gap

    def add(self, part):
        delta = (part.block-self.base) % 16
        if delta >= 8:
            return b""
        number = self.base+delta
        block = self.window.setdefault(number, Incoming(part.k, part.fill))
        if (block.k, block.fill) != (part.k, part.fill):
            raise BadBlock("inconsistent Mercury block")
        for offset, piece in enumerate(part.pieces):
            if not block.need:
                break
            block.have[(part.index+offset) % 256] = piece
            if not block.need:
                body = recover(block.k, block.have)
                end = len(body)-block.fill-4
                block.data = body[:end]
                if end < 0 or checksum(self.seed, number, block.k, block.data) != body[end:end+4]:
                    raise BadBlock("Mercury block check failed")
        result = bytearray()
        while self.base in self.window and not self.window[self.base].need:
            result.extend(self.window.pop(self.base).data)
            self.base += 1
        self.delivered += len(result)
        return bytes(result)


@dataclass
class Outgoing:
    source: tuple
    fill: int
    length: int
    index: int = 0
    need: int = 127
    got: int = 0
    gap: int = 255


class Writer:
    def __init__(self, seed, size):
        self.seed, self.size = seed, size
        self.confirmed = 0
        self.next = 0
        self.queue = bytearray()
        self.window = {}

    @property
    def pending(self):
        return len(self.queue)+sum(b.length for b in self.window.values())

    @property
    def needed(self):
        return sum(min(b.need, len(b.source)) for b in self.window.values())

    @property
    def left(self):
        """Bytes the peer still lacks by its last report, which also counts the pieces of an open block."""
        return self.pending-sum(min(b.length-1, b.got*self.size) for b in self.window.values())

    def open(self):
        count = min(96*self.size-4, len(self.queue))
        data = bytes(self.queue[:count])
        del self.queue[:count]
        fill = -(count+4) % self.size
        k = (count+4+fill)//self.size
        data += checksum(self.seed, self.next, k, data)+bytes(fill)
        raw = tuple(data[i:i+self.size] for i in range(0, len(data), self.size))
        self.window[self.next] = Outgoing(raw, fill, count)
        self.next += 1

    def confirm(self, control):
        base = self.next-(self.next-control.base) % 16
        if not self.next-8 <= base <= self.next:
            return
        for i, block in list(self.window.items()):
            if i < base or not control.needs[i-base]:
                self.confirmed += block.length
                del self.window[i]
            else:
                block.need = control.needs[i-base]
                block.got = max(0, len(block.source)-block.need)
                # A gap at the next piece is already covered by the normal run.
                block.gap = control.gap if i == base and control.gap < block.index else 255

    def repair(self, mode, number):
        block = self.window[number]
        count = min(2, (mode.payload-6)//self.size)
        part = Segment(number & 15, len(block.source), block.index, block.fill,
                       pieces(block.source, block.index, count))
        block.index = (block.index+count) % 256
        return (part,)

    def round(self, mode, count, floor=False, repeat=False, *, control=False):
        # Only a data round elicits confirmation of blocks credited by patterns.
        if count and self.window and not any(b.need for b in self.window.values()):
            return [self.repair(mode, min(self.window))]
        frames, sent = [], {}
        for frame in range(count):
            embedded = control and frame == 0
            space = mode.payload-2-(18 if embedded else 0)
            parts = []
            while space >= 4+self.size and len(parts) < 8-embedded:
                for i, block in self.window.items():
                    need = min(block.need, len(block.source))-sent.get(i, 0)
                    if need > 0:
                        break
                    if floor:
                        return frames
                else:
                    if not self.queue or self.window and self.next >= min(self.window)+8:
                        break
                    self.open()
                    continue
                room = min(63, (space-4)//self.size)
                index = block.index
                if room > 2 and block.gap < min(index, len(block.source)):
                    index, block.gap = block.gap, 255
                    amount = min(block.index-index, need, 2)
                else:
                    extra = 1 if floor else 2 if need > 20 and block.index else 0
                    amount = min(room, need+extra)
                    block.index = (index+amount) % 256
                source = block.source
                parts.append(Segment(i & 15, len(source), index, block.fill, pieces(source, index, amount)))
                sent[i] = sent.get(i, 0)+amount
                space -= 4+amount*self.size
                if floor:
                    break
            if not parts:
                break
            frames.append(tuple(parts))
        if repeat and not floor and frames and len(frames) < count:
            frames.append(self.repair(mode, next(reversed(sent))))
        return frames
