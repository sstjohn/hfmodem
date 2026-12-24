# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import dataclass
import struct
import math

HEADER = struct.Struct('<4sBQqId')
#: `modes` carries the comma-separated modes a runner decodes from here on.
KINDS = ('pcm', 'gap', 'eof', 'modes')
MAX_SAMPLES = 48000 * 60


@dataclass(frozen=True)
class Record:
    kind: str
    epoch: int
    t0: int
    count: int
    pcm: bytes = b''
    queued_at: float = 0.0

    def encode(self):
        if not math.isfinite(self.queued_at) or self.queued_at < 0:
            raise ValueError('invalid monitor queue timestamp')
        if not 0 <= self.count <= MAX_SAMPLES or self.t0 < 0:
            raise ValueError('invalid monitor sample range')
        if len(self.pcm) != {'pcm': self.count * 2, 'modes': self.count}.get(self.kind, 0):
            raise ValueError('monitor PCM length does not match sample count')
        if self.kind == 'eof' and self.count:
            raise ValueError('EOF cannot contain samples')
        return HEADER.pack(b'P2M1', KINDS.index(self.kind), self.epoch, self.t0, self.count, self.queued_at) + self.pcm


    def write_to(self, stream):
        data = memoryview(self.encode())
        while data:
            written = stream.write(data)
            if not written:
                raise BrokenPipeError('monitor pipe stopped accepting records')
            data = data[written:]


def _read(stream, count):
    parts = bytearray()
    while len(parts) < count:
        part = stream.read(count - len(parts))
        if not part:
            break
        parts.extend(part)
    return bytes(parts)


def read_records(stream):
    seen = False
    while header := _read(stream, HEADER.size):
        seen = True
        if len(header) != HEADER.size:
            raise ValueError('truncated monitor header')
        magic, kind, epoch, t0, count, queued_at = HEADER.unpack(header)
        if magic != b'P2M1' or kind >= len(KINDS) or count > MAX_SAMPLES or t0 < 0:
            raise ValueError('invalid monitor record')
        pcm = _read(stream, {'pcm': 2 * count, 'modes': count}.get(KINDS[kind], 0))
        row = Record(KINDS[kind], epoch, t0, count, pcm, queued_at)
        row.encode()
        if row.kind == 'eof' and stream.read(1):
            raise ValueError('audio after monitor EOF')
        yield row
        if row.kind == 'eof':
            return
    if seen:
        raise ValueError('missing monitor EOF')


def raw_records(stream, read_bytes=9600):
    t0 = 0
    while pcm := _read(stream, read_bytes):
        if len(pcm) % 2:
            raise ValueError('partial PCM sample')
        count = len(pcm) // 2
        yield Record('pcm', 0, t0, count, pcm)
        t0 += count
    yield Record('eof', 0, t0, 0)
