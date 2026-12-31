# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Length-delimited packets, burst timing and fragment reassembly."""
from dataclasses import dataclass, field
import math
import secrets

import numpy as np

from .access import signature
from .format import choices
from .grid import station
from .receiver import Frame, Receiver
from .wave import encode


@dataclass
class _Partial:
    created: float
    seen: float
    pieces: dict = field(default_factory=dict)
    last: int | None = None


class Reassembly:
    def __init__(self):
        self.pending = {}

    def accept(self, body, now):
        if len(body) < 5 or body[0] != 0xf3:
            return body
        number = body[1:3]
        seq, flags = body[3:5]
        if flags > 3 or bool(flags & 2) != (seq == 0) or seq == 255:
            return body
        for key, part in list(self.pending.items()):
            if now - part.seen > 120 or now - part.created > 600:
                del self.pending[key]
        piece = body[5:]
        part = self.pending.get(number)
        if part is None or part.pieces.get(seq, piece) != piece:
            part = self.pending[number] = _Partial(now, now)
        part.seen = now
        part.pieces[seq] = piece
        if not flags & 1:
            part.last = seq
        if part.last is not None and all(i in part.pieces for i in range(part.last+1)):
            del self.pending[number]
            return b"".join(part.pieces[i] for i in range(part.last+1))
        while len(self.pending) > 64:
            del self.pending[min(self.pending, key=lambda k: self.pending[k].seen)]
        return None


@dataclass(frozen=True)
class Packet(Frame):
    probe: str | None = None
    report: float | None = None


def _packet(frame, data):
    call = frame.call
    probe = report = None
    prefix, _, rest = data.partition(b":")
    name, colon, message = rest.partition(b":")
    if prefix == b"M73" and colon and 1 <= len(name) <= 12:
        if all(32 < ch < 127 for ch in name):
            call = call or name.decode("ascii")
        if message == b"PROBE" or message.startswith(b"PROBE:"):
            probe = "request"
        elif message.startswith(b"SNR:") and 1 <= len(message[4:]) <= 8:
            try:
                value = float(message[4:])
            except ValueError:
                pass
            else:
                if math.isfinite(value):
                    probe, report = "report", value
    return Packet(data, frame.format, call, frame.snr, frame.time, probe, report)


class Modem:
    """Choose the shortest frame in the configured family unless auto is false.

    long enables non-repeated OFDM long frames in automatic selection.
    Oversize packets raise ValueError unless fragment is enabled. Each
    burst includes an access signature, 150 ms gap and 50 ms tail.
    """

    def __init__(self, call: str, key="O17", *, auto=True, long=False,
                 fragment=False, identifier=None, burst=2, postamble=False):
        self.modes = choices(key, auto, long)
        if key.startswith("O"):
            station(call)
        self.call = call
        self.identifier = secrets.randbelow(65534)+1 if identifier is None else identifier
        self._lead = signature(self.identifier)
        if not 1 <= burst <= 4:
            raise ValueError("burst must be in 1..4")
        self.burst = burst
        self.fragment = fragment
        self.postamble = postamble
        self._number = secrets.randbits(16)
        self._rx = Receiver()
        self._assembly = Reassembly()

    @property
    def busy(self):
        return self._rx.busy

    @property
    def last_station(self):
        return self._rx.last_station

    @property
    def busy_until(self):
        return self._rx.busy_until

    @property
    def time(self):
        return self._rx.time

    def frames(self, packet: bytes):
        """Choose formats and prepend the byte count before PHY padding."""
        limit = self.modes[-1].size - 2
        if not packet:
            raise ValueError("empty packet")
        if len(packet) <= limit:
            bodies = [packet]
        else:
            width = limit-5
            if not self.fragment or len(packet) > 255*width:
                raise ValueError("packet too long")
            prefix = b"\xf3" + self._number.to_bytes(2, "big")
            self._number = (self._number+1) & 65535
            bodies = []
            for seq, pos in enumerate(range(0, len(packet), width)):
                flags = 2*(seq == 0) + (pos+width < len(packet))
                bodies.append(prefix + bytes([seq, flags]) + packet[pos:pos+width])
        for body in bodies:
            mode = next(m for m in self.modes if len(body)+2 <= m.size)
            yield mode.key, len(body).to_bytes(2, "big") + body

    def bursts(self, packet: bytes):
        """Yield one 48 kHz array per burst, including lead, gaps and silent tail."""
        parts = []
        remaining = 0
        for key, data in self.frames(packet):
            if not remaining:
                remaining = 4 if key.startswith("O") and not int(key[1:]) & 1 else self.burst
                parts = [self._lead, np.zeros(7200, np.float32)]
            else:
                parts.append(np.zeros(9600, np.float32))
            parts.append(encode(key, data, self.call, postamble=self.postamble))
            remaining -= 1
            if not remaining:
                yield np.concatenate([*parts, np.zeros(2400, np.float32)])
                parts = []
        if parts:
            yield np.concatenate([*parts, np.zeros(2400, np.float32)])

    def send(self, packet: bytes) -> np.ndarray:
        return np.concatenate(list(self.bursts(packet)))

    def feed(self, samples) -> list[Packet]:
        packets = []
        for frame in self._rx.feed(samples):
            count = int.from_bytes(frame.payload[:2], "big")
            body = self._assembly.accept(frame.payload[2:2+count], frame.time)
            if body:
                packets.append(_packet(frame, body))
        return packets
