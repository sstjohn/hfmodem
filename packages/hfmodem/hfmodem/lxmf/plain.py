# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Signed one-hop mail. One plain packet, or numbered slices with a signed receipt."""
from .crypto import digest, verify
from .wire import PLAIN, Packet

WIDTH = 464 - 19


def split(raw):
    if len(raw) <= 464:
        return [Packet(8, PLAIN, raw)]
    count = (len(raw)+WIDTH-1)//WIDTH
    if count > 74:
        raise ValueError('plain message too large')
    prefix = b'M'+digest(raw)[:16]+bytes([count])
    return [Packet(8, PLAIN, prefix+bytes([i])+raw[i*WIDTH:(i+1)*WIDTH], 1) for i in range(count)]


def proof(identity, mid):
    return Packet(8, PLAIN, mid+identity.ed.sign(mid), 5)


def check(packet, public, mid):
    if packet.context != 5 or packet.data[:-64] != mid:
        raise ValueError('wrong receipt')
    verify(public[32:], packet.data[-64:], mid)


class Assembly:
    def __init__(self):
        self.ref = None
        self.parts = {}

    def accept(self, packet):
        if not packet.context:
            return packet.data
        data = packet.data
        if (packet.context != 1 or not 19 < len(data) <= 464 or data[0] != 77
                or not data[18] < data[17] <= 74):
            raise ValueError('invalid slice')
        if self.ref != data[:18]:
            self.ref = data[:18]
            self.parts.clear()
        self.parts[data[18]] = data[19:]
        if len(self.parts) == data[17]:
            raw = b''.join(self.parts[i] for i in range(data[17]))
            self.parts.clear()
            if digest(raw)[:16] != data[1:17]:
                raise ValueError('bad assembly')
            return raw
