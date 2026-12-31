# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Passive reader for disclosed traffic. A disclosure never authenticates mail."""
from collections import deque
from dataclasses import replace

from . import plain
from .codec import unpack
from .crypto import digest, listen, verify
from .mail import Message
from .resource import Incoming, chunks
from .station import remember
from .wire import DELIVERY, OPEN, PLAIN, Packet, Peer, destination


class Monitor:
    def __init__(self):
        self.history = deque(maxlen=512)
        self.keys = {}
        self.public = {}
        self.transients = {}
        self.resources = {}
        self.seen = {}
        self.assembly = plain.Assembly()
        self.received = []

    def feed(self, raw):
        try:
            packet = Packet.parse(raw)
            if packet.kind == 1:
                public = Peer.read(packet).public
                remember(self.public, destination(DELIVERY, public), public)
            elif packet.kind == 8 and packet.dest == PLAIN:
                if body := self.assembly.accept(packet):
                    self._message(body, 'plain')
            elif packet.kind == 8 and packet.dest == OPEN and len(packet.data) % 36 == 0:
                for entry in chunks(packet.data, 36):
                    ref, aes = entry[:4], entry[4:]
                    remember(self.keys, ref, aes)
                    for old in self.history:
                        self._try(old, ref)
                    if ref in self.transients:
                        self._transient(self.transients[ref])
            elif packet.kind in (0, 12):
                self.history.append(packet)
                self._try(packet)
        except ValueError:
            return

    def _try(self, p, ref=None):
        key = (p.hash if p.kind == 0 else p.dest)[:4]
        if key not in self.keys or ref is not None and ref != key:
            return
        aes = self.keys[key]
        try:
            if p.kind == 0:
                self._message(p.dest+listen(aes, p.data[32:]))
            elif p.context == 251:
                data = listen(aes, p.data)
                verify(data[32:64], data[64:], p.dest+data[:64])
                remember(self.public, destination(DELIVERY, data[:64]), data[:64])
            elif p.context == 2:
                incoming = Incoming(listen(aes, p.data))
                known = self.resources.get(p.dest)
                if not known or known.hash != incoming.hash:
                    remember(self.resources, p.dest, incoming, 16)
            elif p.context == 4 and p.dest in self.resources:
                data = listen(aes, p.data)
                block = unpack(data[32:])
                if isinstance(block, list) and len(block) == 2:
                    self.resources[p.dest].set_names(block[1])
            elif p.context == 1 and p.dest in self.resources:
                rx = self.resources[p.dest]
                if rx.accept(p.data) and rx.complete:
                    self._body(rx.assemble(lambda data: listen(aes, data)))
            elif p.context in (0, 10):
                self._body(listen(aes, p.data))
        except ValueError:
            return

    def _message(self, raw, mode='open'):
        msg = replace(Message.read(raw, self.public.get(raw[16:32])), mode=mode)
        if msg.id not in self.seen:
            self.received.append(msg)
            remember(self.seen, msg.id, True, 1024)

    def _body(self, data):
        try:
            self._message(data)
            return
        except ValueError:
            pass
        value = unpack(data)
        if isinstance(value, list) and len(value) == 2 and isinstance(value[1], list):
            for item in value[1]:
                if isinstance(item, bytes) and len(item) >= 112:
                    self._transient(item if isinstance(value[0], bytes) else item[:-32])

    def _transient(self, data):
        ref = digest(data)[:4]
        remember(self.transients, ref, data, 128)
        if ref in self.keys:
            self._message(data[:16]+listen(self.keys[ref], data[48:]))
