# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The chat's modem host for connected packet: the VARA command words over one AX.25 link.

`emit(kind, payload)` receives ('contact', generation) and then ('line', text) for a new
contact, ('line', text), ('data', bytes), ('idle', None) and ('refused', reason). Only the packet owner thread calls in here.
"""
from hfmodem.ax25.connected import State
from hfmodem.ax25.frame import address

WIDTH_HZ = 500


class ChatHost:
    def __init__(self, engine, emit):
        self.engine, self.emit = engine, emit
        self.calling, self.alive = False, True
        engine.state_changed = self._state
        self.told = None
        self.received = 0
        engine.receive = self._receive
        engine.confirmed = lambda _: self._buffer()
        engine.can_accept = lambda: self.alive
        engine.listen = False

    def _receive(self, data):
        self.received += len(data)
        self.emit('data', bytes(data))

    def packet(self, way, raw, answering):
        if self.told:
            from .mail import packet_line
            position = self.engine.delivered if way == 'rx' else self.received
            self.told(way, packet_line(way, raw, position if answering else None))

    def command(self, text):
        """Run one command; ValueError says why it cannot be."""
        engine, (verb, *words) = self.engine, text.upper().split()
        if verb == 'MYCALL' and words:
            for call in words:
                address(call)
            engine.mycall, *engine.aliases = words
        elif verb == 'LISTEN' and words in (['ON'], ['OFF']):
            engine.listen = words == ['ON']
        elif verb == 'CONNECT' and len(words) >= 2 and words[2:3] in ([], ['VIA']):
            via = tuple(call for word in words[3:] for call in word.split(',') if call)
            if words[2:] and not via:
                raise ValueError('VIA names the digipeaters')
            self.calling = True
            try:
                engine.connect(words[1], via)
            except ValueError:
                self.calling = False
                raise
        elif verb == 'DISCONNECT':
            engine.disconnect()
        elif verb == 'ABORT':
            engine.abort('operator abort')
        elif verb == 'CLEANTXBUFFER':
            engine.clear_unsent()
            self._buffer()
        elif verb != f'BW{WIDTH_HZ}':
            raise ValueError(f'unsupported packet command {text}')

    def write(self, data, generation=None):
        """Queue `data` for contact `generation`, or for the one that is up. A link that has
        ended takes none of it, and neither does the next caller's."""
        if self.engine.state is State.CONNECTED and generation in (None, self.engine.generation):
            self.engine.write(data)
            self._buffer()

    @property
    def room(self):
        return self.engine.buffer_limit - self.engine.pending_bytes

    def refused(self, reason):
        """A frame the station did not key is one lost on the air: the link's own timer repeats it."""
        self.emit('refused', reason)

    def _buffer(self):
        self.emit('line', f'BUFFER {self.engine.pending_bytes}')

    def _state(self, state, remote, reason):
        if state is State.CONNECTED:
            self.received = 0
            self.emit('contact', self.engine.generation)
            ends = (self.engine.local, remote) if self.calling else (remote, self.engine.local)
            self.emit('line', 'CONNECTED {} {} {}'.format(*ends, WIDTH_HZ))
            if not self.calling:
                # A packet terminal waits for the station it called to speak.
                self.emit('idle', None)
        elif state is State.DISCONNECTED:
            self.calling = False
            self.emit('line', 'DISCONNECTED')

    def attachment_lost(self):
        self.alive = self.engine.listen = False
        self.engine.aliases = ()
        self.engine.abort('chat attachment lost')
