# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Client for the Winlink Modem Host Interface, WMHI 1.1.

    with WmhiClient(8500) as modem:
        modem.configure('N0CALL', width=2300)
        modem.connect('W1AW')
        modem.send(b'...')
        modem.finish()              # returns only once the other station has everything
"""
from __future__ import annotations

import socket
import threading
import time
from collections import deque

from .client import ModemError


#: A byte written this close to the end of a session was on no air.
_CROSSING_S = 1.


class Refused(ModemError):
    """The modem answered WRONG."""


class SessionFailed(ModemError):
    """The session ended with a SESSIONFAILED `reason`."""

    def __init__(self, reason):
        super().__init__(f'the session failed: {reason}')
        self.reason = reason


class WmhiClient:
    def __init__(self, port, host='127.0.0.1', *, timeout=10.):
        self.address, self.timeout = (host, port), timeout
        self.name = self.version = ''
        self.widths, self.features = (), frozenset()
        #: The mode of the latest call or link, on a port over several once `modes` was asked.
        self.mode = None
        #: Bytes not yet acknowledged, and whether the channel is in use.
        self.buffer, self.busy = 0, False
        self._replies, self._moved = deque(), threading.Condition()
        self._link = self._failure = self._data = None
        self._state, self._armed, self._limit_s = 'idle', False, 0.
        self._received, self._gone = bytearray(), False
        # When `send` last wrote, and whether our DISCONNECT was asked, then taken.
        self._wrote_at, self._goodbye = None, None
        self._calls = ()
        self._control = socket.create_connection(self.address, timeout)
        self._control.settimeout(None)
        threading.Thread(target=self._read_control, name='wmhi-control', daemon=True).start()
        try:
            said = dict(word.split('=', 1) for word in self.command('CAPABILITIES').split()[1:])
        except BaseException:
            self.close()
            raise
        self.name, self.version = said['NAME'], said['VER']
        self.widths = tuple(int(width) for width in said.get('BW', '').split(',') if width)
        self.features = frozenset(said.get('FEATURES', '').split(',')) - {''}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for sock in (self._control, self._data):
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()

    # -- what the modem says

    def _read_control(self):
        waiting = b''
        while True:
            try:
                chunk = self._control.recv(4096)
            except OSError:
                chunk = b''
            with self._moved:
                if not chunk:
                    self._gone = True
                *lines, waiting = (waiting + chunk).split(b'\r')
                for line in lines:
                    self._heard(line.decode('ascii', 'replace').strip())
                self._moved.notify_all()
            if not chunk:
                return

    def _heard(self, line):
        verb, *words = line.split() or ['']
        if verb in ('OK', 'WRONG', 'CAPABILITIES', 'MODES'):
            self._replies.append(line)
            if self._goodbye == 'asked':
                self._goodbye = 'taken'
        elif verb == 'DATAREADY':
            self._armed = True
        elif verb == 'MODE':
            self.mode = words[0]
        elif verb == 'BUFFER':
            self.buffer = int(words[0])
        elif verb == 'BUSY':
            self.busy = words == ['ON']
        elif verb == 'CONNECTING':
            self._limit_s = int(words[0]) / 1000
        elif verb == 'CONNECTED':
            self._link, self._state = tuple(words), 'connected'
            self._armed, self._failure = False, None
            self._wrote_at = self._goodbye = None
        elif verb == 'SESSIONFAILED':
            self._failure = ' '.join(words)
        elif verb == 'DISCONNECTED':
            self._state = 'idle'
            if (self._goodbye != 'taken' and self._wrote_at is not None
                    and time.monotonic() - self._wrote_at < _CROSSING_S):
                self._failure = self._failure or 'DATA_LOST'

    def _read_data(self, sock):
        while True:
            try:
                chunk = sock.recv(65536)
            except OSError:
                chunk = b''
            with self._moved:
                self._received += chunk
                self._moved.notify_all()
            if not chunk:
                return

    def _wait(self, what, seconds):
        with self._moved:
            self._moved.wait_for(lambda: what() or self._gone, seconds)
            if what():
                return True
            if self._gone:
                raise ModemError('the modem closed the connection')
            return False

    # -- what a program asks for

    def command(self, line):
        """Send `line`, and return the reply that is not WRONG."""
        self._control.sendall(line.encode('ascii') + b'\r')
        if not self._wait(lambda: self._replies, self.timeout):
            raise ModemError(f'no answer to {line}')
        reply = self._replies.popleft()
        if reply == 'WRONG':
            raise Refused(f'{line} was refused')
        return reply

    def configure(self, *calls, width):
        self.command('MYCALL ' + ' '.join(calls))
        self.command(f'BW{width}')
        self._calls = calls

    def modes(self):
        """The modes of a port over several. Asking has the modem name the mode of each contact."""
        return tuple(self.command('MODES').split()[1:]) if 'MODES' in self.features else ()

    def call_in(self, mode):
        """The mode `connect` uses from here on."""
        self.command(f'MODE {mode}')

    def _arm(self):
        """The data connection the next session uses."""
        if self._armed:
            return
        self._data = socket.create_connection((self.address[0], self.address[1] + 1), self.timeout)
        self._data.settimeout(None)
        self._received.clear()
        threading.Thread(target=self._read_data, args=(self._data,), name='wmhi-data', daemon=True).start()
        if not self._wait(lambda: self._armed, self.timeout):
            raise ModemError('the modem did not take the data connection')

    def connect(self, called, source=None):
        """(caller, called, width) once the link is up; `ModemError` if nobody answered."""
        self._arm()
        self._state, self._link = 'calling', None
        try:
            self.command(f'CONNECT {source or self._calls[0]} {called}')
        except Refused:
            self._state = 'idle'
            raise
        self._wait(lambda: self._limit_s, self.timeout)
        self._wait(lambda: self._state != 'calling', self._limit_s + self.timeout)
        if self._link is None:
            raise ModemError(f'{called} did not answer')
        return self._link

    def answer(self, seconds):
        """(caller, called, width) of the next call, or None if none came."""
        if self._state != 'connected':
            self._link = None
        self._arm()
        self.command('LISTEN ON')
        if self._wait(lambda: self._link, seconds):
            return self._link
        self.command('LISTEN OFF')
        return None

    def send(self, data):
        """Give the modem `data`. `finish` says whether the other station got it."""
        with self._moved:
            if self._state != 'connected':
                self._failure = self._failure or 'DATA_LOST'
                return
        self._data.sendall(data)
        with self._moved:
            self._wrote_at = time.monotonic()
            if self._state != 'connected' and self._goodbye != 'taken':
                self._failure = self._failure or 'DATA_LOST'

    def recv(self, seconds):
        """What has arrived, or b'' if nothing does."""
        self._wait(lambda: self._received, seconds)
        with self._moved:
            data = bytes(self._received)
            self._received.clear()
        return data

    def finish(self, seconds=90.):
        """End the session. `SessionFailed` if the other station may lack some of what was sent."""
        if self._state == 'connected':
            try:
                self._data.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            self._goodbye = 'asked'
            self.command('DISCONNECT')
        self.ended(seconds)

    def ended(self, seconds):
        """Wait for the session's end, whoever ends it."""
        if not self._wait(lambda: self._state == 'idle', seconds):
            raise ModemError('the session did not end')
        if self._failure:
            raise SessionFailed(self._failure)

    def abort(self):
        self.command('ABORT')
