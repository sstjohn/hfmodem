# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded line assembly and one-page handoff for connected byte streams."""
from collections import deque
from dataclasses import dataclass
import time

from ..model import BusyError, Presentation
from ..policy import ConnectionLease

GOODBYE_S = 30
TOO_LONG = 'Command is too long or contains control characters.'
TYPED_AHEAD = 'Too much typed ahead; line discarded.'
STALE_INPUT = 'Game input discarded; wait for its prompt.'


@dataclass(frozen=True)
class QueuedInput:
    raw: bytes
    request: tuple
    pager: bool

    def __len__(self):
        return len(self.raw)


@dataclass(frozen=True)
class Token:
    entrance: str
    epoch: int
    session_id: str


@dataclass(frozen=True)
class Drain:
    token: Token
    output_id: str
    written: int
    confirmed: int
    sequence: int


class StreamPump:
    def __init__(self, core, transport):
        self.core, self.transport = core, transport
        self.token = None
        self.event = None
        self.pending = b''
        self.offset = 0
        self.lines = deque()
        self.partial = bytearray()
        self.partial_request = None
        self.partial_started = False
        self.partial_pager = False
        self.discard = self.after_cr = False
        self.serial = 0
        self.rejected = False
        self.drain_sequence = 0
        self.goodbye = None

    def up(self, entrance, epoch, peer, capabilities=None):
        if self.token is not None:
            raise BusyError('BBS stream busy')
        capabilities = capabilities or {}
        self.input_encoding = 'utf-8'
        self.encoding = 'utf-8' if capabilities.get('utf8') else 'ascii'
        self.page_bytes = min(1024, capabilities.get('page_bytes', 512))
        if self.page_bytes < 256:
            raise ValueError('stream page ceiling must be at least 256 bytes')
        # Every LF can expand to CRLF, including pages affected by saved preferences.
        presentation = Presentation(width=capabilities.get('width', 72),
            height=capabilities.get('height', 12), page_bytes=(self.page_bytes - 2) // 2,
            ansi_capable=bool(capabilities.get('ansi16')))
        connection = ConnectionLease.start(self.core.config.effective_limits(peer), self.core.clock())
        sid = self.core.open(peer, presentation, connection=connection, mode=entrance)
        self.core.session.output_utf8 = self.encoding == 'utf-8'
        self.core.transfer_supported = False
        self.token = Token(entrance, epoch, sid)
        self.drain_sequence = 0
        self.rejected = False
        self.goodbye = None
        return self.token

    def _reject(self, notice):
        # One notice per run of rejected lines keeps a flood from flooding the pager.
        if not self.rejected:
            self.rejected = True
            self.core._notice(notice)

    def receive(self, token, data):
        if token != self.token or token is None:
            return False
        for byte in data:
            if byte == 10 and self.after_cr:
                self.after_cr = False
                continue
            self.after_cr = byte == 13
            if not self.partial_started:
                self.partial_request = self._request()
                self.partial_pager = self._pager(self.core.session)
                self.partial_started = True
            if byte in (10, 13):
                if not self.discard:
                    if len(self.lines) >= 4 or sum(len(line) for line in self.lines) + len(self.partial) > 1024:
                        self._reject(TYPED_AHEAD)
                    else:
                        self.lines.append(QueuedInput(bytes(self.partial), self.partial_request, self.partial_pager))
                self.partial.clear()
                self.partial_started = False
                self.discard = False
            elif not self.discard:
                if byte in (8, 127):
                    if self.partial:
                        self.partial.pop()
                        if self.input_encoding == 'utf-8':
                            while self.partial:
                                try:
                                    self.partial.decode('utf-8')
                                    break
                                except UnicodeError:
                                    self.partial.pop()
                elif len(self.partial) == 256:
                    self.partial.clear()
                    self.discard = True
                    self._reject(TOO_LONG)
                elif len(self.lines) >= 4 or sum(map(len, self.lines)) + len(self.partial) >= 1024:
                    self.partial.clear()
                    self.discard = True
                    self._reject(TYPED_AHEAD)
                else:
                    self.partial.append(byte)
        return True

    def _request(self):
        s = self.core.session
        return (s.state, s.run_id, s.turn_id, s.input_mode, s.ready, s.door_pause, s.paused)

    @staticmethod
    def _control(line):
        upper = line.strip().upper()
        if upper == 'BBS' or upper.startswith('BBS '):
            word = upper.split()[1] if upper != 'BBS' else ''
            return word not in ('KEY', 'LINE', 'SEND', 'ENTER')
        return False

    @staticmethod
    def _pager(s):
        return bool(s.paused or s.door_pause or s.outstanding and s.outstanding.more
                    or any(event.more for event in s.pending))

    def submit(self, token, input_id, line):
        if token != self.token or token is None:
            return False
        s = self.core.session
        empty_game_line = (not line and s.state == 'playing' and s.ready and s.input_mode == 'line'
                           and not s.pending and not s.outstanding and not s.paused and not s.door_pause)
        action = '' if empty_game_line else 'BBS MORE' if not line else 'BBS REPEAT' if line.upper() == 'REPEAT' else 'BBS MORE' if line.upper() == 'MORE' and self._pager(s) else line
        return self.core.input(token.session_id, input_id, action)

    def send(self, token, event):
        if token != self.token or token is None or event.session_id != token.session_id or self.event:
            return False
        if self.core.session.outstanding != event:
            return False
        text = event.farewell if event.kind in ('close', 'exit') and event.farewell else event.text
        self.pending = (text.replace('\r\n', '\n').replace('\r', '\n') + '\n').replace('\n', '\r\n').encode(self.encoding, 'replace')
        if len(self.pending) > self.page_bytes:
            self.down(token, 'wire page limit exceeded')
            return False
        self.event, self.offset = event, 0
        self.transport.begin(token, event.output_id, len(self.pending))
        return True

    def drained(self, token, output_id, evidence):
        if (token is None or token != self.token or self.event is None
                or output_id != self.event.output_id or evidence.token != token
                or evidence.output_id != output_id or evidence.sequence <= self.drain_sequence
                or self.offset != len(self.pending) or evidence.written != self.offset
                or evidence.confirmed != self.offset):
            return False
        if self.goodbye is not None:
            self.down(token, self.event.text)
            return True
        if not self.core.output_done(token.session_id, output_id, 'complete'):
            return False
        self.drain_sequence = evidence.sequence
        self.event, self.pending, self.offset = None, b'', 0
        return True

    def tick(self):
        self.core.tick()
        token = self.token
        if token is None:
            return
        s = self.core.session
        if s is None or s.id != token.session_id:
            self.down(token, 'BBS closed')
            return
        if self.goodbye is not None and time.monotonic() >= self.goodbye:
            self.down(token, 'goodbye deadline expired')
            return
        if self.event is not None:
            if self.goodbye is None and s.outstanding != self.event:
                self.down(token, 'output identity invalidated')
                return
            if self.offset < len(self.pending):
                try:
                    n = self.transport.write(token, self.event.output_id, self.pending[self.offset:])
                except BlockingIOError:
                    return
                except (OSError, RuntimeError):
                    self.down(token, 'stream write failed')
                    return
                if type(n) is not int or not 0 <= n <= len(self.pending) - self.offset:
                    self.down(token, 'invalid writer progress')
                    return
                self.offset += n
            if self.offset == len(self.pending):
                evidence = self.transport.drain(token, self.event.output_id)
                if evidence is not None:
                    self.drained(token, self.event.output_id, evidence)
            return
        events = self.core.poll(token.session_id)
        if events:
            event = events[0]
            if event.kind in ('close', 'exit'):
                self.goodbye = time.monotonic() + GOODBYE_S
                if not event.text or not self.send(token, event):
                    self.down(token, event.text)
            else:
                self.send(token, event)
            return
        if s.state == 'closed':
            self.down(token, 'BBS closed')
            return
        if not self.lines:
            return
        queued = self.lines[0]
        try:
            line = queued.raw.decode(self.input_encoding, 'strict')
        except UnicodeError:
            self.lines.popleft()
            self._reject('Command is not valid UTF-8 text.')
            return
        pager = queued.pager and line.upper() in ('', 'MORE', 'REPEAT', 'R', 'Q', '?')
        control = self._control(line) or pager
        if pager:
            if line == '?' and not self._pager(s):
                self.lines.popleft()
                self._reject(STALE_INPUT)
                return
            line = {'': 'BBS MORE', 'MORE': 'BBS MORE', 'REPEAT': 'BBS REPEAT',
                    'R': 'BBS REPEAT', 'Q': 'BBS SKIP'}.get(line.upper(), line)
        game_submission = line.strip().upper().startswith('BBS ') and not control
        if not control and (queued.request[0] == 'playing' or s.state == 'playing' or game_submission):
            state, _, _, _, ready, door_pause, paused = queued.request
            if state != 'playing' or not ready or door_pause or paused or queued.request != self._request():
                self.lines.popleft()
                self._reject(STALE_INPUT)
                return
        if (s.state not in ('loading', 'probing', 'starting', 'admitting', 'stopping')
                and not self.core.message_ui.busy and not s.waiting_save
                and (s.adapter is None or s.ready or s.door_pause or control)):
            self.lines.popleft()
            self.serial += 1
            self.rejected = False
            self.submit(token, str(self.serial), line)

    def down(self, token, reason='link ended'):
        if token is None or token != self.token:
            return False
        self.token = None
        self.event, self.pending, self.offset = None, b'', 0
        self.goodbye = None
        self.partial.clear()
        self.partial_request = None
        self.partial_started = False
        self.lines.clear()
        self.discard = self.after_cr = False
        self.core.close(token.session_id, reason)
        self.transport.abort(token, reason)
        return True
