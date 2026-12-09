# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The RTTY entrance: a `lanner.answer.Answer` on the station's RTTY lane drives the
shared board from the StationBBS owner thread.

A caller opens a contact with ``<BOARD> DE <CALL> K`` and ends each turn with a
last word of K (``OPEN MAILBOX K``); K alone is Enter, which also turns a page, and
SK ends the contact. Pages are uppercase ITA2, 60 columns, at most 160 wire bytes.
The board keys for each page and passes the turn with K only once it waits on the
caller; an over without K means more is coming. A command heard damaged is echoed
and runs only when the caller answers OK, or is replaced by a clean resend; REPEAT
repeats the echo, and otherwise the last page, without running anything.
"""
import threading
import time

from ..model import BusyError
from .stream import Drain, StreamPump

CAPABILITIES = dict(width=60, height=8, page_bytes=160)
CONFIRM = 'OK'
#: The longest a retiring entrance waits on its closing ID, failing or not.
SIGN_OFF_S = 30.0


class RttyEntrance:
    """Hold the station BBS driver lease from start to retirement, idle periods included."""

    def __init__(self, owner, answer, *, observe=None):
        self.owner, self.answer = owner, answer
        self.observe = observe or (lambda event: None)
        self.pump = None
        self.epoch = 0
        self.held = None
        self.page = None
        self.sequence = 0
        self.stop = threading.Event()
        self.deadline = float('inf')
        self.driver = owner.submit(self._drive, self._stop)

    def _stop(self, deadline):
        self.deadline = min(self.deadline, deadline)
        self.stop.set()

    def _drive(self):
        self.pump = StreamPump(self.owner.borrow().core, self, floor=CAPABILITIES['page_bytes'])
        reason = 'entrance failed'
        try:
            while not self.stop.is_set():
                self.tick()
                time.sleep(.005)
            reason = 'operator stop'
            self.pump.down(self.pump.token, reason)
        finally:
            self._stop(time.monotonic() + SIGN_OFF_S)
            self._sign_off(reason)

    def _sign_off(self, reason):
        """The closing ID if the deadline allows; PTT goes down regardless."""
        answer = self.answer
        try:
            answer.end(reason)
            while answer.peer is not None and time.monotonic() < self.deadline - 1:
                answer.step()
                time.sleep(.005)
        finally:
            if answer.peer is not None or answer.keyed:
                answer.cancel()

    def tick(self):
        answer, pump = self.answer, self.pump
        answer.step()
        for kind, value in answer.events():
            self.observe(dict(kind=kind, value=value, t=answer.now))
            if kind == 'call':
                if pump.token is not None or answer.peer is not None:
                    continue
                self.epoch += 1
                try:
                    pump.up('rtty', self.epoch, value, CAPABILITIES)
                except (BusyError, ValueError):
                    continue
                self.held = None
                answer.admit(value)
            elif kind == 'over' and pump.token is not None:
                self._heard(value)
            elif kind == 'end':
                pump.down(pump.token, value)
                answer.end(value)
        pump.tick()
        self._turn()

    def _heard(self, lines):
        token = self.pump.token
        if self.held is not None and len(lines) == 1 and not lines[0][1]:
            if lines[0][0] == CONFIRM:
                lines = [(self.held, False)]
            elif lines[0][0] == 'REPEAT':
                self._echo(self.held)
                return
        self.held = None
        for text, damaged in lines or [('', False)]:
            if damaged:
                self.held = text
                self._echo(text)
                return
            self.pump.receive(token, text.encode('ascii', 'replace') + b'\r')

    def _echo(self, text):
        self.observe(dict(kind='echo', value=text, t=self.answer.now))
        self.answer.send(f'\n?? {text}\n{CONFIRM} RUNS IT, OR RESEND\n')

    def _turn(self):
        answer, pump = self.answer, self.pump
        if pump.token is None or not answer.ours or answer.closing or pump.event is not None:
            return
        core = pump.core
        s = core.session
        if s is None or s.state == 'closed' or s.pending and not s.paused:
            return
        if not s.connection.busy and not core._jobs and not pump.lines:
            answer.over()
        else:
            answer.pause()

    def begin(self, token, output_id, size):
        self.observe(dict(kind='page', value=size, t=self.answer.now))
        self.page = (token, output_id, size)

    def write(self, token, output_id, data):
        if not self.answer.ours or self.answer.closing:
            raise BlockingIOError('the caller has the turn')
        if not self.answer.send(data.decode('ascii', 'replace')):
            raise OSError('RTTY over did not key')
        return len(data)

    def drain(self, token, output_id):
        if self.page is None or self.page[:2] != (token, output_id) or not self.answer.sent:
            return None
        size = self.page[2]
        self.page = None
        self.sequence += 1
        return Drain(token, output_id, size, size, self.sequence)

    def abort(self, token, reason):
        self.page = self.held = None
        self.answer.end(reason)

    def close(self, *, deadline=None):
        """Stop admission, close any contact with its ID within the deadline, return the lease."""
        self._stop(deadline if deadline is not None else time.monotonic() + 30)
        try:
            error = self.driver.exception(max(0, self.deadline - time.monotonic()) + 5)
        except TimeoutError:
            raise RuntimeError('RTTY entrance did not retire') from None
        if error is not None:
            raise RuntimeError('RTTY entrance retirement failed') from error
