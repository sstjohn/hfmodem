# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Supervised RTTY contacts on a `qso.Session`, for a station that answers rather
than an operator at the keyboard.

A contact opens only on a call addressed to us, ``<MYCALL> DE <CALL> K``, and only
once the supervisor admits it: a CQ, a QRZ or any other broadcast opens nothing.
Turns alternate. Each side ends its turn with a last word of K, KN or BK; an over
of ours without one means more is coming. A caller ends the contact with a last
word of SK. A line holding a rejected frame, or a character decoded in a case the
decoder had not established, is marked damaged. A line longer than `LINE_BYTES` is
dropped whole through its end, though its last word still ends the over.

Station ID is this class's duty, sent in RTTY as text in our own overs: the first
over of a contact is ``<CALL> DE <MYCALL>``; an over that passes the turn ends
``DE <MYCALL> K`` once ``id_interval_s - timeout_s - ID_LEAD_S`` has passed since
the last ID, because the caller may then hold the turn for ``timeout_s`` before the
contact ends; once ``id_interval_s - ID_LEAD_S`` has passed, a running over gets
``DE <MYCALL>`` ahead of whatever it has yet to send, and a pause gets one on its
own; and `end`, however the contact ended, closes it with
``<CALL> DE <MYCALL> SK``. Only `cancel` drops PTT without one. `ids` lists each ID
as it reached the air.
"""
from __future__ import annotations

from collections import deque
import re

from hfmodem.lanner.qso import CALLSIGN, FS

MARKERS = ('K', 'KN', 'BK')
#: Silence that ends a caller's over whose marker was lost.
QUIET_S = 3.0
#: How long the caller's carrier must have been gone before we key: its tail, the
#: T/R switch and our decoder's lag.
TURNAROUND_S = 1.0
#: How early an ID starts so it is on the air when due: the T/R switch, the
#: transmitter's queue and the ID itself at 45.45 baud, with room.
ID_LEAD_S = 5.0
#: The stream contract's command cap; an over holds no more than the four commands
#: its pump will queue.
LINE_BYTES = 256
OVER_BYTES = 4 * LINE_BYTES
_ITA2 = str.maketrans({'[': '(', '{': '(', '<': '(', ']': ')', '}': ')', '>': ')',
                       '|': '/', '_': '-', '\t': ' ', '\r': None})


class Answer:
    """Owned by one supervisor thread; the session's own thread only feeds `hear`."""

    def __init__(self, session, *, id_interval_s=540.0, timeout_s=300.0):
        if not session.mycall:
            raise ValueError('an answering station needs its callsign')
        if not 0 < timeout_s < id_interval_s - ID_LEAD_S:
            raise ValueError('the caller timeout must leave the ID its lead inside the interval')
        self.session = session
        self.id_interval_s, self.timeout_s = id_interval_s, timeout_s
        self.mycall = session.mycall
        me = re.escape(self.mycall)
        self._address = re.compile(rf'(?:{me} +)+DE +({CALLSIGN.pattern})(?: +\1)*(?: +(K|KN|BK))?')
        self.peer = None
        self.ours = False
        self.closing = False
        self.ids: list[dict] = []
        self._events: list[tuple] = []
        self._frames: deque = deque()
        self._lines: list[tuple[str, bool]] = []
        self._line: list[str] = []
        self._damaged = self._printed = self._overlong = False
        self._keyed = self._ending = False
        self._key_at = self._turn_at = self._heard_at = 0.0
        self._id_at = session.id_at
        self._id_kind = None
        self._id_typed = -float('inf')
        session.hear = self._frames.append

    @property
    def now(self):
        return self.session.audio.samples / FS

    @property
    def keyed(self):
        return self.session.state != 'rx'

    @property
    def sent(self):
        """Every character typed so far has left the card."""
        return not self.session.unsent

    def events(self):
        """('call', peer), ('over', [(line, damaged), ...]) or ('end', reason)."""
        events, self._events = self._events, []
        return events

    def admit(self, peer):
        self.peer, self.ours, self.closing = peer, True, False
        self._reset()
        self.send(f'\n{peer} DE {self.mycall}\n', kind='greeting')

    def send(self, text, *, kind=None, ending=False):
        """Type into our over, keyed once the channel is clear; False when it could not key."""
        if kind is not None:
            self._id_kind, self._id_typed = kind, self.now
        for ch in text.upper().translate(_ITA2):
            if not self.session.type(ch):
                self.session.type('?')
        self._ending = ending
        return self._key()

    def _key(self):
        session = self.session
        if session.state == 'rx' and session.unsent and self.now - self._heard_at >= TURNAROUND_S:
            session.key()
            if session.state == 'rx':
                session.clear()
                self._end('keying failed')
                return False
        if self._ending and session.state == 'tx':
            session.turn_over()
        return True

    def over(self):
        """Pass the turn: K, after our call when the ID comes due."""
        id_at = self.session.id_at
        last = max(self._id_typed, -float('inf') if id_at is None else id_at / FS)
        if self.now - last >= self.id_interval_s - self.timeout_s - ID_LEAD_S:
            self.send(f'DE {self.mycall} K', kind='periodic', ending=True)
        else:
            self.send('K', ending=True)
        self.ours = False

    def pause(self):
        """Unkey once everything typed has gone, keeping the turn: more is coming."""
        if self.session.state == 'tx' and self.sent:
            self.session.turn_over()

    def end(self, reason):
        """Close the contact with our closing ID, dropping anything not yet sent."""
        if self.peer is None or self.closing:
            return
        self.closing, self.ours = True, True
        self.session.clear()
        self.send(f'\n{self.peer} DE {self.mycall} SK', kind='closing', ending=True)

    def cancel(self):
        """PTT down now; the contact ends with no closing ID."""
        self.session.abort()
        self.session.clear()
        self.peer, self.ours, self.closing = None, False, False
        self._id_kind = None
        self._reset()

    def step(self):
        session, now = self.session, self.now
        keyed = self.keyed
        if keyed and not self._keyed:
            self._key_at = now
        elif self._keyed and not keyed:
            self._turn_at = now
        self._keyed = keyed
        if session.id_at != self._id_at:
            self._id_at = session.id_at
            self.ids.append(dict(t=round(session.id_at / FS, 3), kind=self._id_kind or 'text',
                                 peer=self.peer))
            self._id_kind = None
        while session.pieces:
            session.pieces.popleft()
        while self._frames:
            self._take(self._frames.popleft(), now)
        id_due = session.id_at is not None \
            and now - session.id_at / FS >= self.id_interval_s - ID_LEAD_S
        if keyed:
            if id_due and self._id_kind is None:
                self._id_kind, self._id_typed = 'interval', now
                session.interject(f'\nDE {self.mycall}\n')
            return
        if self.peer is None:
            return
        if session.unsent:
            self._key()
            return
        if self.closing:
            self.peer, self.ours, self.closing = None, False, False
            self._reset()
            return
        if id_due and self._key_at > session.id_at / FS:
            self.send(f'\nDE {self.mycall}\n', kind='interval', ending=True)
            return
        if self.ours:
            return
        if (self._lines or self._printed) and now - self._heard_at >= QUIET_S:
            partial = [''.join(self._line)] if self._printed and not self._overlong else []
            self._over([(' '.join(line.split()), True)
                        for line in [line for line, _ in self._lines] + partial])
        elif now - max(self._heard_at, self._turn_at) >= self.timeout_s:
            self._end('caller silent')

    def _end(self, reason):
        if self.peer is not None and not self.closing:
            self.ours = True
            self._events.append(('end', reason))

    def _reset(self):
        self._lines, self._line = [], []
        self._damaged = self._printed = self._overlong = False

    def _over(self, lines):
        self.ours = True
        self._reset()
        self._events.append(('over', lines))

    def _take(self, event, now):
        if self._keyed:
            return
        if event.accepted:
            self._heard_at = now
        if self.closing or self.peer is not None and self.ours:
            return
        if not event.accepted:
            self._damaged = True
            return
        for ch in event.text:
            if ch == '\n':
                self._line_end()
                continue
            if len(self._line) == LINE_BYTES:
                self._overlong = True
                word = ''.join(self._line).rpartition(' ')[2]
                self._line = list(word) if len(word) < LINE_BYTES else []
            self._line.append(ch)
            self._damaged |= not event.shift_known
            self._printed |= not ch.isspace()

    def _line_end(self):
        text, damaged, printed = ' '.join(''.join(self._line).split()), self._damaged, self._printed
        overlong = self._overlong
        self._line, self._damaged, self._printed, self._overlong = [], False, False, False
        if not printed:
            return
        address = None if overlong else self._address.fullmatch(text)
        if self.peer is None:
            if address and address[2] and not damaged:
                self._events.append(('call', address[1]))
            return
        words = text.split()
        if address and address[1] == self.peer:
            if address[2]:
                self._over(self._lines)
        elif words[-1] == 'SK':
            self._reset()
            self._end('caller signed off')
        elif words[-1] in MARKERS:
            if len(words) > 1 and not overlong:
                self._hold(' '.join(words[:-1]), damaged)
            self._over(self._lines)
        elif not overlong:
            self._hold(text, damaged)

    def _hold(self, text, damaged):
        if sum(len(line) for line, _ in self._lines) + len(text) <= OVER_BYTES:
            self._lines.append((text, damaged))
