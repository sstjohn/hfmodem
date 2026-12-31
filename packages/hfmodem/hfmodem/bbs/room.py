# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The shared board's one room. Only its owner thread changes membership."""
from collections import deque
from dataclasses import dataclass, field

from .messages import MessageError, message_text

LINES = 6
LINE_BYTES = 96
QUIET_S = 4


@dataclass
class RadioTurn:
    """Leave the caller at least as much time as the last page took to drain."""

    after: float = 0
    started: float | None = None

    def defer(self, now):
        self.after = max(self.after, now + QUIET_S)

    def start(self, now):
        self.started = now

    def drained(self, now):
        if self.started is not None:
            self.after = now + max(QUIET_S, now - self.started)
            self.started = None

    def ready(self, core):
        s = core.session
        return (core.clock() >= self.after and not s.paused and not s.outstanding and not s.connection.busy
                and not s.pending and not core.message_ui.busy and not core.mail.busy)


@dataclass
class Inbox:
    lines: deque = field(default_factory=lambda: deque(maxlen=LINES))
    skipped: int = 0

    def put(self, line):
        if len(self.lines) == LINES:
            self.skipped += 1
        self.lines.append(line)

    def take(self, budget):
        while len(self.lines) > 1 and len('\n'.join(self.lines).encode()) + 16 > budget:
            self.lines.popleft()
            self.skipped += 1
        text = '\n'.join(self.lines)
        if self.skipped:
            text = f'{self.skipped} skipped\n{text}'
        self.lines.clear()
        self.skipped = 0
        return text


def radio(core):
    return core.entrance not in ('local', 'SSH')


class Room:
    def __init__(self, allowed):
        self.allowed = allowed
        self.members = {}
        self.recent = deque(maxlen=3)
        self.on_air = deque(maxlen=3)
        self.sent = {}
        self.joins = {}

    @staticmethod
    def limited(log, call, now):
        for name in tuple(log):
            if log[name][-1] <= now - 10:
                del log[name]
        times = log.setdefault(call, deque())
        while times and times[0] <= now - 10:
            times.popleft()
        if len(times) >= 4:
            return True
        times.append(now)
        return False

    def publish(self, author, line, *, speech=False):
        allowed = author.entrance in self.allowed
        if speech:
            self.recent.append(line)
            if allowed:
                self.on_air.append(line)
        for other, inbox in self.members.items():
            if other is not author and (allowed or not radio(other)):
                inbox.put(line)

    def join(self, core):
        s = core.session
        if s.removed:
            core._notice('Removed from the room for this visit.')
            return False
        if s.outstanding or s.pending or core.mail.busy or core._jobs:
            core._notice('Finish the current page first.')
            return False
        if self.limited(self.joins, s.callsign, core.clock()):
            core._notice('Wait before rejoining.')
            return False
        core.message_ui.navigate('room')
        s.state = 'room'
        self.members[core] = Inbox()
        self.publish(core, f'+{s.callsign} {core.entrance}')
        names = ' '.join(f'{c.session.callsign}/{c.entrance}' for c in self.members)
        lines = [f'Room: {names}', 'LEAVE returns. Dot checks now.']
        if core.entrance not in self.allowed:
            lines.append('Your lines do not reach radio callers.')
        lines.extend(self.on_air if radio(core) else self.recent)
        core._display('\n'.join(lines), kind='room')
        return True

    def leave(self, core):
        if self.members.pop(core, None) is not None:
            self.publish(core, f'-{core.session.callsign} {core.entrance}')

    def waiting(self, core):
        inbox = self.members.get(core)
        return bool(inbox and inbox.lines)

    def deliver(self, core, *, turn=False, idle=False):
        s = core.session
        if s.outstanding or s.pending or s.paused or radio(core) and not (turn or idle):
            return
        if s.removed:
            if idle:
                return
            core._notice('Removed from the room.')
            core._lobby()
            return
        inbox = self.members[core]
        if inbox.lines:
            budget = min(240, s.presentation.page_bytes) if radio(core) else 2048
            core._display(inbox.take(budget), kind='room-idle' if idle else 'room')
        elif turn and radio(core):
            core._notice('OK')

    def input(self, core, raw):
        s = core.session
        upper = raw.upper()
        if s.removed:
            self.deliver(core, turn=True)
            return False
        if upper == 'LEAVE':
            self.leave(core)
            s.pending.clear()
            s.paused = False
            core._lobby()
            return True
        if upper.startswith('KICK '):
            if core.entrance != 'local':
                core._notice('Only the local operator can remove callers.')
                return False
            call = upper[5:].strip()
            targets = [c for c in self.members if c.entrance != 'local' and c.session.callsign == call]
            for other in targets:
                other.session.removed = True
                self.leave(other)
            core._notice('Removed.' if targets else 'No such caller.')
            return bool(targets)
        if upper not in ('', '.', 'BBS MORE'):
            try:
                message_text(raw, LINE_BYTES)
            except MessageError:
                core._notice(f'Room lines take {LINE_BYTES} bytes.')
                return False
            if not raw.isprintable():
                core._notice('Plain text only.')
                return False
            if self.limited(self.sent, s.callsign, core.clock()):
                core._notice('Slow down. Four lines per ten seconds.')
                return False
            self.publish(core, f'{s.callsign}: {raw}', speech=True)
        self.deliver(core, turn=True)
        return True
