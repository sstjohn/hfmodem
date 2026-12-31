# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The operator's counts, in bytes given to the link, never bytes keyed."""
from dataclasses import dataclass
import re
import time

from hfmodem.core.session_transcript import one_line


def duration(seconds):
    return f'{max(seconds, 1):.0f} s' if seconds < 90 else f'{seconds / 60:.0f} min'


def elapsed(seconds):
    if seconds < 60:
        return f'{max(seconds, 0):.0f} s'
    minutes = int(seconds // 60)
    days, hours, minutes = minutes // 1440, minutes // 60 % 24, minutes % 60
    parts = (days, 'day' if days == 1 else 'days'), (hours, 'h'), (minutes, 'min')
    return ' '.join(f'{count} {unit}' for count, unit in parts if count)


def amount(done, total, note, rate=None, *, separator=' of '):
    text = f'{done}{separator}{total} bytes {note}, {100 * done // max(total, 1)}%'
    if rate:
        text += f', {8 * rate:.0f} bit/s'
        if done < total:
            text += f', {duration((total - done) / rate)} left'
    return text


def burst_seconds(line):
    match = re.search(r'(?:^|, )(\d+(?:\.\d+)?) s(?:[,:]|$)', line)
    return float(match[1]) if match else None


def transmitting(elapsed, seconds):
    return f'{min(int(max(0, elapsed)), int(seconds))} of {seconds:.1f} s'


@dataclass
class Transfer:
    """One link. A newly filled queue starts a fresh count and rate."""
    written: int = 0
    confirmed: int = 0
    received: int = 0
    first: int = 0
    started: float = 0.
    rate: float | None = None

    def add(self, size, now):
        if self.written == self.confirmed:
            self.first, self.started, self.rate = self.written, now, None
        self.written += size

    def acknowledge(self, position, now, ahead=0):
        self.confirmed = min(self.written, max(self.confirmed, position))
        elapsed = now - self.started
        if elapsed >= 5:
            self.rate = (self.confirmed + ahead - self.first) / elapsed

    def buffer(self, left, now):
        if left < 0:
            return
        pending = self.written - self.confirmed
        if left > pending:
            self.add(left - pending, now)
        elif left < pending:
            self.acknowledge(self.written - left, now)

    def sending(self, message=None, ahead=0):
        if message:
            title, done, total = message
            note = 'confirmed in order' if ahead else 'confirmed'
            return f'Sending "{one_line(title)}": ' + amount(done, total, note, self.rate)
        if self.written > self.first:
            return amount(self.confirmed + ahead - self.first, self.written - self.first, 'confirmed', self.rate)
        return ''

    def receiving(self, message=None):
        if message:
            title, done, total = message
            return f'Receiving "{one_line(title)}": ' + amount(done, total, 'received')
        return f'{self.received} bytes received' if self.received else ''


ACK = re.compile(r' ack=(\d+)(?:\+(\d+))?(?:/(\d+))?\b')


class Receipts:
    """Absolute modem positions, one per direction. Held bytes count on first receipt."""

    def __init__(self):
        self.seen = dict(rx=0, tx=0)

    def read(self, way, line):
        if match := ACK.search(line):
            return self.note(way, int(match[1]), int(match[2] or 0), wire=int(match[3]) if match[3] else None)
        return ''

    def note(self, way, position, held=0, *, message=None, wire=None):
        total = position + held if wire is None else wire
        new = max(0, total - self.seen[way])
        self.seen[way] += new
        amount = f'{new} bytes' if not new or wire is None or wire == position else f'{new} link bytes'
        done = f'{message[0]} of {message[1]}' if message else f'{position} so far'
        if held:
            done = (done if message else str(position)) + f' in order, {held} held'
        return f', {amount}, {done}'


class MailScreen:
    """RadioPost on a host link. An empty queue before its first report confirms nothing."""

    def __init__(self, client, confirmed, clock=time.monotonic):
        self.client, self.confirmed, self.clock = client, confirmed, clock
        self.transfer = Transfer()

    def counting(self):
        return False

    def changes(self, *, ending=False):
        session, sent = self.client.session, self.transfer
        confirmed, now = self.confirmed(), self.clock()
        if session.written > sent.written:
            sent.add(session.written - sent.written, now)
        if confirmed > sent.confirmed:
            sent.acknowledge(confirmed, now)
            yield sent.sending(session.sending(sent.confirmed))
        if self.client.delivered > sent.received:
            sent.received = self.client.delivered
            yield sent.receiving(session.arriving)
