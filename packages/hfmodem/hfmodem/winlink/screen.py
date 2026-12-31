# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What a mail exchange is doing, for the live screen.

`MailScreen` prints two kinds of line. `progress:` is the state of the work: the
message on the way, its bytes the far end has confirmed, the rate and the time
left. `mail stream:` places the bytes the link was given and the bytes it
delivered, so a screen can say which message a transmission carries.

The console reads the counts on its own thread. A listener reads them on its
owner's poll and takes only the changes worth a line in chat.
"""
from collections import deque
from contextlib import contextmanager
import json
import os
import sys
import threading
import time
from typing import NamedTuple

from ..core.progress import amount
from ..core import console
from ..core.session_transcript import one_line
from .progress import MailMeter

#: How often the counts are read, how long an unchanged count waits for a newer
#: rate, and the stretch the rate is measured over.
POLL_S, REFRESH_S, RATE_S = .5, 10., 60.
#: Answers that leave nothing of a message to send.
SETTLED = {'duplicate': 'the other station already had it', 'rejected': 'refused by the other station',
           'proposal-error': 'the other station could not read the offer',
           'deferred': 'the other station asked for it later'}


def quantity(n, what):
    return f'{n} {what}' + ('' if n == 1 else 's')


#: Their close can be read just before the link counts our last bytes.
COUNT_WAIT_S = 1.


class State(NamedTuple):
    step: str
    text: str
    mid: str = ''
    done: int = 0
    size: int = 0


class MailScreen:
    """`confirmed()` and `in_flight()` give the link's payload bytes the peer has
    acknowledged and those keyed and not yet acknowledged; `ahead()` gives the bytes
    that arrived behind a gap in the acknowledged ones. None of them may lock.
    With `stream=False`, the owner calls `changes` and the client has no display
    callbacks. `offset` is the difference between link and session positions."""

    def __init__(self, client, confirmed, in_flight=lambda: 0, *, ahead=lambda: 0, clock=time.monotonic,
                 stream=True, offset=0, display_confirmed=None):
        self.client, self._confirmed, self._reached = client, display_confirmed or confirmed, 0
        self.meter = MailMeter(client, self._reach)
        self.in_flight, self.ahead, self.clock = in_flight, ahead, clock
        self.keyed = self.sent = self.came = 0
        self._given = self._rate_of = None
        self._rates = deque(maxlen=round(RATE_S / POLL_S))
        self._said, self._said_at = None, 0.
        self._stop = threading.Event()
        self._thread = None
        # A finer display count must not change what the session accepts as delivery.
        client.session.link_confirmed = self._reach if confirmed and not display_confirmed else confirmed
        self._accepted, self._taken = set(), set()
        self._stream, self._offset = stream, offset
        self._last = self._closed_at = None
        if stream:
            client.screen = self

    # -- from the modem's threads ------------------------------------------------

    def queued(self, data):
        """The session gave the link `data`."""
        first, self.sent = self.sent, self.sent + len(data)
        console.defer(self._outgoing, first, data, self.client.traffic)

    def delivered(self, data, incoming=()):
        """The link delivered `data`."""
        first, self.came = self.came, self.came + len(data)
        console.defer(_incoming, first, data, incoming)

    # -- the lines ---------------------------------------------------------------

    def _reach(self):
        """What the peer has confirmed, kept when the link that counted it is gone."""
        if self._confirmed is None:
            return 0
        self._reached = max(self._reached, self._confirmed())
        return max(0, self._reached - self._offset)

    def _read(self):
        p = self.meter.read()
        self.keyed = max(self.keyed, self._reached + self.in_flight() - self._offset)
        return p

    def _outgoing(self, first, data, traffic):
        """The stretch of the stream `data` fills, cut where a message begins or ends."""
        at, end, lines = first, first + len(data), []
        for mid, start, last, *_ in sorted(traffic.outgoing, key=lambda m: m[1]):
            if not (at <= start < last <= end):
                continue
            if start > at:
                lines.append(_text('out', at, data[at - first:start - first]))
            lines.append(f'  mail stream: out {start}+{last - start} message={json.dumps(self.title(mid))}\n')
            at = last
        if at < end:
            lines.append(_text('out', at, data[at - first:]))
        return ''.join(lines)

    def title(self, mid):
        session = self.client.session
        ours = next((m.title for m in getattr(session, '_out', ()) if m.mid == mid), None)
        if ours is not None:
            return one_line(ours) or one_line(mid)
        # The far end names a message as its body begins.
        named = [line[len('receiving ['):-1] for line in list(session.log_lines) if line.startswith('receiving [')]
        order = [m.mid for m in self.client.traffic.incoming if m.received]
        return one_line(named[order.index(mid)] if mid in order and order.index(mid) < len(named) else '') or one_line(mid)

    def sending(self, position):
        for mid, first, last, *_ in self.client.traffic.outgoing:
            if first <= position <= last and first < last:
                return self.title(mid), position - first, last - first

    @property
    def arriving(self):
        for m in reversed(self.client.traffic.incoming):
            if m.received:
                return self.title(m.mid), m.received, m.size

    def _rate(self, key, done, now):
        """Bytes a second for `key` over the last minute, or None until some have gone."""
        if key != self._rate_of:
            self._rate_of = key
            self._rates.clear()
        if self._stream or not self._rates or now - self._rates[-1][0] >= POLL_S:
            self._rates.append((now, done))
        then, had = self._rates[0]
        return (done - had) / (now - then) if done > had and now - then >= 5 else None

    def _moving(self, verb, key, which, done, size, note, now):
        rate = self._rate(key, done, now)
        text = amount(done, size, note, rate, separator='/')
        return State(verb, f'{verb} {which}: {text}', key, done, size)

    def describe(self, now=None):
        """The state of the work in one line."""
        now = self.clock() if now is None else now
        return self._state(self._read(), now).text

    def _state(self, p, now):
        peer = one_line(getattr(self.client.session, 'target', '') or 'the other station')
        if not self.client.linked:
            return State('calling', f'Calling {peer}')
        spans = {m[0]: (m[1], m[2]) for m in self.client.traffic.outgoing}
        ours = [m for m in p.outgoing if m.state not in SETTLED]

        def which(messages, mid):
            place = next(n for n, m in enumerate(messages, 1) if m.mid == mid)
            return f'{place} of {len(messages)} "{self.title(mid)}"'
        for m in ours:
            first, last = spans[m.mid]
            if self._confirmed is not None and last > first and m.confirmed < m.size:
                if self.keyed <= first:
                    ahead = first - p.confirmed
                    text = amount(0, m.size, 'confirmed', separator='/') + ', none keyed yet'
                    if ahead > 0:
                        text += f', {ahead} bytes ahead of it'
                    return State('queued', f'Sending {which(ours, m.mid)}: {text}', m.mid)
                ahead = min(self.ahead(), m.size - m.confirmed)
                note = f'confirmed in order, {ahead} arrived after a gap' if ahead else 'confirmed'
                return self._moving('Sending', m.mid, which(ours, m.mid), m.confirmed, m.size, note, now)
        for m in p.incoming:
            if not m.state and m.received < m.size:
                if not m.received:
                    return State('waiting', f'Waiting for {which(p.incoming, m.mid)}: {m.size} bytes', m.mid)
                return self._moving('Receiving', m.mid, which(p.incoming, m.mid), m.received, m.size, 'received', now)
        self._rate_of = None
        done = [quantity(n, 'message') + f' {what}' for n, what in (
            (sum(m.state == 'delivered' for m in p.outgoing), 'sent'),
            (sum(m.state == 'saved' for m in p.incoming), 'received')) if n]
        tail = f' ({", ".join(done)})' if done else ''
        unconfirmed = [m for m in ours if spans[m.mid][1] > spans[m.mid][0] and m.state != 'delivered']
        if p.done:
            return State('closing', 'Closing' + tail)
        if p.stage == 'awaiting greeting':
            return State('greeting', f'Connected to {peer}: waiting for its greeting'
                         + (f', {p.received} bytes so far' if p.received else ''))
        if p.stage == 'awaiting proposal answer':
            offered = [m for m in ours if m.state == 'offered']
            what = f'Offering {quantity(len(offered), "message")}, {sum(m.size for m in offered)} bytes'
            wait = (f': {p.queued} bytes of the offer to confirm' if self._confirmed is not None and p.queued
                    else f': waiting for {peer} to answer')
            return State('offering', what + wait, offered[0].mid if offered else '')
        if self._confirmed is not None and unconfirmed:
            m = unconfirmed[-1]
            return State('take', f'All {m.size} bytes of {which(ours, m.mid)} confirmed: waiting for {peer} to take it', m.mid)
        return State('idle', f'Waiting for {peer}' + tail)

    def tick(self):
        now = self.clock()
        text = self.describe(now)
        settled = text.split(' bit/s')[0].rsplit(', ', 1)[0]     # less the rate and the time left
        if settled == self._said and now - self._said_at < REFRESH_S or text == self._given:
            return
        stream = sys.stdout
        if isinstance(stream, console.ConsoleStream) and not stream.console.idle:
            return
        self._given, self._said, self._said_at = text, settled, now
        console.defer(str, f'  progress: {text}\n')

    def _results(self, p):
        """What went, what came and what is still to go."""
        lines = []
        spans = {m[0]: (m[1], m[2]) for m in self.client.traffic.outgoing}
        session = self.client.session
        closed = {m.mid for m in session.proposals if m.turn == 'FQ' and session.link_confirmed is None}
        queued = os.environ.get('HFMODEM_OUTBOX_MIDS') if self._stream else None
        originals = {m.mid: m.packed.original_mid for m in session.proposals if m.packed and m.packed.original_mid}
        for m in p.outgoing:
            name, (first, last) = f'"{self.title(m.mid)}" ({one_line(m.mid)})', spans[m.mid]
            if m.state == 'delivered':
                lines.append(f'sent {name}, {m.size} bytes')
            elif m.state in SETTLED:
                lines.append(f'not sent {name}: {SETTLED[m.state]}')
            else:
                why = ('it was not offered' if m.state == 'waiting' else
                       "the other station's answer to the offer could not be read"
                       if last == first and (m.answer or self.client.session.unreadable_fs) else
                       'the offer drew no answer' if last == first else
                       f'accepted, and {one_line(session.target or "the other station")} ended the exchange '
                       'without confirming it' if m.mid in closed else
                       'accepted, but the other station did not confirm the message' if self._confirmed is None else
                       f'accepted, and none of its {m.size} bytes were keyed' if self.keyed <= first else
                       f'accepted, {m.confirmed} of {m.size} bytes confirmed' if m.confirmed < m.size else
                       f'all {m.size} bytes confirmed, and the link ended before the other station took it')
                original = originals.get(m.mid, m.mid)
                status = 'stays in the outbox' if queued is None or original in queued.split() else 'not delivered'
                lines.append(f'{status} {name}: {why}')
        for m in p.incoming:
            name = f'"{self.title(m.mid)}" ({one_line(m.mid)})'
            if m.state == 'saved':
                lines.append(f'received {name}, {m.size} bytes')
            else:
                why = ('it was damaged on the way' if m.state == 'damaged' else
                       'it could not be saved' if m.state == 'unsaved' else
                       'this station would not keep it' if m.state == 'refused' else
                       'it was still being saved' if m.state == 'saving' else
                       'the link ended before its last bytes' if m.received >= m.size else
                       f'{m.received} of {m.size} bytes came')
                lines.append(f'not received {name}: {why}')
        return lines or ['no message went or came']

    def result(self):
        self.client.wait_saved()
        return [f'  result: {line}\n' for line in self._results(self._read())]

    def counting(self):
        """Whether the link may still confirm the rest of a message they closed after."""
        session = self.client.session
        session.confirm()
        if session.link_confirmed is None or not any(m.turn == 'FQ' and not m.confirmed for m in session.proposals):
            return False
        now = self.clock()
        self._closed_at = now if self._closed_at is None else self._closed_at
        return now - self._closed_at < COUNT_WAIT_S

    def changes(self, *, ending=False):
        """Lines for a listener that cannot overwrite its last line."""
        if ending:
            self.client.session.wait_saved()    # the contact ends only once the message is on disk
            self.client.wait_saved()
        p = self._read()
        peer = one_line(self.client.session.target)
        for m in p.outgoing:
            if m.state not in ('sent', 'held', 'delivered'):
                continue
            if m.mid not in self._accepted:
                self._accepted.add(m.mid)
                yield f'{peer} accepted "{self.title(m.mid)}" ({one_line(m.mid)})'
            if m.state == 'delivered' and m.mid not in self._taken:
                self._taken.add(m.mid)
                yield f'{peer} confirms "{self.title(m.mid)}" ({one_line(m.mid)})'
        if ending:
            count, what = self.client.traffic.queued_total + self._offset, 'sent'
            if not p.done or self.client.session.failure:
                if self._confirmed is None:
                    what = 'queued'
                else:
                    count = self._reached
            yield f'{count} bytes {what}, {p.received} received'
            yield from self._results(p)
            return
        if p.done:
            return
        now = self.clock()
        state = self._state(p, now)
        if state.step in ('idle', 'queued'):
            return
        last = self._last
        if last and (state.step, state.mid) == (last.step, last.mid):
            moved = state.done - last.done
            if moved <= 0 or (4 * moved < state.size and now - self._said_at < 60):
                return
        self._last, self._said_at = state, now
        yield state.text

    # -- its thread --------------------------------------------------------------

    def _run(self):
        with _apart():
            self.tick()
            while not self._stop.wait(POLL_S):
                self.tick()

    def start(self):
        self._thread = threading.Thread(target=self._run, name='mail-screen', daemon=True)
        self._thread.start()
        return self

    def finish(self):
        """The contact is over: say what came of it."""
        self._stop.set()
        self._thread.join(1.)
        with _apart():
            for line in self.result():
                console.defer(str, line)


@contextmanager
def _apart():
    """Whatever is wrong with the display, the contact goes on."""
    try:
        yield
    except Exception as error:      # noqa: BLE001
        print(f'  progress display stopped: {type(error).__name__}: {error}', flush=True)


def _text(way, first, data):
    return f'  mail stream: {way} {first}+{len(data)} hex={data.hex()}\n'


def _incoming(first, data, incoming=()):
    parts = _text('in', first, data)
    for message in reversed(incoming):
        if message.received:
            return f'  mail received: {first + len(data)} {message.received} of {message.size} bytes\n' + parts
    return parts
