# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How long a mail call waits for a silent peer, and how long it may last."""
import argparse
import time

from .progress import Traffic

#: Ten minutes with nothing from the peer, as on a PACTOR channel. The modem's own
#: rules for a lost peer end a link within a minute or two; this stands behind
#: them, and is long enough for a deep fade on the slowest levels to clear.
MAIL_LIMIT_S = 600
#: Seven minutes of answers from a peer while no byte crosses either way and the
#: exchange stays at one stage. A gap between two answers counts for a minute at
#: most, so a fade that clears leaves the peer time to resume.
MAIL_STALL_S = 420
ANSWER_GAP_S = 60
#: The longest one mail call may take. Whatever bounds a call from outside allows this much
#: and the connect and close around it. At the 40 bit/s of the slowest levels an
#: hour carries about 18 kB.
MAIL_CAP_S = 3600

HELP = ('end the call after this many seconds with nothing heard from the other station '
        '(default %(default)s). Every frame it sends restarts the count, a request to repeat '
        f'included; a call it keeps answering may last {MAIL_CAP_S // 60} minutes, or '
        f'{MAIL_STALL_S // 60} while no mail moves')

FATES = {'delivered': '{peer} has it, but the exchange did not finish',
         'offered': '{peer} had not answered the offer',
         'waiting': 'it was not offered',
         'deferred': '{peer} asked for it later',
         'proposal-error': '{peer} could not read the offer'}


def seconds(text: str) -> float:
    """A `--mail-timeout` from the command line."""
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f'{text} is not a time to wait: give more than 0 seconds')
    return int(value) if value.is_integer() else value


class MailLimit:
    """The clock over one exchange. It restarts at every sign of life from the
    peer: bytes that cross the link, and any frame `heard()` counts, such as the
    answer to a query or a NAK. A peer that only answers, while nothing else changes,
    has `MAIL_STALL_S`. `heard()` returns a value that changes with each frame, and
    must not take the modem's lock.
    """

    def __init__(self, meter, seconds, *, heard=lambda: 0, clock=time.monotonic):
        self.meter, self.seconds, self.heard, self.clock = meter, seconds, heard, clock
        self.started = self.moved_at = self.alive_at = clock()
        self._answering = 0.
        self._mark = self._where()

    def _where(self):
        client = self.meter.client
        return (getattr(client, 'delivered', 0), getattr(client, 'traffic', Traffic()).stage,
                self.meter.confirmed(), self.heard())

    def left(self) -> float:
        """Seconds until the call is ended; zero or less when it is time."""
        now, mark = self.clock(), self._where()
        if mark != self._mark:
            if mark[:-1] != self._mark[:-1]:
                self.moved_at, self._answering = now, 0.
            else:
                self._answering += min(now - self.alive_at, ANSWER_GAP_S)
            self._mark, self.alive_at = mark, now
        if self._stalled:
            return 0
        return min(self.alive_at + self.seconds, self.started + MAIL_CAP_S) - now

    def restart(self):
        """Count from now: the link has just come up."""
        self.moved_at = self.alive_at = self.clock()
        self._answering = 0.

    @property
    def _stalled(self) -> bool:
        return self._answering >= MAIL_STALL_S

    @property
    def peer(self) -> str:
        return self.meter.client.session.target or 'the peer'

    @property
    def reason(self) -> str:
        if self.clock() - self.started >= MAIL_CAP_S:
            return f'the {MAIL_CAP_S // 60}-minute limit of one mail call was reached'
        if self._stalled:
            return (f'{self.peer} answers, but no mail has moved for '
                    f'{(self.clock() - self.moved_at) / 60:.0f} minutes')
        return f'nothing heard from {self.peer} for {self.seconds:.0f} s'

    def report(self, ended: str = '') -> str:
        """Why the call ends, what was under way, and what that leaves in the outbox.
        `ended` is the reason when the link is already down."""
        peer = self.peer
        now = self.meter.read()
        receiving = next((r for r in now.incoming if r.received < r.size), None)
        complete = now.done and not self.meter.client.session.failure
        if complete:
            doing = f'every message is through; {peer} has not acknowledged our goodbye'
        elif receiving:
            doing = f'receiving {receiving.mid}, {receiving.received} of {receiving.size} bytes here'
        elif now.queued:
            doing = f'sending, {now.queued} bytes not yet acknowledged by {peer}'
        else:
            doing = f'waiting for {peer}, stage {now.stage}'
        lines = [f'mail: {ended} ({doing})' if ended else
                 f'mail: {self.reason} — closing the link ({doing})']
        for m in () if complete else now.outgoing:
            if m.state in ('sent', 'held'):
                fate = f'{peer} had accepted it (FS {m.answer}) and {m.confirmed} of {m.size} bytes were acknowledged'
            elif fate := FATES.get(m.state):
                fate = fate.format(peer=peer)
            else:
                continue
            lines.append(f'mail: {m.mid} stays in the outbox: {fate}')
        return '\n'.join(lines)
