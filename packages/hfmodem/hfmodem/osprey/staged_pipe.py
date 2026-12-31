# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private, device-free Mercury staged-sample pipe."""
from random import Random

import numpy as np

from hfmodem.core.resample import FirDecimator, for_card
from hfmodem.core.staged_pipe import RATE as CARD, SessionPipe, at, elapsed, mode_table, run
from .blocks import field_tables
from .frames import encode_call
from .link import Session
from .profile import CONTROL, FAST_CONTROL, LADDERS, MODES, NARROW, RATE, WIDE
from .receiver import detect_pattern
from .sequences import patterns


class HeldSession(Session):
    def next_call(self):
        # A narrow call replaces the first rung even on a wide ladder.
        if self.width > 500 and self.held == NARROW:
            self.tries += 1
            return self.short(NARROW, self.request)
        burst = super().next_call()
        if self.held == WIDE and burst.name == NARROW:
            return self.short(WIDE, self.request)
        return burst

    def choose_rung(self, desired, now):
        if self.held in self.ladder:
            return self.ladder.index(self.held)
        return super().choose_rung(desired, now)

    def data_rung(self, reply_count):
        if self.held in self.ladder:
            return self.ladder.index(self.held)
        return super().data_rung(reply_count)

    def linked_burst(self):
        if self.held in self.ladder:
            self.grant = self.want = self.ladder.index(self.held)
        return super().linked_burst()


class PipeOwner(SessionPipe):
    compression = 'none'
    modes = {w: mode_table((*ladder, NARROW), (CONTROL, NARROW, WIDE) + ((FAST_CONTROL,) if w > 500 else ()))
             for w, ladder in LADDERS.items()}
    rx_block = round(.23*CARD)

    @staticmethod
    def window_bytes(width, name):
        # Only a held narrow call on a wide ladder sets up at the lowest rung.
        session = Session(width=width)
        session.available = set(MODES)
        session.source, session.target, session.session, session.tones = '', '', 0, False
        call = NARROW if width > 500 and name == NARROW else CONTROL
        rung = 0 if call == NARROW else session.speed(float('inf'), width)
        session.setup(width, call, 0, rung, 0, False, False)
        session.tx.queue.extend(bytes(65536))
        session.tx.round(MODES[name], 1)
        return 65536-len(session.tx.queue)

    def open_session(self, width, compression):
        encode_call(self.call)
        factory = HeldSession if self.hold_mode else Session
        session = factory(width=width, calls=(self.call,), randbelow=Random(0).randrange)
        if self.hold_mode:
            session.held = self.hold_mode
        session.listening = True
        session.prepare()
        session.waves[CONTROL].tables.get('T5')
        field_tables()
        return session

    def connect(self):
        self.session.dial(self.call, self.remote, self.now)

    def send(self, data):
        self.session.tx.queue.extend(data)
        self.notify('buffer', self.session.pending)

    def disconnect(self):
        self.session.close()

    def abort(self):
        self.session.finish()

    def flow(self):
        s = self.session
        pending = len(s.tx.queue) if s.tx else 0
        free = 65536-s.pending if s.state == 'linked' and not s.closing else 0
        return pending, s.pending-pending, free, 0

    def collect(self):
        while self.session.events:
            self.notify(*self.session.events.popleft())
        return super().collect()

    def deadline(self):
        s = self.session
        due = at(s.when)
        if s.waiting_for is not None:
            due = min(due, at(s.waiting_for))
        if s.state in ('calling', 'answering', 'linked'):
            quiet = 300 if s.state == 'calling' else 120 if s.closing else 240
            due = min(due, elapsed(s.last, quiet))
        if s.recent:
            due = min(due, elapsed(s.recent[0], 0, strict=True))
        if s.expired:
            due = min(due, elapsed(s.expired, 0, strict=True))
        return due

    def due(self):
        s = self.session
        if s.recent and self.now > s.recent[0]:
            s.recent = None
        if s.expired and self.now > s.expired:
            s.expired = None
        self.burst = s.due(self.now)
        if self.burst:
            return for_card(self.burst.render(s.waves), RATE)

    def frames(self):
        b = self.burst
        if b.control:
            yield 'control:'+b.control.name, MODES[b.control.name].payload * len(b.control.payloads)
        data = b.seed and b.name not in (CONTROL, FAST_CONTROL) and b.payloads[0][0] != 7
        yield b.name if data else 'control:'+b.name, MODES[b.name].payload * len(b.payloads)

    def sent(self):
        if self.session.active:
            self.session.sent(self.burst, self.now)

    def reset_rx(self, start):
        self.decimator = FirDecimator(CARD, RATE)
        self.audio = np.empty(0)

    def hear(self, samples, end):
        s = self.session
        self.audio = np.concatenate((self.audio, self.decimator.push(samples)))[-28*RATE:]
        now = end/CARD
        if not np.any(self.audio[-RATE:]):
            return
        if s.opened <= now <= s.closes+.4 and s.seed:
            length = MODES[s.pattern_mode].carriers
            window = self.audio[-20*length-2400:]
            hit = detect_pattern(window, length, patterns(s.seed, s.waves[CONTROL].tables))
            if hit:
                s.pattern(now-(len(window)-hit[0])/RATE, hit[1])
        for name in s.targets():
            n = MODES[name].samples
            if len(self.audio) < n-60:
                continue
            window = self.audio[-n-3200:]
            seed = s.recent[1] if s.recent and not s.active else s.seed
            result = s.waves[name].receive(window, seed)
            if result:
                left = len(window)-result.end
                s.heard(name, result, now-left/RATE+.2, now)
                self.audio = self.audio[-max(1, left):]
                break


def main(argv=None, *, owner_factory=PipeOwner):
    return run(argv, owner_factory, LADDERS, __doc__, catalog=PipeOwner)


if __name__ == '__main__':
    raise SystemExit(main())
