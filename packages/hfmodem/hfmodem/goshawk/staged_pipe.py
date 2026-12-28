# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private, device-free Data2G staged-sample pipe."""
from math import inf
from random import Random

import numpy as np

from hfmodem.core.resample import FirDecimator, for_card
from hfmodem.core.staged_pipe import RATE, SessionPipe, at, elapsed, mode_table, run
from .codec import code
from .framing import candidates
from .messages import pack
from .modes import CONTROL, MODES, WIDTHS
from .session import Session
from .station_runtime import Receiver, modulate
from .transfer import Transfer, supported
from .wave import FRONT


def mode_name(mode):
    return 'CONTROL' if mode == CONTROL else f'rec-{mode.rec}'


def contact_modes(limit):
    data = [mode_name(m) for m in MODES.values() if supported(m.rec, limit, inf)]
    # A wide caller and its answer can precede agreement on 500 Hz.
    return mode_table(data, (*data, mode_name(MODES[9]), mode_name(CONTROL)))


class HeldSession(Session):
    def _open(self, *args):
        super()._open(*args)
        link = self.link
        if not supported(self.held, link.limit, self.longest):
            return
        # A poll can override the peer's request just before the burst is built.
        burst = link.burst

        def held_burst(*args, **kwargs):
            link.speed = self.held
            return burst(*args, **kwargs)

        link.burst = held_burst
        link._data_mode = lambda ctl, limit: self.held


class PipeOwner(SessionPipe):
    compression = 'yes'
    modes = {w: contact_modes(limit) for limit, w in enumerate(WIDTHS)}

    @staticmethod
    def window_bytes(width, name):
        link = Transfer(0, 0, WIDTHS.index(width), inf)
        link.speed = int(name.removeprefix('rec-'))
        link.duration = link.size
        link.write(bytes(65536))
        # Start just past a length byte to fit the most host bytes.
        link.confirmed.feed(link.queue[:1])
        del link.queue[:1]
        # Once acknowledged, the answer field leaves its room in the control word to data.
        link.answer_sent = link.acted
        link.burst()
        return link.pending_payload()[0]

    def open_session(self, width, compression):
        pack(self.call)
        for mode in (*MODES.values(), CONTROL):
            code(mode)
        for band in (*FRONT, 'tone'):
            candidates(band)
        session = HeldSession(inf, self.notice) if self.hold_mode else Session(inf, self.notice)
        if self.hold_mode:
            session.held = int(self.hold_mode.removeprefix('rec-'))
        session.random = Random(0)
        session.abilities = Receiver.abilities
        session.calls = [self.call]
        session.limit = WIDTHS.index(width)
        session.compress = compression != 'OFF'
        self.ending = None
        session.listen = True
        return session

    def notice(self, name, *args):
        # Keep the contact through the last identification, as the station does.
        if name == 'over' and args[0]:
            self.ending = args
        elif name != 'disconnected' or self.ending is None:
            self.notify(name, *args)

    def connect(self):
        self.session.connect(self.call, self.remote, self.now)

    def send(self, data):
        self.session.write(data, self.now)

    def disconnect(self):
        self.session.disconnect(self.now)

    def abort(self):
        self.session.abort()
        if self.ending:
            self.ending = False, self.ending[1]
            if not self.transmissions:
                self.report_end()

    def report_end(self):
        self.notify('over', *self.ending)
        self.notify('disconnected')
        self.ending = None

    def flow(self):
        s = self.session
        link = s.link
        if not link:
            return 0, 0, 0, 0
        arq, _ = link.pending_payload()
        stored = len(link.queue)+sum(len(piece.payload) for piece in link.pending.values())
        return s.waiting-arq, arq, 0 if s.closing else 65536-s.waiting, stored

    def deadline(self):
        s = self.session
        if self.receiver.start:
            return inf
        if s.pending and s.action not in ('response', 'final', 'id'):
            return self.sample
        due = at(s.due)
        if s.link:
            due = min(due, elapsed(s.last_rx, 90), at(s.expiry))
            if not s.closing:
                due = min(due, elapsed(s.activity, 300))
        return due

    def due(self):
        bursts = self.session.tick(self.now)
        if bursts:
            self.bursts = bursts
            return for_card(np.concatenate([modulate(b) for b in bursts]), 8000)

    def frames(self):
        for b in self.bursts:
            mode, count = b.mode, len(b.blocks)
            if mode.frames:
                # The control word counts distinct blocks before any second copies.
                head = b.blocks[0].payload[0]
                controls = (1+(head >> 4 & 3)) * (2 if head >> 6 == 3 else 1)
                size = count*mode.size
            else:
                controls = 1
                size = (1+b.double)*CONTROL.size + (count-1)*mode.size
            name = mode_name(mode)
            yield name if count > controls else 'control:'+name, size

    def sent(self):
        s = self.session
        if s.active:
            s.due += max(0, self.now-s.last_tx)
            s.last_tx = self.now
        elif self.ending:
            self.report_end()

    def reset_rx(self, start):
        self.decimator = FirDecimator(RATE)
        self.receiver = Receiver()

    def hear(self, samples, end):
        for rx in self.receiver.feed(self.decimator.push(samples), connected=self.session.link is not None):
            if self.session.hear(rx, end/RATE):
                self.notify('snr', rx.snr)
        if self.receiver.start:
            self.session.tick(self.now, arriving=True)


def main(argv=None, *, owner_factory=PipeOwner):
    return run(argv, owner_factory, WIDTHS, __doc__, catalog=PipeOwner)


if __name__ == '__main__':
    raise SystemExit(main())
