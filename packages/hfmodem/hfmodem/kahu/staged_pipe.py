# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private, device-free Ion HF staged-sample pipe."""
from math import inf
from random import Random

from hfmodem.core.staged_pipe import RATE, SessionPipe, at, run

from . import draft, link, transmit
from .receiver import Receiver
from .session import FLOOR_S, IDLE_CHECK_S, LOSS_S, MAX_FRAMES, Session


def _mode(level):
    one = draft.LEVELS[level]
    return f'{one.waveform}-{one.modulation}-{one.rate}'


class HeldSession(Session):
    def _compose_data(self):
        self.level = self.held_level
        return super()._compose_data()


class PipeOwner(SessionPipe):
    compression = 'none'
    modes = {2450: {
        **{_mode(level): 'data' for level in range(len(draft.LEVELS))},
        **{f'control:{_mode(level)}': 'control' for level in range(len(draft.LEVELS))},
    }}

    @staticmethod
    def window_bytes(width, name):
        if width != 2450:
            raise ValueError('Ion HF links are 2450 Hz wide')
        level = next(level for level in range(len(draft.LEVELS)) if _mode(level) == name)
        frame = draft.LEVELS[level]
        return min(MAX_FRAMES, max(1, int(35 / frame.seconds))) * frame.payload_bytes

    def open_session(self, width, compression):
        if width != 2450:
            raise ValueError('Ion HF links are 2450 Hz wide')
        if compression != 'OFF':
            raise ValueError('Ion HF offers no compression')
        factory = HeldSession if self.hold_mode else Session
        session = factory(calls=(self.call,), listening=True, rng=Random(0))
        if self.hold_mode:
            session.held_level = next(
                level for level in range(len(draft.LEVELS)) if _mode(level) == self.hold_mode)
        return session

    def connect(self):
        self.session.call(self.call, self.remote)

    def send(self, data):
        self.session.write(data)

    def disconnect(self):
        self.session.disconnect()

    def abort(self):
        self.session.abort()

    def flow(self):
        session = self.session
        pending = len(session._queue)
        arq = sum(len(one.body) for one in session._outstanding)
        return pending, arq, 65536 - session.queued, 0

    def collect(self):
        session = self.session
        while session.events:
            kind, *args = session.events.popleft()
            if kind == 'connected':
                peer, leads = args
                calls = (peer.mine, peer.call) if leads else (peer.call, peer.mine)
                self.notify('connected', *calls, '2450')
            elif kind == 'calling':
                self.notify('pending')
            elif kind == 'withdrawn':
                self.notify('pending', cancel=True)
            elif kind in ('disconnected', 'failed'):
                if kind == 'disconnected':
                    self.notify('over', args[0].startswith('disconnected'), session.lost)
                self.notify('disconnected')
            else:
                name = {'data': 'data_received', 'queued': 'buffer', 'idle': 'peer_idle'}.get(kind, kind)
                self.notify(name, *args)
        return super().collect()

    def deadline(self):
        session = self.session
        if not session.active:
            return at(max(self.now, session._busy_until, session._plan.at)) if session._plan is not None else inf
        candidates = []
        if session._plan is not None:
            candidates.append(session._plan.at)
        elif session.state == session.CALLING:
            candidates.append(session._next)
        if session.connected:
            if session._awaiting == 'turn':
                candidates.append(session._next)
            elif session._owns and (session.queued or session._want_close or session._awaiting
                                  or session._turn_asked is not None
                                  or session.leads and session._last_progress == session._last_alive):
                candidates.append(session._next)
            elif session._owns:
                candidates.append(session._last_sent + IDLE_CHECK_S)
            elif not session._owns and (session.queued or session._want_close):
                candidates.append(max(session._request_after, session._unsolicited + 10))
            candidates.append(session._last_progress + (FLOOR_S if session.level else LOSS_S))
        return at(max(self.now, session._busy_until, min(candidates))) if candidates else inf

    def due(self):
        turn = self.session.due(self.now)
        if turn is None:
            return None
        self.turn = turn
        return transmit.wave(turn.burst, self.session.peer_slice)

    def frames(self):
        burst = self.turn.burst
        if burst.extra is not None:
            yield f'control:{_mode(burst.level)}', 0
            return
        if burst.control is not None:
            yield f'control:{_mode(burst.level)}', len(burst.control)
            return
        for raw in burst.frames:
            try:
                frame = link.read(raw)
            except ValueError:
                frame = None
            yield (_mode(burst.level) if frame is not None and frame.kind == link.DATA
                   else f'control:{_mode(burst.level)}'), len(raw)

    def sent(self):
        self.session.sent(self.turn.at, self.now)

    def reset_rx(self, start):
        self.receiver = Receiver()
        self.origin = start

    def hear(self, samples, end):
        for heard in self.receiver.feed(samples):
            self.session.heard(heard, self.origin / RATE)


def main(argv=None, *, owner_factory=PipeOwner):
    return run(argv, owner_factory, (2450,), __doc__, catalog=PipeOwner)


if __name__ == '__main__':
    raise SystemExit(main())
