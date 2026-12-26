# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private, device-free Aether HF staged-sample pipe."""
from math import inf
from random import Random

from hfmodem.core.staged_pipe import RATE, SessionPipe, at, elapsed, mode_table, run
from . import draft, fec, link, transmit
from .receiver import Receiver
from .session import FRAMES, Peer, Session, _control_s


class HeldSession(Session):
    def _begin(self, now):
        super()._begin(now)
        for rung, (kind, _) in enumerate(self.rate.ladder):
            if kind.name == self.held:
                self.rate.choice = lambda: rung
                self.outbox._thrifty = lambda choice, room: choice
                break


class PipeOwner(SessionPipe):
    compression = 'yes'
    modes = {w: mode_table((kind.name for kind, _ in ladder),
                           (draft.CALLING[w].name, draft.TONE_KINDS[1].name,
                            draft.TONE_KINDS[0].name, draft.AIRS[w].control.name))
             for w, ladder in draft.LADDERS.items()}

    @staticmethod
    def window_bytes(width, name):
        session = HeldSession(width=width, compress=False)
        session.held = name
        session.peer = Peer('', '', 0, width)
        session._begin(0)
        session.outbox.write(bytes(65536))
        session.outbox.compose(0, FRAMES, session.longest_s - _control_s(False))
        return 65536-session.outbox.waiting

    def open_session(self, width, compression):
        link.packed(self.call)
        self.airs = tuple(w for w in draft.AIRS if w <= width)
        for w in self.airs:
            data = (kind for kind, _ in draft.LADDERS[w])
            for kind in (draft.TONE_KINDS[0], draft.AIRS[w].control, draft.CALLING[w], *data):
                fec.code(kind.graph, kind.lift)
                fec.interleaver(kind.coded)
        factory = HeldSession if self.hold_mode else Session
        session = factory(width=width, lead_s=0., compress=compression != 'OFF', rng=Random(0))
        if self.hold_mode:
            session.held = self.hold_mode
        session.calls = (self.call,)
        session.listening = True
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
        s = self.session
        if not s.connected:
            return 0, 0, 0, 0
        box = s.outbox
        # Outbox.queued retires cuts. FLOW must only read the last queue report.
        queued = s._told_queue
        pending, stored = box.waiting, 0
        if s.peer.compression:
            sent = box._written-len(box._ready)
            pending = len(box._plain)+sum(n for end, n in box._cuts if end > sent)
            stored = len(box._ready)+sum(len(b.body) for b in box.blocks.values())
        return pending, queued-pending, 65536-queued, stored

    def collect(self):
        s = self.session
        while s.events:
            kind, *args = s.events.popleft()
            if kind == 'connected':
                peer, leads = args
                calls = (peer.mine, peer.call) if leads else (peer.call, peer.mine)
                self.notify('connected', *calls, str(peer.width))
            elif kind == 'calling':
                self.notify('pending')
            elif kind == 'withdrawn':
                self.notify('pending', cancel=True)
            elif kind in ('disconnected', 'failed'):
                if kind == 'disconnected':
                    self.notify('over', args[0].startswith('disconnected'), s.lost)
                self.notify('disconnected')
            elif kind == 'heard':
                said, snr = args
                if said.kind == 'BEACON':
                    self.notify('cqframe', said.fields['call'], str(said.fields.get('bandwidth') or 500), snr)
            else:
                name = {'data': 'data_received', 'queued': 'buffer', 'idle': 'peer_idle'}.get(kind, kind)
                self.notify(name, *args)
        return super().collect()

    def deadline(self):
        s = self.session
        expiry = inf
        if s.state == s.ANSWERED:
            expiry = elapsed(s._last_try, draft.LINK_TIMER_S, strict=True)
        elif s.connected:
            expiry = elapsed(s._alive, max(draft.LINK_TIMER_S, 4*s._exchange_s), strict=True)
        if s._plan:
            return min(expiry, at(s._plan.at))
        if s.state == s.CALLING:
            return at(s._next)
        if not s.connected:
            return expiry
        if s.leads:
            slot = s._slot
            due = s._next
            if slot:
                due = (slot.closes+draft.DECODE_S+draft.GUARD_S if slot.ends is None
                       else slot.ends+s._breath())
                if s._hold and not s._wrote:
                    due = max(due, s._hold)
            return min(expiry, at(due))
        if not s._anchor:
            return expiry
        grant = s._grant
        due = s._slot_after(s._anchor[0], grant['level'] if grant else 0, s.peer.turnaround_s)
        if grant and grant['flag'] and s.outbox.empty and not s._leaving:
            closes = due+draft.SLACK_S+draft.WINDOW_S[grant['floor_header']]*(1+min(1, grant['n']))
            return min(expiry, elapsed(closes, 0, strict=True))
        return min(expiry, at(due))

    def due(self):
        turn = self.session.due(self.now)
        if turn:
            self.turn = turn
            self.duration = transmit.seconds(turn.frames)
            return transmit.audio(turn.frames, RATE)

    def frames(self):
        for frame in self.turn.frames:
            name = frame.kind.name
            yield name if link.read(frame).kind == 'DATA' else 'control:'+name, frame.kind.payload

    def sent(self):
        self.session.sent(self.now-self.duration, self.now)

    def reset_rx(self, start):
        if start:
            self.receiver = self.receiver.resumed(round((start-self.origin)*draft.RATE/RATE))
        else:
            self.receiver = Receiver(RATE, airs=self.airs)
        self.origin = start

    def hear(self, samples, end):
        for frame in self.receiver.feed(samples):
            self.session.heard(frame, self.origin/RATE+frame.start/draft.RATE)


def main(argv=None, *, owner_factory=PipeOwner):
    return run(argv, owner_factory, draft.LADDERS, __doc__, catalog=PipeOwner)


if __name__ == '__main__':
    raise SystemExit(main())
