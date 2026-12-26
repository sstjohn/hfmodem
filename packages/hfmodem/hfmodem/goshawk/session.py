# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Sample-clocked calling, turn ownership and closing."""
from dataclasses import replace
from math import inf
from random import SystemRandom

from .codec import code
from .dictionary import load
from .messages import CALL_MASK, Call, announcement, message, pack, read_control, unpack
from .modes import MODES, WIDTHS, points
from .transfer import Transfer, burst_target, recommend, supported
from .framing import address


class Session:
    def __init__(self, longest=30, notify=lambda *args: None, admit=lambda: True):
        load()
        # Compute points and seeded interleavers before either station can call.
        for mode in MODES.values():
            if isinstance(mode.alphabet, str):
                points(mode.alphabet)
                code(mode)
        self.longest = longest
        self.notify, self.admit = notify, admit
        self.random = SystemRandom()
        self.calls = []
        self.limit = 0
        self.listen = self.chat = self.compress = False
        self.attended = False
        self.automatic_id = True
        self.link = self.call = self.closed = None
        self.closing = False
        self.action, self.due = '', inf
        self.turn = 10
        self.silence = self.wakes = 0
        self.last_rx = self.last_tx = self.activity = 0.
        self.pending = ()
        self.expiry = inf

    @property
    def active(self):
        return bool(self.call or self.link or self.pending or self.action == 'id')

    @property
    def waiting(self):
        return self.link.waiting if self.link else 0

    def _schedule(self, action='', at=inf):
        self.action, self.due = action, at

    def _end(self, orderly=False):
        if self.call or self.link:
            self.notify('over', orderly, self.waiting)
            self.notify('disconnected')
        self._schedule()
        self.call = self.link = None
        self.closing = False
        self.pending = ()
        self.expiry = inf

    def abort(self):
        self._end()
        self.closed = None

    def connect(self, caller, called, now, nonce=None):
        if self.active:
            raise ValueError('Data2G is busy')
        call = Call(caller.upper(), called.upper(), self.random.randrange(65536) if nonce is None else nonce,
                    self.limit, self.turn)
        pack(call.caller)
        pack(call.called)
        if not self.admit():
            raise ValueError('Station is busy')
        self.call = call
        self.tries = 0
        self._schedule('call', now)

    def _recommend(self, snr, *, failure=False, success=False):
        link = self.link
        if failure:
            self.margin = min(12., self.margin+4.)
        elif success:
            self.margin = max(0., self.margin-1.)
        self.level += .5*(snr-self.level)
        effective = self.level-self.margin
        link.wanted = recommend(effective, link.limit, self.longest)
        if self.tones_only:
            link.wanted = 7 if link.limit == 2 and effective > -3 else 3
        link.want_double = link.wanted in (9, 10) and effective < -4

    def _open(self, call, direction, limit, turn, now, rx, demands):
        self.call = call
        self.link = link = Transfer(call.key, direction, limit, self.longest)
        link.chat, link.compress = self.chat, self.compress
        self.poll_answer = self.polling = self.answered_poll = None
        self.tones_only = demands & 1
        self.level, self.margin = rx.snr, 0.
        self._recommend(rx.snr)
        rec = rx.header.mode.rec
        if not rx.header.mode.frames:
            link.answer = link.quiet = rec
            if supported(rec, limit, self.longest):
                link.speed = rec
        if rx.snr < 1:
            link.speed = link.wanted
            link.double = link.want_double
            if supported(30, limit, self.longest):
                link.answer = link.quiet = 30
        if self.tones_only:
            link.answer = 3
        self.peer_turn = turn/10
        self.last_rx = self.activity = now
        self.next_id = now+510
        self.peer_id_until = now
        self.closing = False
        self.silence = self.wakes = self.discs = 0
        self.expiry = inf
        self._schedule()
        self.notify('connected', call.caller, call.called, str(WIDTHS[limit]))

    def _first(self):
        return MODES[9 if self.link.limit else 31]

    def _id(self):
        own = self.call.called if self.link.direction else self.call.caller
        return replace(announcement(self._first(), own, self.link.key), id_call=own)

    def write(self, data, now):
        if not self.link or self.closing:
            raise ValueError('No writable Data2G connection')
        self.link.write(data)
        self.activity = now
        self._wake(now)
        self.notify('buffer', self.waiting)

    def _wake(self, now):
        now = max(now, self.peer_id_until)
        if self.action == 'idle':
            self._schedule('send', now)
        elif self.link.direction and not self.action and not self.wakes:
            self._schedule('wake', max(now, self.last_tx+self.peer_turn+3.5+self.random.random()))

    def disconnect(self, now):
        if not self.link:
            self._end()
            return
        self.closing = True
        self._wake(now)

    def _respond(self, now, *bursts):
        self.pending = bursts
        self._schedule('response', now+.12)

    def _incoming(self, rx, now):
        h, m = rx.header, rx.header.mode
        data, check, _ = rx.read(0, payload_bytes=20)
        if check != CALL_MASK % (1 << (m.check if m.frames else 24)):
            return False
        try:
            call = Call.parse(data)
        except ValueError:
            return False
        if call.called not in self.calls or h.call != address(call.called, 3 if not m.frames else 5 if m.band == 500 else 6):
            return False
        reason = detail = 0
        if call.version != 1:
            reason, detail = 1, 17
        elif call.demands & ~1:
            reason, detail = 5, call.demands & ~1
        elif self.call and (self.call.caller != call.caller or not self.link or not self.link.direction):
            reason = 3
        elif not self.listen and not self.link:
            return False
        if not self.admit():
            return False
        reply = call.answer(m, self.limit, self.turn, reason, detail)
        if reason:
            self.pending = (reply,)
            return True
        if self.call != call:
            if self.link:
                self._end()
            self.notify('pending')
            self._open(call, 1, min(self.limit, call.limit), call.turn, now, rx, call.demands)
        self._respond(now, reply)
        return True

    def _public(self, ctl, now, rx):
        ext = ctl.ext
        if 13 in ext or 16 in ext:
            data = ext.get(13, ext.get(16))
            try:
                call = unpack(int.from_bytes(data[:8], 'big'), 64)
            except ValueError:
                return False
            if 13 in ext and data[8] < 3:
                self.notify('cqframe', call, str(WIDTHS[data[8]]), rx.snr)
            elif self.link and not self.pending and data[8:] == self.link.key.to_bytes(2, 'big'):
                # The peer can send its turn in the same keying as the ID.
                self.peer_id_until = now+3.5
                self.due = max(self.due, self.peer_id_until)
            return True
        value = ext.get(10, b'')
        if not self.call or self.link or value[1:3] != self.call.nonce.to_bytes(2, 'big'):
            return False
        if len(value) == 5 and value[0] == 3:
            self.notify('warning', f'Data2G refused call ({value[3]})')
            self._end()
        elif len(value) == 8 and value[0] == 2 and value[3] <= self.call.limit and value[4] <= 63:
            if value[7] & ~1:
                self._end()
            else:
                self._open(self.call, 0, value[3], value[4], now, rx, value[7])
                self._schedule('send', now+.2)
        else:
            return False
        return True

    def hear(self, rx, now):
        if rx.header.call is not None:
            return self._incoming(rx, now)
        m = rx.header.mode
        link = self.link
        if link:
            got = read_control(rx, link.key, 1-link.direction)
            if got:
                ctl, first = got
                if ctl.kind == 1:
                    value = ctl.ext.get(10)
                    if value == b'\x04':
                        ack = message(m, 10, b'\x05', link.key, link.direction)
                        self.closed = (link.key, link.direction, now+30)
                        self._respond(now, ack)
                        if self.automatic_id:
                            self.pending += (self._id(),)
                        self.action = 'final'
                    elif value == b'\x05' and self.discs:
                        identification = self._id() if self.automatic_id else None
                        self._end(True)
                        if identification is not None:
                            self.pending = (identification,)
                            self._schedule('id', now+2.5)
                    else:
                        return False
                    return True
                self.last_rx = now
                self.peer_id_until = now
                self.silence = self.wakes = 0
                old = self.waiting
                try:
                    data = link.receive(rx, ctl, first)
                except ValueError as error:
                    self.notify('warning', str(error))
                    self._end()
                    return False
                if self.polling is not None and link.acted == link.sent:
                    self.answered_poll = self.polling
                self.polling = None
                if data:
                    self.notify('data_received', data)
                if old != self.waiting:
                    self.notify('buffer', self.waiting)
                if link.progress:
                    self.activity = now
                # A change of mode discards the evidence for outstanding words.
                # Give low-rate parity a second version before backing off.
                has_data = len(rx.soft) > first
                if not link.soft or link.retry_failed or (has_data and m.rec not in (9, 10)):
                    self._recommend(rx.snr, failure=bool(link.soft), success=has_data)
                self.poll_answer = m.rec if ctl.kind == 2 and not m.frames else None
                if (not link.direction and not self.waiting and not self.closing and len(rx.soft) == first
                        and 18 not in ctl.ext and ctl.kind == 0 and not link.repeat and not link.held
                        and not ctl.lost and 2 not in ctl.ext and self.action != 'idle'):
                    self._schedule('idle', now+self.random.uniform(15, 30))
                    self.notify('peer_idle')
                else:
                    self._schedule('send', now+(.25 if 17 in ctl.ext else .12))
                return True
        elif self.closed and now < self.closed[2]:
            key, direction, _ = self.closed
            got = read_control(rx, key, 1-direction)
            if got and got[0].kind == 1 and got[0].ext.get(10) == b'\x04' and self.admit():
                self._respond(now, message(m, 10, b'\x05', key, direction))
                return True
        got = read_control(rx, 0, 0)
        if got and got[0].kind == 1:
            return self._public(got[0], now, rx)
        if link and not got and m.rec == link.wanted and (link.direction or self.action == 'timeout'):
            self._recommend(self.level, failure=True)
        return False

    def _poll(self, available):
        choices = [r for r in (48, 50, 51, 3, 4) if MODES[r].width <= WIDTHS[self.link.limit]
                   and MODES[r].samples(0) <= available*8000]
        if 48 in choices and 3 in choices:
            choices.remove(51)
        if self.polling in choices:
            self.polling = choices[min(choices.index(self.polling)+1, len(choices)-1)]
        elif self.answered_poll in choices:
            self.polling = self.answered_poll
        else:
            self.polling = choices[0] if choices else 52
        return self.polling

    def _reply_wait(self):
        link = self.link
        mode = MODES[link.wanted]
        target = burst_target(mode, link.request_size)
        slow = max(mode.samples(target, double=link.want_double), MODES[link.answer].samples(0))/8000
        return max(2.5, slow+.5)

    def tick(self, now, *, arriving=False):
        """Return all bursts in one keying. Timers use the end of that keying."""
        if arriving:
            if self.action == 'timeout':
                self.due = max(self.due, self.last_tx+self.peer_turn+self._reply_wait())
            return ()
        link = self.link
        if link and (now-self.last_rx >= 90 or now >= self.expiry):
            self._end()
            return ()
        if link and now-self.activity >= 300 and not self.waiting and not self.closing:
            self.disconnect(now)
        if self.pending and (self.action not in ('response', 'final', 'id') or now >= self.due):
            result, self.pending = self.pending, ()
            if self.action == 'final':
                self._end(True)
            elif self.action in ('response','id'):
                self._schedule()
            self.last_tx = now+sum(b.header.samples for b in result)/8000
            return result
        if now < self.due or not self.action:
            return ()
        if self.action == 'call':
            attempts = [9 if self.limit else 31, 3, 3, 3, 1, 1]
            while self.tries < len(attempts):
                m = MODES[attempts[self.tries]]
                self.tries += 1
                if m.samples(0) <= self.longest*8000:
                    burst = self.call.burst(m)
                    self.last_tx = now+burst.header.samples/8000
                    self.due = self.last_tx+self.turn/10+2.5+self.random.uniform(3, 5)
                    return (burst,)
            self._end()
            return ()
        if not link:
            return ()
        identification = self._id() if self.automatic_id and not self.attended and now >= self.next_id else None
        available = self.longest
        if identification is not None:
            available -= identification.header.samples/8000
        if self.closing and not self.waiting:
            if self.discs >= 3:
                self._end()
                return ()
            if not self.discs:
                self.expiry = now+29
            mode = MODES[3] if self.discs and MODES[3].samples(0) <= available*8000 else self._first()
            self.discs += 1
            burst = message(mode, 10, b'\x04', link.key, link.direction)
            action = 'disc'
        elif self.action == 'timeout':
            self.silence += 1
            if self.silence == 1 and link.last.header.samples <= 24000:
                burst = link.last
            else:
                burst = link.burst(self._poll(available), available)
            action = 'timeout'
        elif self.action == 'wake' and self.wakes:
            burst = link.last
            action = 'wake'
        else:
            quiet = link.quiet
            if self.poll_answer is not None:
                link.quiet = self.poll_answer
                if not link.pending:
                    link.speed = link.quiet
                self.poll_answer = None
            burst = link.burst(longest=available)
            link.quiet = quiet
            action = 'timeout' if not link.direction else 'wake' if self.action == 'wake' else ''
        result = (burst,)
        samples = burst.header.samples
        if identification is not None and samples+identification.header.samples <= self.longest*8000:
            result = (identification, burst)
            samples += identification.header.samples
            self.next_id = now+510
        self.last_tx = now+samples/8000
        if action == 'wake':
            self.wakes += 1
            if self.wakes <= (5 if self.chat else 1):
                self._schedule(action, self.last_tx+self.peer_turn+3.5+2**self.wakes*self.random.random())
            else:
                self._schedule()
        elif action:
            # Allow one missed start. On retries extend the wait only on reception.
            wait = self._reply_wait() if action == 'timeout' and not self.silence else 2.5
            self._schedule(action, self.last_tx+self.peer_turn+wait)
        else:
            self._schedule()
        return result
