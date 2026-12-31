# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Sample-clocked calling, turn ownership and closing."""
from dataclasses import replace
from math import inf
from random import SystemRandom

from hfmodem.core.contact_end import CallAnswer
from .codec import code
from .dictionary import load
from .messages import CALL_MASK, NO_FRONT, Call, announcement, message, pack, read_control, unpack
from .modes import MODES, WIDTHS, points
from . import words
from .transfer import Transfer, burst_target, recommend, supported
from .framing import address

#: Echoes longer than the guard spoil the body of a wide burst and leave its preamble
#: clean. The speed table asks this much more of the preamble than the body needs.
BODY_MARGIN = 5.
#: A gateway starts its own disconnect about a second after the last burst of the exchange.
PEER_CLOSES_S = 3.
#: The longest answer of a peer, 5.2 s, and its turnaround.
HOLD_S = 6.
#: The receiver needs 0.65 s of overlap and a 0.1 s search step. Allow for block boundaries.
ACQUIRE_S = 1.
#: A new keying also allows a slow station 1.5 s beyond its announced turn.
REPLY_START_S = ACQUIRE_S+1.5


def refusal(peer, reason, detail):
    if reason == 1:
        low, high = divmod(detail, 16)
        versions = f'version {low}' if low == high else f'versions {low} to {high}'
        return f'{peer} only supports Data2G {versions}'
    if reason == 2:
        return f'{peer} heard us but is not listening for calls'
    if reason == 3:
        return f'{peer} is in another contact'
    if reason == 4:
        return f'{peer} refused the call'
    if reason == 5:
        if detail == 1:
            return f'{peer} cannot use tones alone for Data2G'
        return f'{peer} does not support Data2G demand {detail}'
    return f'{peer} refused the call (reason {reason})'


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
        self.garbled = self.resting = False
        self.random = SystemRandom()
        self.calls = []
        self.limit = 0
        self.abilities = 0
        self.listen = self.chat = self.compress = False
        self.attended = False
        self.automatic_id = True
        self.link = self.call = self.closed = self.opening = None
        self.closing = False
        #: The peer is about to close by itself, as a gateway does after a mail exchange.
        self.peer_closes = False
        #: Whether the peer closed the last contact; None where neither station did in order.
        self.peer_closed = None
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

    @property
    def peer(self):
        return self.call.caller if self.link and self.link.direction else self.call.called

    def _tell(self, way, text):
        self.notify('told', way, text)

    def _end(self, orderly=False, peer_closed=None):
        if self.call or self.link:
            self.peer_closed = peer_closed
            self.notify('over', orderly, self.waiting)
            self.notify('disconnected')
        self._schedule()
        self.call = self.link = self.opening = None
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
                    self.limit, self.turn, self.abilities)
        pack(call.caller)
        pack(call.called)
        if not self.admit():
            raise ValueError('Station is busy')
        self.call = call
        self.peer_closes = False
        self.attempts = tuple(MODES[r] for r in (9 if self.limit else 31, 3, 3, 1)
                              if MODES[r].samples(0) <= self.longest*8000)
        self.tries = 0
        self._schedule('call', now)

    def _measure(self, body):
        if body is not None:
            self.body = body if self.body == inf else (self.body+body)/2

    def _recommend(self, snr, *, failure=False, success=False):
        link = self.link
        if failure:
            self.margin = min(12., self.margin+4.)
        elif success:
            self.margin = max(0., self.margin-1.)
        self.level += .5*(snr-self.level)
        effective = self.level-self.margin
        link.wanted = recommend(min(effective, self.body+BODY_MARGIN), link.limit, self.longest)
        if self.tones_only:
            link.wanted = 7 if link.limit == 2 and effective > -3 else 3
        link.want_double = link.wanted in (9, 10) and effective < -4

    def _open(self, call, direction, limit, turn, now, rx, abilities, demands):
        self.call = call
        self.link = link = Transfer(call.key, direction, limit, self.longest)
        link.chat, link.compress = self.chat, self.compress
        link.front = not abilities & NO_FRONT
        self.poll_answer = self.polling = self.answered_poll = None
        self.tones_only = demands & 1
        self.level, self.margin, self.body = rx.snr, 0., inf
        self._measure(rx.body)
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
        self.garbled = self.resting = self.owed = False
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
        self.resting = False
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
        if not self.listen and not self.call:
            return False
        reason = detail = 0
        if self.call and (self.call.caller != call.caller or not self.link or not self.link.direction):
            reason = 3
        elif call.version != 1:
            reason, detail = 1, 17
        elif call.demands & ~1:
            reason, detail = 5, call.demands & ~1
        if not self.admit():
            return False
        reply = call.answer(m, self.limit, self.turn, reason, detail, abilities=self.abilities)
        if reason:
            self.pending = (reply,)
            return True
        if self.call != call:
            if self.link:
                self._end()
            self.notify('pending')
            self.opening = call.burst(m)
            self._open(call, 1, min(self.limit, call.limit), call.turn, now, rx,
                       call.abilities, call.demands)
        self._respond(now, reply)
        return True

    def _public(self, ctl, now, rx):
        ext = ctl.ext
        if ext.keys() == {126} and len(ext[126]) >= 7:
            self.notify('public_frame', ext[126], rx.snr)
            return True
        if 13 in ext or 16 in ext:
            data = ext.get(13, ext.get(16))
            try:
                call = unpack(int.from_bytes(data[:8], 'big'), 64)
            except ValueError:
                return False
            if 13 in ext and data[8] < 3:
                self.notify('cqframe', call, str(WIDTHS[data[8]]), rx.snr)
            elif self.link and not self.pending and data[8:10] == self.link.key.to_bytes(2, 'big'):
                # The peer can send its turn in the same keying as the ID.
                self._tell('rx', words.heard(rx, ctl, 0))
                self.peer_id_until = now+3.5
                self.due = max(self.due, self.peer_id_until)
            return True
        value = ext.get(10, b'')
        if not self.call or self.link or value[1:3] != self.call.nonce.to_bytes(2, 'big'):
            return False
        if len(value) == 5 and value[0] == 3:
            self.notify('warning', CallAnswer(refusal(self.peer, value[3], value[4])))
            self._end()
        elif len(value) == 8 and value[0] == 2 and value[3] <= self.call.limit and value[4] <= 63:
            if value[7] & ~1:
                self.notify('warning', CallAnswer(f'{self.peer} needs a newer Data2G'))
                self._end()
            else:
                self._tell('rx', words.heard(rx, ctl, 0))
                self.opening = message(rx.header.mode, 10, value)
                self._open(self.call, 0, value[3], value[4], now, rx,
                           int.from_bytes(value[5:7], 'big'), value[7])
                self._schedule('send', now+.2)
        else:
            return False
        return True

    def hear(self, rx, now):
        if not rx.header.front and (not self.link or rx.header.call is not None):
            return False
        if rx.header.call is not None:
            return self._incoming(rx, now)
        m = rx.header.mode
        link = self.link
        if link:
            got = read_control(rx, link.key, 1-link.direction)
            if got:
                ctl, first = got
                if ctl.kind == 1:
                    if not rx.header.front:
                        return False
                    value = ctl.ext.get(10)
                    if value == b'\x04':
                        self._tell('rx', words.heard(rx, ctl, first))
                        self._tell('link', f'closed by {self.peer}')
                        ack = message(m, 10, b'\x05', link.key, link.direction)
                        self.closed = (link.key, link.direction, now+30)
                        self._respond(now, ack)
                        if self.automatic_id:
                            self.pending += (self._id(),)
                        self.action = 'final'
                    elif value == b'\x05' and self.discs:
                        self._tell('rx', words.heard(rx, ctl, first))
                        self._tell('link', 'closed by us')
                        identification = self._id() if self.automatic_id else None
                        self._end(True, peer_closed=False)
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
                outstanding = bool(link.pending)
                try:
                    data = link.receive(rx, ctl, first)
                except ValueError as error:
                    self.notify('warning', str(error))
                    self._end()
                    return False
                if self.polling is not None and link.acted == link.sent:
                    self.answered_poll = self.polling
                self.polling = None
                line = words.heard(rx, ctl, first, link, data)
                if outstanding or link.repeat and link.accepted_bytes:
                    line += link.receipt('rx')
                self._tell('rx', line)
                if data:
                    self.resting = False
                    self.notify('data_received', data)
                if old != self.waiting:
                    self.notify('buffer', self.waiting)
                if link.progress:
                    self.activity = now
                # A change of mode discards the evidence for outstanding words.
                # Give low-rate parity a second version before backing off.
                has_data = len(rx.soft) > first
                self.owed = has_data or 18 in ctl.ext
                self._measure(rx.body)
                if not link.soft or link.retry_failed or (has_data and m.rec not in (9, 10)):
                    self._recommend(rx.snr, failure=bool(link.soft), success=has_data)
                self.poll_answer = m.rec if ctl.kind == 2 and not m.frames else None
                if (not link.direction and not self.waiting and not self.closing and len(rx.soft) == first
                        and 18 not in ctl.ext and ctl.kind == 0 and not link.repeat and not link.held
                        and not ctl.lost and 2 not in ctl.ext and self.action != 'idle'):
                    self._schedule('idle', now+self.random.uniform(15, 30))
                    if not self.resting:
                        self.resting = True
                        self._tell('link', f'nothing to send; waiting for {self.peer}')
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
        got = read_control(rx, 0, 0) if rx.header.front else None
        if got and got[0].kind == 1:
            return self._public(got[0], now, rx)
        if link and not got and self.action == 'timeout':
            self.garbled = True
            if m.width <= WIDTHS[link.limit] and now >= self.last_tx+rx.header.samples/8000:
                self.due = max(self.peer_id_until, max(now, self.last_tx+self.peer_turn)+ACQUIRE_S)
            self._tell('rx', words.unread(rx))
        if link and not got and (link.direction or self.action == 'timeout'):
            if rx.body is not None:
                self.body = min(self.body, rx.body)
            if m.rec == link.wanted:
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
        return max(REPLY_START_S, slow+.5)

    def tick(self, now, *, arriving=False, occupied=False):
        """Return all bursts in one keying. Timers use the end of that keying.

        `occupied` is a strong signal in the channel whose start was missed."""
        if arriving:
            if self.action == 'timeout':
                self.due = max(self.due, self.last_tx+self.peer_turn+self._reply_wait())
            return ()
        link = self.link
        if link and (now-self.last_rx >= 90 or now >= self.expiry):
            self._tell('link', f'{self.peer} did not confirm the close' if self.discs else
                       f'lost: nothing read from {self.peer} for 90 s')
            self._end()
            return ()
        if link and now-self.activity >= 300 and not self.waiting and not self.closing:
            self.disconnect(now)
        if self.pending and (self.action not in ('response', 'final', 'id') or now >= self.due):
            result, self.pending = self.pending, ()
            if self.action == 'final':
                self._end(True, peer_closed=True)
            elif self.action in ('response','id'):
                self._schedule()
            self.last_tx = now+sum(b.samples for b in result)/8000
            return result
        if now < self.due or not self.action:
            return ()
        yielding = self.peer_closes and not link.direction and not self.discs if link else False
        hanging_up = link and self.closing and not self.waiting and not (yielding and self.owed)
        if occupied and (hanging_up or self.action == 'timeout') and now < self.due+HOLD_S:
            return ()
        if hanging_up and yielding and now < self.last_rx+PEER_CLOSES_S:
            self.due = self.last_rx+PEER_CLOSES_S
            return ()
        if self.action == 'call':
            if self.attempts and self.tries < 12:
                if self.tries:
                    self._tell('rx', 'no answer')
                burst = self.call.burst(self.attempts[self.tries % len(self.attempts)])
                self.tries += 1
                air = burst.samples/8000
                self.last_tx = now+air
                # Vary the phase against a scanning receiver and leave room for a like reply.
                self.due = max(now+self.random.uniform(11, 14), self.last_tx+self.turn/10+air)
                return (burst,)
            self._end()
            return ()
        if not link:
            return ()
        identification = self._id() if self.automatic_id and not self.attended and now >= self.next_id else None
        available = self.longest
        if identification is not None:
            available -= identification.samples/8000
        if hanging_up:
            if self.discs:
                self._tell('rx', 'no answer')
            if self.discs >= 3:
                self._tell('link', f'{self.peer} did not confirm the close')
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
            link.unanswered = bool(link.pending)
            if not self.garbled:
                self._tell('rx', 'no answer to our ' + ('poll' if self.polling is not None else
                                                        'data' if link.pending else 'answer'))
            if self.silence == 1 and link.last.samples <= 24000:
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
        self.garbled = self.owed = False
        result = (burst,)
        samples = burst.samples
        if identification is not None and samples+identification.samples <= self.longest*8000:
            result = (identification, burst)
            samples += identification.samples
            self.next_id = now+510
        self.last_tx = now+samples/8000
        if action == 'wake':
            self.wakes += 1
            if self.wakes <= (5 if self.chat else 1):
                self._schedule(action, self.last_tx+self.peer_turn+3.5+2**self.wakes*self.random.random())
            else:
                self._schedule()
        elif action:
            self._schedule(action, self.last_tx+self.peer_turn+REPLY_START_S)
        else:
            self._schedule()
        return result
