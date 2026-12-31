# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Modulo-8 AX.25 over length-delimited HF packets."""
from collections import deque
from dataclasses import dataclass, replace
import random
import secrets

import numpy as np
from scipy.signal import firwin, oaconvolve

from hfmodem.ax25.connected import Connection, State, DISC, DM, REJ, RR, SABM, UA
from hfmodem.ax25.frame import address, callsign, parse
from hfmodem.ax25.kiss import AirChecksums

from .access import signature
from .format import MODES
from .wave import encode

RATE = 48000
_FILTER = firwin(1025, [225, 2775], pass_zero=False, fs=RATE).astype(np.float32)
# Normal, short and control frames, in order of increasing speed.
_GEARS = (('R2', 'R7', 'R7'), ('R1', 'R6', 'R6'), ('R10', 'R11', 'R11'),
          ('R0', 'R5', 'R12'), ('O17', 'O16', 'O144'))


def canonical(call):
    return callsign(address(call.upper()))


def dither(call):
    value = 2166136261
    for byte in call.encode('ascii'):
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value % 250


@dataclass(frozen=True)
class Burst:
    frames: tuple
    identifier: int

    @property
    def source(self):
        return callsign(parse(self.frames[0][1]).addresses[1])

    def samples(self):
        parts = [signature(self.identifier), np.zeros(7200, np.float32)]
        for i, (key, raw) in enumerate(self.frames):
            if i:
                parts.append(np.zeros(9600, np.float32))
            parts.append(encode(key, len(raw).to_bytes(2, 'big') + raw, self.source))
        parts.append(np.zeros(2400, np.float32))
        sound = oaconvolve(np.concatenate(parts), _FILTER, mode='same')
        return sound / max(1., abs(sound).max())


class Access:
    """Ordinary energy access. Only idle polls spend contention time."""

    def __init__(self, randrange):
        self.random = randrange
        self.idle = self.poll = 0.
        self.busy_since = self.delay = None
        self.longest = self.expire = 0.
        self.received = -100.

    def busy(self, now):
        if self.busy_since is None:
            self.busy_since = now
        self.idle = self.poll = now

    def clear(self, now):
        if now > self.expire:
            self.longest = 0.
        if self.busy_since is not None:
            duration = now - self.busy_since
            if duration >= self.longest:
                self.longest, self.expire = duration, now + 120
            self.busy_since = None
            self.idle = now

    def ready(self, now, key, call):
        mode = MODES[key]
        quiet = min(3.5, max(.3, max(mode.samples / RATE, self.longest) / 4))
        if self.delay is None:
            slot = 300 if key in ('O144', 'O16') else 500
            self.reply = now - self.received <= 5
            slots = 4 if self.reply or now - self.idle >= 10 else 8
            self.delay = self.random(slots * slot) + (dither(call) if self.reply else 0)
            credit = now - self.idle
            quiet = .3 if self.reply else quiet
            self.poll = now + max(0, quiet - (credit if credit >= 2.5 else min(.3, credit)))
        if self.reply:
            quiet = .3
        self.poll = max(self.poll, self.idle + quiet)
        ticks = int((now - self.poll) * 40 + 1e-7)
        if ticks > 0:
            self.delay -= ticks * 25
            self.poll += ticks / 40
        return self.delay <= 0 and now + 1e-8 >= self.poll


class Session(Connection):
    def __init__(self, clock, *, longest_s=25., vox=False, randrange=random.randrange):
        super().__init__('NOCALL', self._append, clock=clock, mode='modem73',
                         state_changed=self._changed, receive=self._data)
        self.listen = False
        self.calls = ()
        self.window = 1 if vox else 4
        self.paclen = self.max_info
        self.ipoll = 0
        self.t2 = .3
        self.limit = longest_s
        self.access = Access(randrange)
        self._checksums = AirChecksums()
        self.identifier = secrets.randbelow(65534) + 1
        self.events = deque()
        self.leads = False
        self._reset_path()

    def _reset_path(self):
        self.closed = None
        self.gear = 1
        self.peer_seconds = MODES['R4'].samples / RATE
        self.access.delay = None
        self.opening = None

    @property
    def connected(self):
        return self.state is State.CONNECTED

    @property
    def listening(self):
        return self.listen

    @listening.setter
    def listening(self, on):
        self.listen = on

    @property
    def queued(self):
        return self.pending_bytes

    @property
    def lost(self):
        return len(self.last_unconfirmed)

    @property
    def waiting(self):
        return sum(map(len, self.pending))

    def _changed(self, state, peer, why):
        if state is State.CONNECTING:
            self.events.append(('calling',))
        elif state is State.CONNECTED:
            pair = (self.local, peer) if self.leads else (peer, self.local)
            self.events.append(('connected', *pair))
        elif state is State.DISCONNECTED:
            self.closed = (self.local, peer) if why == "peer disconnect" else None
            self.events.append(('disconnected', why, self.lost))

    def _data(self, data):
        self.events.append(('data', data))

    def call(self, src, dst):
        if self.active or self.controls:
            raise ValueError('station busy')
        self.mycall, dst = canonical(src), canonical(dst)
        self.leads = True
        self._reset_path()
        self.connect(dst)

    def write(self, payload):
        super().write(payload)
        self._buffer()

    def _buffer(self):
        if self.events and self.events[-1][0] == 'queued':
            self.events.pop()
        self.events.append(('queued', self.queued))

    def purge(self):
        self.clear_unsent()
        self._buffer()

    def heard(self, packet):
        self.access.received = self.clock()
        raw = self._checksums.strip(packet.payload)
        try:
            frame = parse(raw)
            dest, src = (canonical(callsign(a)) for a in frame.addresses[:2])
        except ValueError:
            return
        kind = frame.control & 0xef
        if kind == 3:
            if dest == 'CQ':
                self.events.append(('cq', src, packet.snr))
            elif dest == 'ALL' and frame.pid == 0xf0:
                self.events.append(('ui', src, frame.info, packet.snr))
            return
        if not self.active:
            if kind == DISC and (dest, src) == self.closed and self.admit_contact():
                self._control(UA | (frame.control & 16), local=dest, remote=src)
                return
            if not self.listen or dest not in self.calls or kind != SABM:
                return
            self.mycall, self.aliases = self.calls[0], self.calls[1:]
            self.leads = False
            self._reset_path()
        elif (dest, src) != (self.local, self.remote):
            return
        before = self.delivered
        if self.connected and not frame.control & 1:
            # Replace a delayed acknowledgement if the burst continues.
            # A final response to a poll must still go out.
            self.controls = deque((raw, waits) for raw, waits in self.controls
                                  if parse(raw).control & 31 != RR)
        closing = self.state is State.DISCONNECTING
        self.on_frame(raw)
        if not self.active:
            if closing and kind == DM and self.events and self.events[-1][0] == 'disconnected':
                self.events[-1] = ('disconnected', 'peer confirmed disconnect', self.lost)
            return
        if kind in (SABM, UA):
            self.opening = replace(packet, payload=raw)
        self.peer_seconds = MODES[packet.format].samples / RATE
        self.events.append(('snr', packet.snr))
        target = sum(packet.snr >= threshold for threshold in (-1, 4, 7, 10))
        if frame.control & 15 == REJ:
            self.gear = 0
            if self._retry and before == self.delivered:
                if self.retries >= self.retry_limit:
                    self._finish('retry limit exhausted')
                    return
                self.retries += 1
        else:
            self.gear = min(target, self.gear + 1)
        if self._reject:
            self._ack_at = None
        if self.delivered != before:
            self._buffer()
            if self.offered:
                # A cumulative reply short of the end of our burst lost its suffix.
                self.gear = 0
                self._retry = deque(x.sequence for x in self.offered)

    def _rr(self, final=False, command=False):
        if not final and any(parse(raw).control & 15 == REJ for raw, _ in self.controls):
            return
        super()._rr(final, command)

    def _append(self, raw):
        normal, short, tiny = _GEARS[self.gear]
        key = next(k for k in (tiny, short, normal) if len(raw) + 2 <= MODES[k].size)
        if not self._frames and not self.access.ready(self.clock(), key, self.local):
            return False
        duration = self._duration + (.2 if self._frames else .85) + MODES[key].samples / RATE
        if duration > self.limit:
            if not self._frames:
                raise ValueError('MODEM73 frame exceeds max_key_s')
            return False
        self._duration = duration
        self._frames.append((key, raw))
        return True

    def due(self, busy=False):
        now = self.clock()
        if busy:
            self.access.busy(now)
            return
        if self.access.busy_since is not None and self._deadline is not None:
            # A third station may have frozen the peer's countdown too.
            self._deadline = max(self._deadline, now + self._reply_time())
        self.access.clear(now)
        if self._deadline is not None and now >= self._deadline:
            self.gear = 0
            if self.offered and not self.peer_busy and self.retries < self.retry_limit:
                self.retries += 1
                self._deadline = None
                self._retry = deque(x.sequence for x in self.offered)
        if self.pending and not self.offered and not self.peer_busy:
            self._ack_at = None  # the next I frame carries N(R)
        if len(self.pending) > 1 and len(self.pending[0]) < self.paclen:
            data = b''.join(self.pending)
            self.pending = deque(data[i:i+self.paclen] for i in range(0, len(data), self.paclen))
        self._frames, self._duration = [], 0.
        for i in range(self.window):
            # A new window waits for a cumulative answer. A retransmission
            # keeps the original numbers and never appends fresh data.
            if self.offered and not self.peer_busy and not self._retry and not self.controls and not i:
                if self._deadline is not None and now < self._deadline and self._ack_at is None:
                    break
            self.tick()
            if len(self._frames) == i:
                break
            if parse(self._frames[-1][1]).control & 1:
                break
            if self.offered[0].retried and not self._retry:
                break
        if self._frames:
            if not parse(self._frames[0][1]).control & 1:
                self._retry.clear()
            self.transmission_started()
            return Burst(tuple(self._frames), self.identifier)

    def sent(self, end):
        self.transmission_finished(end is not None)
        self.access.delay = None
        if end is None:
            return
        self.access.idle = end
        self.access.received = -100.
        if self._deadline is not None:
            self._deadline = end + self._reply_time()

    def _reply_time(self):
        # RX hold, maximum quiet and contention, keying, lead and tail.
        # R6/R1 may have been only the first copy of R7/R2.
        return 1 + 3.5 + 4 + 1.25 + max(self.peer_seconds, MODES['R2'].samples / RATE)
