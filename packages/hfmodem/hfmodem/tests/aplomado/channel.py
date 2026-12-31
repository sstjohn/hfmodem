# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Burst-level channel with symbol times, propagation delay and half-duplex collisions."""
from math import ceil
import random

from hfmodem.aplomado import frames as f, gears
from hfmodem.aplomado.air import Beacon, Header, Heard
from hfmodem.aplomado.session import Driver, Session

# Data symbols per block, bits per symbol, information bytes per codeword.
MODES = {
    'G0': (24, 1, 24), 'N0': (32, 2, 24), 'N1': (24, 2, 36), 'N1H': (48, 2, 54),
    'N2': (24, 3, 48), 'N3': (24, 4, 54), 'N2H': (40, 4, 48), 'N4': (48, 5, 48),
    'N5': (48, 6, 60), 'G1': (96, 1, 24), 'G1H': (96, 2, 24), 'G2': (96, 2, 36),
    'G3': (96, 3, 48), 'G4': (96, 4, 54), 'G5': (96, 5, 54), 'G6': (96, 6, 60),
    'G7': (96, 7, 60),
}


def blocks(gear, rv, length):
    d, b, k = MODES[gear]
    return ceil(ceil((length + 4) / k) * (288 if rv in (1, 2) else 576) / (d * b))


class Wave:
    @staticmethod
    def capacity(gear, blocks):
        d, b, k = MODES[gear]
        return blocks * d * b // 576 * k - 4

    @staticmethod
    def seconds(gear, rv, length):
        n = blocks(gear, rv, length)
        assert n <= 255
        if gears.narrow(gear):
            return (1232 + (MODES[gear][0] + 16) * n) / 400
        return (1056 + 128 * n) / 2400

    @staticmethod
    def burst(call, gear, rv, sequence, payload, *, hz=1500.):
        size = len(payload)
        header = Header(call, gear, rv, sequence, size, blocks(gear, rv, size))
        return header, payload, hz, gears.narrow(gear), Wave.seconds(gear, rv, size)

    @staticmethod
    def short_ack(body9, *, robust, hz=1500.):
        assert bool(body9[0] & 4) == robust
        check = 0xb704ce
        for byte in body9:
            check ^= byte << 16
            for _ in range(8):
                check = (check << 1 ^ (0x1864cfb if check >> 23 else 0))
        return None, body9 + check.to_bytes(3), hz, True, 1.88 if robust else 1.48

    @staticmethod
    def beacon(*args, narrow, hz=1500.):
        return Beacon(*args), b'', hz, narrow, 3.08 if narrow else .44


class Receiver:
    carrier = False
    sid = None

    def session(self, number, hz=None):
        self.sid, self.hz = number, hz

    def feed(self, samples):
        if samples.header is None and self.sid is None:
            return []
        return [samples]


def reception(burst, start, snr=18., damage=()):
    header, payload, hz, narrow, seconds = burst.samples(Wave)
    assert seconds <= 25
    damaged = None
    if damage:
        damaged = bytearray(payload)
        if damage == 'all':
            damaged[0] ^= 1
        else:
            parts = burst.frame.body
            at = 27 + 2 * len(parts)
            for i, part in enumerate(parts):
                if i in damage:
                    damaged[at + 6] ^= 1
                at += 10 + len(part.data)
        payload = None
        damaged = bytes(damaged)
    return Heard(header, payload, damaged, snr, -20., hz, round(start * 48000),
                 round((start + seconds) * 48000), narrow)


class Channel:
    def __init__(self, *, delay=.05, snr=18., seed=1, **options):
        self.now, self.delay, self.snr = 0., delay, snr
        self.a, self.b = self.ends = [
            Session(wave=Wave, calls=[call], listening=True, rng=random.Random(seed + i), **options)
            for i, call in enumerate(('A1AA', 'B2BB'))]
        self.drivers = [Driver(s, Receiver(), lambda: self.now) for s in self.ends]
        self.log, self.air = [], []
        self.impair = lambda i, tx: None

    def connect(self):
        self.a.call('A1AA', 'B2BB')
        self.run(lambda: self.a.connected and self.b.connected)

    def step(self):
        now = self.now
        for item in list(self.air):
            i, heard, dropped = item
            if now >= heard.end / 48000:
                self.air.remove(item)
                if not dropped:
                    self.drivers[1-i].feed(heard)
        turns = []
        for i, driver in enumerate(self.drivers):
            driver.receiver.carrier = any(j != i and h.start / 48000 <= now for j, h, _ in self.air)
            turn = driver.due()
            if turn:
                turns.append((i, turn.burst))
        collide = len(turns) > 1 or bool(self.air)
        if turns and collide:
            for item in self.air:
                item[2] = True
        for i, burst in turns:
            fault = self.impair(i, burst)
            heard = reception(burst, now + self.delay, self.snr, () if fault in ('lost', 'absent') else fault)
            end = heard.end / 48000 - self.delay
            self.drivers[i].sent(now, end)
            lost = collide or fault == 'lost' or self.a.dial != self.b.dial and burst.frame.kind != f.ANSWER
            if fault != 'absent':
                self.air.append([i, heard, lost])
            self.log.append((now, i, burst, heard))
        self.now = round(self.now + .05, 6)

    def run(self, until, limit=600):
        stop = self.now + limit
        while self.now < stop:
            if until():
                return
            self.step()
        raise AssertionError([(t, i, b.gear, b.frame.kind, b.rv) for t, i, b, _ in self.log[-12:]])

    def sent(self, kind):
        return [b for _, _, b, _ in self.log if isinstance(b.frame, f.Frame) and b.frame.kind == kind]


def received(session, stream=5):
    return b''.join(event[1] if event[0] == 'data' else event[2]
                    for event in session.events if event[0] == 'data' and stream == session.stream
                    or event[0] == 'stream' and event[1] == stream)
