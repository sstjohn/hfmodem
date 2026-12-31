# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import random

import numpy as np
import pytest
from scipy import fft, signal

from hfmodem.ax25.connected import DISC, RR, SABM, UA
from hfmodem.ax25.frame import parse
from hfmodem.modem73 import MODES, Modem, Packet
from hfmodem.modem73.session import RATE, Access, Session, dither


def test_ui_checksums_stop_after_plain_frame():
    link = Session(lambda: 0.)
    ui = bytes.fromhex('829898404040e09664b0b2b4406103f0') + b'hello from linux\r'
    for tail in (b'\xd9\xf4', b'\x03\xa9', b'', b'\x03\xa9'):
        link.heard(Packet(ui + tail, 'R0', None, 22.7, 0.))
    assert [event[2] for event in link.events] == [b'hello from linux\r'] * 3 + [
        b'hello from linux\r\x03\xa9']


def test_linux_reply_and_delayed_ack_before_disconnect():
    now = 0.
    link = Session(lambda: now, randrange=lambda _: 0)
    link.call('K1ABC', 'K2XYZ')

    def send():
        nonlocal now
        for _ in range(40):
            now += .1
            burst = link.due()
            if burst:
                link.sent(now)
                return parse(burst.frames[0][1]).control

    assert send() == SABM | 16
    ua = bytes.fromhex('966282848640609664b0b2b440e173')
    link.heard(Packet(ua + b'\xa3\xf9', 'R0', None, 22.7, now))
    assert link.connected and link.opening.payload == ua
    link.write(b'hello from hfmodem\r')
    assert send() == 0
    data = bytes.fromhex('966282848640e09664b0b2b4406120f0') + b'hello from linux\r\xb2\x32'
    link.heard(Packet(data, 'R0', None, 22.7, now))
    assert [e for e in link.events if e[0] == 'data'] == [('data', b'hello from linux\r')]
    assert link.delivered == 19
    link.disconnect()
    assert send() == RR | 32
    assert send() == DISC | 16
    assert send() is None
    link.heard(Packet(ua, 'R0', None, 22.7, now))
    assert link.events[-1] == ('disconnected', 'peer confirmed disconnect', 0)


def path(sound, rng, db, fading):
    power = np.mean(sound[38400:-2400] ** 2)
    if fading:
        n = len(sound)
        z = signal.hilbert(sound, fft.next_fast_len(n + 192))[:n]
        sound = np.zeros(n)
        t = np.arange(0, n + 1200, 1200)
        for delay in (0, 96):
            hz = rng.normal(0, .5, 64)
            weights = (rng.normal(size=64) + 1j*rng.normal(size=64)) / 16
            taps = np.exp((2j*np.pi/RATE)*np.outer(t, hz)) @ weights
            gain = np.interp(np.arange(n-delay), t, taps)
            sound[delay:] += (gain*z[:n-delay]).real
    return .025 * (sound + rng.normal(0, np.sqrt(8 * power * 10**(-db/10)), len(sound)))


class Channel:
    def __init__(self, db=None, fading=False, *, vox=False):
        self.now = 0.
        self.db, self.fading = db, fading
        self.rng = np.random.default_rng(73)
        self.ends = [Session(lambda: self.now, vox=vox, randrange=random.Random(i).randrange)
                     for i in range(2)]
        self.fixed = None
        for i, link in enumerate(self.ends):
            link.identifier = 73 + i
        self.a, self.b = self.ends
        self.b.listen, self.b.calls = True, ('B2BB',)
        self.a.call('A1AA-1', 'B2BB')
        self.log = []
        self.drop = lambda i, frame: False

    def run(self, done):
        limit = self.now + 3000
        while not done():
            assert self.now < limit, self.log[-12:]
            for i, src in enumerate(self.ends):
                burst = src.due()
                if burst is None:
                    continue
                dst = self.ends[1-i]
                if i == 1 and self.fixed:
                    from hfmodem.modem73.session import Burst
                    burst = Burst(tuple((self.fixed, raw) for _, raw in burst.frames), burst.identifier)
                frames = burst.frames
                self.log.append((i, [k for k, raw in frames], [parse(raw).control for k, raw in frames]))
                duration = .85 + .2 * (len(frames)-1) + sum(MODES[k].samples for k, _ in frames) / RATE
                dst.due(busy=True)
                self.now += duration + .1
                src.sent(self.now)
                if self.db is None:
                    packets = [Packet(raw, key, None, 18, self.now) for key, raw in frames
                               if not self.drop(i, parse(raw))]
                else:
                    samples = burst.samples()
                    assert len(samples) == round(duration * RATE)
                    rx = Modem('NOCALL')
                    packets = rx.feed(path(samples, self.rng, self.db, self.fading))
                    assert all(p.payload in [raw for _, raw in frames] for p in packets)
                for packet in packets:
                    dst.heard(packet)
                self.now += 1.
                dst.due(busy=True)
                break
            self.now += .025

    def connect(self):
        self.run(lambda: all(end.connected for end in self.ends))

    def close(self, side=0):
        closer, peer = self.ends[side], self.ends[1-side]
        closer.disconnect()
        self.run(lambda: all(not s.active and not s.controls for s in self.ends))
        assert closer.retired[-1]['reason'] == 'peer confirmed disconnect'
        assert peer.retired[-1]['reason'] == 'peer disconnect'

    def message(self, i):
        src, dst = self.ends[i], self.ends[1-i]
        data = self.rng.bytes(4096)
        start = self.now
        src.write(data)
        self.run(lambda: src.delivered == len(data))
        assert b''.join(e[1] for e in dst.events if e[0] == 'data') == data
        return round(8 * len(data) / (self.now - start), 1)


@pytest.mark.parametrize('db', [0, 6])
@pytest.mark.parametrize('fading', [False, True])
def test_speed(db, fading):
    channel = Channel(db, fading)
    channel.connect()
    speeds = [channel.message(i) for i in range(2)]
    channel.close()
    print(f'{db=} {fading=} bit/s {speeds}')


@pytest.mark.parametrize('lose', ['call', 'answer', 'first', 'middle', 'last', 'ack', 'disc', 'final'])
@pytest.mark.parametrize('side', [0, 1])
def test_loss(lose, side):
    channel = Channel()
    lost = False

    def drop(i, frame):
        nonlocal lost
        if lost:
            return False
        c = frame.control
        if not c & 1:
            match = i == side and (c >> 1 & 7) == {'first': 0, 'middle': 1, 'last': 3}.get(lose)
        elif c & 3 == 1:
            match = i != side and c & 15 == RR and lose == 'ack'
        else:
            match = c & 0xef == {'call': SABM, 'answer': UA, 'disc': DISC, 'final': UA}.get(lose)
            if c & 0xef == UA:
                match &= (lose == 'answer') == all(link.active for link in channel.ends)
        lost = match
        return lost

    channel.drop = drop
    channel.connect()
    channel.message(side)
    channel.close(side)
    assert lost


def test_one_ack_per_burst_and_no_retry_during_carrier():
    channel = Channel()
    channel.connect()
    channel.message(0)
    assert [len(keys) for _, keys, _ in channel.log[2:]] == [4, 1] * 4
    a = channel.a
    a.write(b'no reply')
    channel.run(lambda: bool(a.offered))
    for _ in range(200):
        channel.now += .5
        assert not a.due(busy=True)
    assert not a.retries
    assert not a.due()
    channel.now += 8
    assert not a.due() and not a.retries
    channel.drop = lambda *_: True
    channel.run(lambda: not a.active)
    assert a.last_unconfirmed == b'no reply'
    assert a.retired[-1]['reason'] == 'retry limit exhausted'


def test_priority_and_frozen_countdown():
    access = Access(lambda n: n-1)
    access.received = 1
    assert not access.ready(1, 'R6', 'A1AA')
    assert access.delay == 1999 + dither('A1AA')
    assert not access.ready(1.6, 'R6', 'A1AA')
    left = access.delay
    access.busy(1.61)
    access.clear(9)
    assert not access.ready(9.25, 'R6', 'A1AA')
    assert access.delay == left
    assert access.ready(12, 'R6', 'A1AA')


@pytest.mark.parametrize('key', ['R1', 'O17'])
def test_fixed_peer(key):
    channel = Channel(18)
    channel.fixed = key
    channel.connect()
    for side in (1, 0):
        channel.message(side)
    channel.close(side)
    assert {k for i, keys, _ in channel.log if i for k in keys} == {key}
    assert {'R6', 'O17'} <= {k for i, keys, _ in channel.log if not i for k in keys}


@pytest.mark.parametrize('state', ['calling', 'idle', 'closing'])
def test_silent_peer(state):
    channel = Channel()
    if state != 'calling':
        channel.connect()
    if state == 'closing':
        channel.a.disconnect()
    channel.drop = lambda *_: True
    channel.run(lambda: not channel.a.active)
    assert channel.a.retired[-1]['reason'] == 'retry limit exhausted'


def test_short_key_limit_and_vox():
    channel = Channel(vox=True)
    channel.a.limit = 15
    channel.connect()
    channel.message(0)
    channel.close()
    assert all(len(keys) == 1 for _, keys, _ in channel.log)


@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('response', [False, True])
def test_lost_idle_poll_or_answer(side, response):
    channel = Channel()
    channel.connect()
    src, dst = channel.ends[side], channel.ends[1-side]
    dst.t3 = 0
    lost = False

    def drop(i, frame):
        nonlocal lost
        if not lost and i == (1-side if response else side) and frame.control & 31 == RR | 16:
            lost = True
            return True
        return False

    channel.drop = drop
    channel.run(lambda: lost and not src._polling)
    assert all(s.connected for s in channel.ends)
    assert any(keys == ['R7'] for _, keys, _ in channel.log)
    channel.message(side)
    channel.close(side)


def test_maximum_length_burst_and_partial_retry():
    channel = Channel()
    channel.connect()
    channel.a.limit = 15
    channel.drop = lambda i, f: i == 1 and len(channel.log) == 4
    channel.message(0)
    assert channel.log[4][1] == ['R2']
    channel.close()


def test_lost_ua_with_greeting_queued():
    channel = Channel()
    a, b = channel.ends
    channel.drop = lambda i, f: i == 1 and len(channel.log) == 2
    channel.run(lambda: b.connected)
    b.write(b'Welcome')
    channel.run(lambda: b.delivered == 7)
    assert [e[1] for e in a.events if e[0] == 'data'] == [b'Welcome']
    assert len([ev for ev in b.events if ev[0] == 'connected']) == 1
    channel.close()


@pytest.mark.parametrize('side', [0, 1])
def test_lost_reject_after_gap(side):
    channel = Channel()
    channel.connect()
    channel.drop = lambda i, f: (i == side and len(channel.log) == 3 and f.control >> 1 & 7 == 1
                                  or i != side and len(channel.log) == 4)
    channel.message(side)
    assert channel.log[3][2][0] & 15 == 9
    channel.close(side)
