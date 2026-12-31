# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two Aether HF stations over simulated paths, every frame sent and received as audio."""
from dataclasses import dataclass, field
import random

import numpy as np
import pytest

from hfmodem.core.contact_end import CallAnswer
from hfmodem.kite import draft, link, transmit
from hfmodem.kite.receiver import Frame, Receiver
from hfmodem.kite.session import Session

STEP = 800


@dataclass
class Path:
    """One direction: S/N and offset, and a slow fade when `fade_hz` is set."""
    snr_db: float = 20.
    offset_hz: float = 0.
    fade_hz: float = 0.
    delay_s: float = .01
    seed: int = 1

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        # Two rays a millisecond apart, each a sum of a few slow turns.
        self.rays = [(8 * ray, [(self.rng.normal(size=2) @ (1, 1j) / 4, self.rng.normal() * self.fade_hz / 2)
                                for _ in range(8)]) for ray in range(2)] if self.fade_hz else None

    def carry(self, medium, first):
        at = np.arange(first, first + STEP)
        clean = np.zeros(STEP, complex)
        for lag, turns in self.rays or [(0, None)]:
            part = medium.cut(first - round(self.delay_s * draft.RATE) - lag)
            gain = sum(a * np.exp(2j * np.pi * hz * at / draft.RATE) for a, hz in turns) if turns else 1.
            clean += part * gain
        clean *= np.exp(2j * np.pi * self.offset_hz * at / draft.RATE)
        scale = np.sqrt(10 ** (-self.snr_db / 10) * draft.RATE / draft.SNR_BANDWIDTH_HZ / 2)
        return clean + scale * (self.rng.normal(size=STEP) + 1j * self.rng.normal(size=STEP))


@dataclass
class End:
    session: Session
    received: bytearray = field(default_factory=bytearray)
    said: list = field(default_factory=list)
    keyed: list = field(default_factory=list)
    wave: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    begins: int = 0
    turn: object = None
    #: Seconds of audio its receiver is behind by.
    behind: float = 0.
    unread: list = field(default_factory=list)

    def __post_init__(self):
        self.receiver = Receiver(draft.RATE, airs=(self.session.width,))

    def cut(self, first):
        out = np.zeros(STEP, complex)
        low, high = max(first, self.begins), min(first + STEP, self.begins + len(self.wave))
        if low < high:
            out[low - first:high - first] = self.wave[low - self.begins:high - self.begins]
        return out

    def step(self, first, heard):
        now = (first + STEP) / draft.RATE
        if self.turn and self.begins < first + STEP and first < self.begins + len(self.wave):
            heard = np.zeros(STEP, complex) + 1e-6
        if self.turn and now >= (end := self.begins / draft.RATE + transmit.seconds(self.turn.frames)):
            self.turn = None
            self.session.sent(self.begins / draft.RATE, end)
        self.unread.append((now, heard))
        while self.unread and self.unread[0][0] <= now - self.behind:
            listened, part = self.unread.pop(0)
            for frame in self.receiver.take(part):
                self.session.heard(frame, frame.start / draft.RATE)
        if turn := self.session.due(now, now - self.behind):
            assert self.turn is None and turn.at >= now
            self.turn, self.wave, self.begins = turn, transmit.wave(turn.frames), round(turn.at * draft.RATE)
            self.keyed.append((turn.at, turn.at + transmit.seconds(turn.frames), turn.frames))
        while self.session.events:
            kind, *rest = self.session.events.popleft()
            self.said.append(kind)
            if kind == 'data':
                self.received += rest[0]
            elif kind == 'warning':
                self.said.append(rest[0])


class Air:
    def __init__(self, one=None, two=None, *, width=2300, **options):
        self.ends = [End(Session(width=width, rng=random.Random(n), **options)) for n in (1, 2)]
        self.paths = [one or Path(seed=1), two or Path(seed=2)]
        self.first = 0
        self.ends[1].session.calls, self.ends[1].session.listening = ('N0CALL', 'N0CALL-5'), True

    @property
    def now(self):
        return self.first / draft.RATE

    def run(self, until, limit):
        stop = self.now + limit
        while not until():
            assert self.now < stop, [(end.session.state, end.said[-5:], len(end.received)) for end in self.ends]
            for end, other, path in zip(self.ends, self.ends[::-1], self.paths):
                end.step(self.first, path.carry(other, self.first))
            self.first += STEP

    def connect(self, limit=90):
        caller, called = self.ends
        caller.session.call('K1ABC', 'N0CALL-5')
        self.run(lambda: caller.session.connected and called.session.connected, limit)
        return caller, called

    def close(self, limit=90):
        self.ends[0].session.disconnect()
        self.run(lambda: not any(end.session.active for end in self.ends), limit)
        assert [end.said[-1] for end in self.ends] == ['disconnected'] * 2

    def overlaps(self):
        return [(a[:2], b[:2]) for a in self.ends[0].keyed for b in self.ends[1].keyed if a[0] < b[1] and b[0] < a[1]]


def noise(size, seed=3):
    return np.random.default_rng(seed).bytes(size)


@pytest.mark.parametrize('width, compress', [(2300, True), (500, False)])
def test_a_contact(width, compress):
    air = Air(width=width, compress=compress)
    caller, called = air.connect()
    called.session.write(b'Welcome.\r')
    air.run(lambda: caller.received == b'Welcome.\r', 60)
    here, there = noise(1500), noise(1000, 4)
    caller.session.write(here)
    called.session.write(there)
    air.run(lambda: called.received == here and caller.received == b'Welcome.\r' + there, 180)
    air.close()
    assert not air.overlaps()


@pytest.mark.parametrize('one, two', [
    (Path(-12., 40., seed=5), Path(-10., -60., seed=6)),
    (Path(12., 25., fade_hz=.5, seed=7), Path(10., -30., fade_hz=.5, seed=8)),
], ids=['weak', 'fading'])
def test_a_contact_over_a_poor_path(one, two):
    air = Air(one, two)
    caller, called = air.connect(240)
    caller.session.write(b'look\r')
    air.run(lambda: called.received == b'look\r', 240)
    text = b'West of House. You are standing in an open field west of a white house.\r' * 3
    called.session.write(text)
    air.run(lambda: caller.received == text, 400)
    air.close(240)


def test_a_called_station_may_speak_first_and_leave():
    air = Air()
    caller, called = air.connect()
    air.run(lambda: air.now > 25, 60)
    called.session.write(b'Good night.\r')
    called.session.disconnect()
    air.run(lambda: not caller.session.active and not called.session.active, 90)
    assert caller.received == b'Good night.\r' and not air.overlaps()


def test_nobody_answers():
    air = Air(tries=2)
    air.ends[1].session.listening = False
    air.ends[0].session.call('K1ABC', 'N0CALL-5')
    air.run(lambda: not air.ends[0].session.active, 90)
    assert air.ends[0].said[-1] == 'failed' and not air.ends[1].keyed


def test_a_station_of_another_link_version(monkeypatch):
    air = Air(tries=2)
    monkeypatch.setattr(link, 'PROTOCOL', draft.PROTOCOL - 1)
    air.ends[0].session.call('K1ABC', 'N0CALL-5')
    air.run(lambda: any('version 12' in line for line in air.ends[1].said), 30)
    assert not air.ends[1].keyed


def test_only_an_incompatible_answer_to_our_call_counts():
    session = Session(width=2300)
    session.call('K1ABC', 'N0CALL')
    for caller in ('K2ABC', 'K1ABC'):
        payload = link.acceptance(session.peer.session, caller, 500)
        session.heard(Frame('control', payload, 0, transmit.samples(draft.WIDE.control, draft.WIDE),
                            0., 20., 0, None, 2300, True), 0.)
    warning, = [event[1] for event in session.events if event[0] == 'warning']
    assert isinstance(warning, CallAnswer)
    assert warning.startswith('N0CALL answered with Aether HF') and '500 Hz' in warning and '2300 Hz' in warning


def test_a_station_that_falls_silent():
    air = Air()
    caller, called = air.connect()
    air.paths[1].snr_db = air.paths[0].snr_db = -60.
    caller.session.write(b'anyone?')
    air.run(lambda: not caller.session.active and not called.session.active, 400)


def test_two_slow_computers_still_connect():
    air = Air(compress=False)
    for end in air.ends:
        end.behind = 3.
    caller, called = air.connect(200)
    body = noise(1200)
    called.session.write(body)
    caller.session.write(body)
    air.run(lambda: caller.received == body == called.received, 60)
    # Neither talks over an answer it has not read yet, or asks for data it has.
    assert not air.overlaps()
    assert sum(not frame.control for end in air.ends for turn in end.keyed for frame in turn[2]) < 15


def test_a_header_lost_after_the_first_answer_does_not_end_the_contact():
    air = Air(Path(-9., seed=5), Path(-9., seed=6), compress=False)
    caller, called = air.connect(240)
    body, lost = noise(700), []
    called.session.write(body)

    def done():
        answered = any(not frame.control for turn in called.keyed for frame in turn[2])
        if not lost and answered and called.turn is None and caller.turn:
            lost.append(caller.turn.at)
        air.paths[1].snr_db = -60. if lost and air.now <= lost[0] + 3.2 else -9.
        assert called.session.active
        return caller.received == body
    air.run(done, 400)
    assert lost


@pytest.mark.parametrize('compress', [True, False])
def test_what_has_not_gone_can_be_dropped(compress):
    air = Air(compress=compress)
    caller, called = air.connect()
    long = noise(20_000)
    caller.session.write(long)
    air.run(lambda: called.received, 60)
    caller.session.purge()
    caller.session.write(b'the end')
    air.run(lambda: caller.session.outbox.empty, 200)
    assert called.received.endswith(b'the end') and len(called.received) < 12_000
    assert long.startswith(called.received[:-7]) and caller.session.outbox.queued == 0


def test_a_called_station_waits_four_of_the_exchanges_in_use():
    session = Session()
    session.calls, session.listening = ('N0CALL',), True
    ends = 0.

    def hears(kind, payload, tones=False):
        nonlocal ends
        air = None if tones else draft.WIDE
        start, size = ends + 1, transmit.samples(kind, air)
        session.heard(Frame(kind.name, payload, round(start * draft.RATE), size, 0., 20., 0, 0, air and air.width,
                            kind.name == 'control'), start)
        ends = start + size / draft.RATE

    def answers():
        nonlocal ends
        now = ends
        while (turn := session.due(now)) is None:
            now += .05
            assert now < ends + 20
        ends = turn.at + transmit.seconds(turn.frames)
        session.sent(turn.at, ends)

    call = link.connect('K1ABC', 'N0CALL', link.capabilities(2300, compression=False))
    kind = draft.CALLING[2300]
    hears(kind, link.data_frame('CONNECT_REQ', kind.payload, call, session=9))
    answers()
    for _ in range(3):
        ends += 20
        hears(draft.WIDE.control, link.control_frame('HEADER', 9))
        answers()
    assert session.due(ends + 70) is None and session.connected
    session.due(ends + 100)
    assert not session.active


def test_undelivered_bytes_are_told_and_the_goodbye_is_repeated():
    air = Air(compress=False)
    caller, called = air.connect()
    caller.session.write(noise(3000))
    air.paths[1].snr_db = -60.
    caller.session.abort()
    air.run(lambda: not caller.session.active, 400)
    assert any('bytes were not delivered' in line for line in caller.said)
    discs = [frames for *_, frames in caller.keyed
             if frames[0].kind.payload == 7 and link.control(frames[0].payload).kind == 'DISC']
    assert len(discs) == 3


def test_a_station_left_behind_is_told_so():
    air = Air()
    caller, called = air.connect()
    air.run(lambda: len(caller.keyed) > 3, 60)
    called.session.abort()
    assert not called.session.active and caller.session.connected
    air.run(lambda: not caller.session.active, 60)
    *_, (last,) = called.keyed[-1]
    assert link.control(last.payload).kind == 'DISC'


def test_a_slot_is_as_long_as_the_family_an_empty_answer_asks_for():
    session = Session(compress=False)
    session.call('K1ABC', 'N0CALL')
    turn = session.due(1.)
    end = turn.at + transmit.seconds(turn.frames)
    session.sent(turn.at, end)

    def hears(payload):
        at = session._slot.opens
        size = transmit.samples(draft.WIDE.control, draft.WIDE)
        session.heard(Frame('control', payload, round(at * draft.RATE), size, 0., 20., 0, None, 2300, True), at)
        now = at + size / draft.RATE
        while (turn := session.due(now)) is None:
            now += .05
        session.sent(turn.at, turn.at + transmit.seconds(turn.frames))
        return link.control(turn.frames[0].payload).fields

    hears(link.acceptance(session.peer.session, 'K1ABC', 2300, level=0, snr_db=20., compression=False))
    said = hears(link.control_frame('ANSWER', session.peer.session, tones=True, n=1, snr_db=20.))
    assert said['slot_tones'] and said['n'] == 1


def test_unanswered_call_covers_the_scan():
    air = Air(tries=1)
    air.ends[1].session.listening = False
    caller = air.ends[0]
    caller.session.call('K1ABC', 'N0CALL-5', scan_s=54)
    air.run(lambda: not caller.session.active, 90)
    assert air.now >= 54 and len(caller.keyed) > 1
