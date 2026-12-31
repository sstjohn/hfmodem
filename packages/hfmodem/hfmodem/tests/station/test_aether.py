# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two Aether HF lanes joined at their sound cards, one clock moving both."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core.audio import StreamChunk
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.kite import draft, link, transmit
from hfmodem.station.aether import Runtime

BLOCK = 4800


class Arbiter:
    """One contact, as the station's arbiter keeps it."""

    def __init__(self):
        self.held, self.closings, self.elsewhere = None, [], False
        self.receive_boundary = (0, 0)
        self.identity = SimpleNamespace(mode='none')

    def claim_contact(self, protocol, token, **_):
        if self.elsewhere:
            return None
        self.held = self.held or object()
        return self.held

    def release_contact(self, protocol, token, *, peer_closed=None):
        assert token is self.held
        self.held = None
        self.closings.append(peer_closed)       # who ended it decides whose ID goes first


class Program:
    """Whatever a lane tells the program attached to it."""

    def __init__(self, runtime, **who):
        self.modem, self.said, self.data = runtime.modem_factory(**who), [], b''
        self.modem.start(self)

    def modem_data_received(self, blob):
        self.data += blob

    def __getattr__(self, name):
        if not name.startswith('modem_'):
            raise AttributeError(name)
        return lambda *args, **_: self.said.append((name.removeprefix('modem_'), *args))

    def told(self, name):
        return [what[1:] for what in self.said if what[0] == name]


class Lane:
    def __init__(self, band):
        self.band, self.arbiter, self.refusals, self.refuse = band, Arbiter(), [], False
        ptt = SimpleNamespace(settle_s=.05)
        self.station = SimpleNamespace(audio=band, arbiter=self.arbiter,
                                       cfg=SimpleNamespace(rig=SimpleNamespace(ptt=ptt, max_key_s=60)))
        self.runtime = Runtime(self)

    def emit(self, audio, bandwidth, *, at, responding, on_ptt, **_):
        if self.refuse:
            self.refusals.append('the operator stopped it')
            return None
        begin = self.band.now + 9600 if at is None else at
        assert begin >= self.band.now
        on_ptt(True)
        self.band.play(self, begin, audio)
        on_ptt(False)
        return begin + len(audio)


class Band:
    def __init__(self):
        self.now, self.noise, self.rng = 0, .002, np.random.default_rng(1)
        self.lanes = [Lane(self), Lane(self)]

    def sample_now(self):
        return self.now

    def play(self, sender, begin, audio):
        size = -(-(begin + len(audio) - self.now) // BLOCK) * BLOCK
        wave = np.zeros(size)
        wave[begin - self.now:begin - self.now + len(audio)] = .2 * audio
        self._pass(wave, sender)

    def _pass(self, wave, sender=None):
        for lane in self.lanes:
            heard = (0 if lane is sender else wave) + self.rng.normal(0, self.noise, len(wave))
            lane.runtime.feed(StreamChunk(self.now, heard.astype(np.float32), (), ()))
        self.now += len(wave)

    def run(self, until, limit_s=60):
        end = self.now + limit_s * CARD_RATE_HZ
        while not until():
            assert self.now < end, [lane.runtime.session.state for lane in self.lanes]
            self._pass(np.zeros(BLOCK))
            for lane in self.lanes:
                lane.runtime.step()


@pytest.fixture
def band():
    return Band()


def attach(band, **who):
    here, there = band.lanes
    caller, called = Program(here.runtime), Program(there.runtime, **who)
    for program, call in ((caller, 'K1ABC'), (called, 'N0CALL-5')):
        program.modem.set_mycall([call])
        program.modem.set_bandwidth('500')
    called.modem.set_listen(True)
    return caller, called


def test_a_contact_holds_the_station_until_it_is_over(band):
    here, there = (lane.arbiter for lane in band.lanes)
    caller, called = attach(band, authority='chat', fence=object())
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('connected') and called.told('connected'))
    assert caller.told('connected') == called.told('connected') == [('K1ABC', 'N0CALL-5', '500')]
    assert here.held and there.held and caller.told('snr')[0][0] > 10
    room = caller.modem.room
    caller.modem.transmit(b'BBS\r')
    assert caller.modem.room == room - 4
    called.modem.transmit(b'Welcome.\r')
    band.run(lambda: called.data == b'BBS\r' and caller.data == b'Welcome.\r')
    called.modem.disconnect()
    band.run(lambda: not here.held and not there.held)
    assert caller.told('disconnected') == called.told('disconnected') == [()]
    for program, way in ((caller, 'rx'), (called, 'tx')):
        assert any(w == way and ' ack=4' in line for w, line in program.told('told')), program.told('told')
    assert caller.told('over') == called.told('over') == [(True, 0)]
    assert (here.closings, there.closings) == ([False], [True])     # the caller sends the DISC, whoever asked
    ptt = [on for on, in caller.told('ptt')]
    assert ptt and ptt == [True, False] * (len(ptt) // 2)
    caller.modem.transmit(b'too late')
    assert caller.modem.room == room


def test_a_station_in_another_contact_does_not_answer_or_call(band):
    caller, called = attach(band)
    band.lanes[1].arbiter.elsewhere = True
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('disconnected'), 150)
    assert not called.told('connected') and not called.told('ptt')
    with pytest.raises(ValueError, match='another contact'):
        called.modem.connect('N0CALL-5', 'K1ABC')


def test_a_refused_transmission_loses_its_slot_and_no_more(band):
    caller, called = attach(band)
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('connected') and called.told('connected'))
    band.lanes[0].refuse = True
    caller.modem.transmit(b'still here\r')
    band.run(lambda: band.lanes[0].refusals)
    band.lanes[0].refuse = False
    band.run(lambda: called.data == b'still here\r')


def test_one_program_at_a_time(band):
    runtime = band.lanes[0].runtime
    first = Program(runtime)
    with pytest.raises(ConnectionAbortedError):
        runtime.modem_factory()
    first.modem.stop()
    second = Program(runtime)
    with pytest.raises(ConnectionAbortedError):
        first.modem.transmit(b'x')
    with pytest.raises(ConnectionAbortedError):
        second.modem.transmit(bytes(70_000))


def test_a_beacon_says_who_and_whether_they_answer(band):
    band.noise = .04
    caller, called = attach(band)
    called.modem.send_beacon('')
    band.lanes[1].runtime.step()
    assert not called.told('ptt')                  # nothing says yet that the channel is clear
    band.run(lambda: caller.told('cqframe'))
    (call, width, snr_db), = caller.told('cqframe')
    assert (call, width) == ('N0CALL-5', '500') and snr_db > 5
    assert len(band.lanes[1].arbiter.closings) == 1


def test_a_beacon_waits_for_a_clear_channel_unless_forced(band, monkeypatch):
    band.noise = .04
    caller, called = attach(band)
    quiet = band.rng.normal
    monkeypatch.setattr(band, 'rng', SimpleNamespace(normal=lambda mean, width, size: quiet(mean, width, size)
                                                     + .2 * np.sin(2 * np.pi * 1500 / CARD_RATE_HZ * np.arange(size))))
    called.modem.send_beacon('')
    for _ in range(620):
        band._pass(np.zeros(BLOCK))
        band.lanes[1].runtime.step()
    assert not called.told('ptt') and band.lanes[1].runtime._beacon is None
    called.modem.send_beacon('', force=True)
    band.lanes[1].runtime.step()
    assert called.told('ptt') == [(True,), (False,)]


def test_each_transmission_and_the_close_have_their_line(band):
    caller, called = attach(band)
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('connected') and called.told('connected'))
    text = bytes(range(256)) * 2
    called.modem.transmit(text)
    band.run(lambda: caller.data == text)
    caller.modem.disconnect()
    band.run(lambda: caller.told('disconnected') and called.told('disconnected'))
    said, theirs = caller.told('told'), called.told('told')
    assert said[0][0] == 'tx' and said[0][1].startswith('call N0CALL-5, ')
    assert any(way == 'rx' and what.startswith('accepts the call, ') for way, what in said)
    data = [what for way, what in said if way == 'rx' and what.startswith('data, ')]
    assert sum(int(what.split(' byte')[0].rsplit(' ', 1)[1]) for what in data if ' byte' in what) == len(text)
    assert any(way == 'rx' and 'parts arrived' in what for way, what in theirs)
    assert said[-1] == ('link', 'closed by us') and theirs[-1] == ('link', 'closed by K1ABC')
    assert len([way for way, _ in said if way == 'tx']) == len([on for on, in caller.told('ptt') if on])


def test_an_unanswered_call_says_so(band):
    caller, called = attach(band)
    called.modem.set_listen(False)
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('disconnected'), 150)
    said = caller.told('told')
    calls = [what for way, what in said if way == 'tx']
    assert all(what.startswith('call N0CALL-5, ') for what in calls)
    assert [what for way, what in said if way == 'rx'] == ['no answer to our call'] * len(calls)


def test_a_call_is_not_repeated_over_a_frame_that_has_begun(band):
    caller, called = attach(band)
    called.modem.set_listen(False)
    caller.modem.connect('K1ABC', 'N0CALL-5')
    keyed, play = [], band.play

    def record(sender, begin, audio):
        keyed.append((begin, begin + len(audio)))
        play(sender, begin, audio)
    band.play = record
    band.run(lambda: len(keyed) == 2)
    quiet = keyed[1][0] - keyed[0][1]
    frame = transmit.audio((transmit.Frame(draft.TONE_KINDS[0], link.control_frame('DISC', 4), 0, None),), CARD_RATE_HZ)
    began = keyed[1][1] + quiet - round(.8 * CARD_RATE_HZ)
    other = np.zeros(began + len(frame) + 60 * CARD_RATE_HZ)
    other[began:began + len(frame)] = .02 * frame
    passing = band._pass

    def with_other(wave, sender=None):
        passing(wave + other[band.now:band.now + len(wave)] if sender is None else wave, sender)
    band._pass = with_other
    band.run(lambda: len(keyed) == 3)
    assert began + len(frame) <= keyed[2][0] <= began + len(frame) + 8 * CARD_RATE_HZ


@pytest.mark.parametrize('compress', [False, True])
def test_progress_when_a_part_and_an_answer_are_lost(band, monkeypatch, compress):
    from hfmodem.kite.receiver import Frame

    caller, called = attach(band)
    if not compress:
        caller.modem.set_compression('OFF')
    here, there = (lane.runtime for lane in band.lanes)
    here.session.longest_s = 29.
    data = band.rng.bytes(768)
    sent, arrived, reports = [], {}, []

    def carry(sender, peer, frames, at):
        start = at
        for i, frame in enumerate(frames):
            said = link.read(frame)
            size = transmit.samples(frame.kind, frame.air)
            end = start + size / draft.RATE
            lost = False
            if said.kind == 'DATA':
                sent.append(said.seq)
                lost = len(sent) == 2
                if not lost:
                    arrived[said.seq] = len(said.body)
            elif said.kind == 'ANSWER' and sent:
                lost = len(reports) == 1
                reports.append(None if lost else len(called.data) if compress else sum(arrived.values()))
            if not lost:
                peer.session.heard(Frame(frame.kind.name, frame.payload, round(start * draft.RATE), size,
                                         0., -11. if sender is here else -14., frame.version,
                                         min(3, len(frames) - i - 1), frame.air and frame.air.width,
                                         frame.control), start)
            start = end
        band.now = round(start * CARD_RATE_HZ)
        return start

    for sender, peer in ((here, there), (there, here)):
        monkeypatch.setattr(sender, '_emit', lambda frames, at, s=sender, p=peer: carry(s, p, frames, at))
    caller.modem.connect('K1ABC', 'N0CALL-5')
    for _ in range(20000):
        band.now += BLOCK
        here.step()
        there.step()
        if caller.told('connected') and not here.transfer.written:
            caller.modem.transmit(data)
        if here.transfer.confirmed == len(data):
            break
    assert called.data == data and sent.count(sent[1]) >= 3
    lines = [text for way, text in caller.told('told') if way == 'rx' and 'bytes confirmed' in text]
    counts = [int(line.split(' of 768 bytes')[0].split()[-1]) for line in lines]
    assert counts == [n for n in reports if n is not None]
    assert 'bit/s' in lines[0] and 'left' in lines[0] and '768 of 768 bytes confirmed, 100%' in lines[-1]
    assert any('768 bytes received' in text for _, text in called.told('told'))


def test_mail_call_gives_the_scan_to_the_caller(band):
    from hfmodem.station import mail_call
    caller, _ = attach(band)
    mail_call.connect(caller.modem, 'aether', 'K1ABC', 'N0CALL-5', 54)
    assert band.lanes[0].runtime.session._scan_s == 54
