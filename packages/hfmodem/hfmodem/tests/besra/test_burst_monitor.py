# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Following other stations' Burst links, from the call on or from the middle."""
import numpy as np
import pytest

from hfmodem.besra.burst import wire
from hfmodem.besra.burst.code import stream_code
from hfmodem.besra.burst.formats import SAMPLE_RATE, format_at
from hfmodem.besra.burst.midway import Midway, Sighting, sessions
from hfmodem.besra.burst.monitor import BurstMonitor, _CLOSED_S, _Side
from hfmodem.besra.burst.receiver import Frame, Word

from . import burst_link as links
from .burst_link import burst_link
from .test_burst import TimedAir, close, exchange, pair, payload, run_until
from .test_burst import same_challenges  # noqa: F401
from .test_burst_cipher import FIXED, OFF, install, no_provider, overheard  # noqa: F401


def feed(monitor, audio):
    return [told for at in range(0, len(audio), SAMPLE_RATE)
            for told in monitor.feed(audio[at:at + SAMPLE_RATE].astype(np.float32))]


def said(told):
    return [(t.sender, t.data) for t in told if t.data]


def joined(told):
    [link] = [t for t in told if t.kind == 'midway']
    return link


def test_a_link_heard_from_its_call_on():
    audio, _ = burst_link()
    told = feed(BurstMonitor(), audio)
    assert [t.kind for t in told] == ['offer', 'link', 'data', 'mode', *['data'] * 3, 'closed']
    assert {(t.caller, t.called) for t in told} == {('W9SSJ', 'K7ABC')}
    assert said(told) == [('W9SSJ', b'good evening '), ('K7ABC', b'hello, 73 '),
                          ('W9SSJ', b'and to you '), ('K7ABC', b'see you ')]
    assert 'QPSK 500 Hz, format 14' in told[2].detail and 'bit/s' in told[2].detail
    assert told[-1].detail == 'heard 24 B from W9SSJ, 18 B from K7ABC'


def test_an_answer_is_named_by_the_form_it_was_keyed_in(install):  # noqa: F811
    audio = overheard(OFF, bandwidth=500, lose=(0,))
    heard = []
    feed(BurstMonitor(on_heard=heard.append), audio)
    assert [(h.kind, h.format) for h in heard][:2] == [('offer', 21), ('accept', 23)]


class Listener:
    def __init__(self):
        self.heard = []

    def receive_stream(self, audio):
        self.heard.append(audio)
        return True

    def tick(self, now):
        pass


@pytest.mark.parametrize('width', [500, 1000, 2000])
@pytest.mark.parametrize('na,nb', [(1500, 400), (900, 0), (0, 900)])
def test_the_senders_on_a_link_opened_by_connect(width, na, nb):
    air, a, b, ao, bo = pair(width, air=TimedAir())
    listener = Listener()
    air.join(listener)
    a.connect('K7ABC', 3)
    assert run_until(air, lambda: a.connected and b.connected, 40)
    there, back = payload(na), payload(nb, 1)
    exchange(air, a, b, ao, bo, there, back)
    close(air, a, a, b)

    monitor = BurstMonitor()
    monitor.called(*links.PAIR)
    told = feed(monitor, np.concatenate(listener.heard))
    streams = dict.fromkeys(links.PAIR, b'')
    for sender, data in said(told):
        streams[sender] += data
    assert streams == {'W9SSJ': there, 'K7ABC': back}
    assert [t.detail for t in told if t.kind == 'closed'] == [
        f'heard {na} B from W9SSJ, {nb} B from K7ABC']


@pytest.mark.parametrize('answer,gap,sender', [(True, .5, 'K7ABC'), (False, 3., '')])
def test_after_the_callers_opening_word(answer, gap, sender):
    audio, marks = burst_link(hz=(0., 0.))
    monitor = BurstMonitor((500,))
    feed(monitor, audio[:marks[0]])
    session = monitor._value
    opening = wire.Control(wire.ANSWERING, transmission=0xffff)
    first = links.frame(17, 500, session, wire.pack_control(opening.pack(), session))
    if answer:
        following = audio[marks[1]:marks[2]]
        text = links.TEXT[1][1]
    else:
        text = links.TEXT[0][1]
        raw = wire.pack_data(format_at(14, 500), wire.DataWord(0, text), session)
        following = 6000 * links.frame(14, 500, session, raw)
    told = feed(monitor, np.concatenate((6000 * first, np.zeros(int(gap * SAMPLE_RATE)),
                                         following, np.zeros(SAMPLE_RATE))))
    assert said(told) == [(sender, text)]


@pytest.mark.parametrize('seconds', [3, 20, 40, 60])
def test_another_offer_after_silence_finishes_the_old_link(monkeypatch, seconds):
    pair = links.PAIR
    first, marks = burst_link(turns=((0, b'one'), (0, b'lost'), (0, b'three')))
    monkeypatch.setattr(links, 'PAIR', ('W1AW', 'N0CALL'))
    second, start = burst_link()
    noise = np.random.default_rng(9).normal(0, 900, seconds * SAMPLE_RATE)
    monitor = BurstMonitor((500,))
    audio = np.concatenate((first[:marks[1]], first[marks[2]:marks['closing']], noise,
                            second[start['offer']:start['answer']]))
    told = feed(monitor, audio)
    assert [t.kind for t in told] == ['offer', 'link', 'data', 'offer']
    told += feed(monitor, second[start['answer']:])
    assert [t.kind for t in told[4:7]] == ['missed', 'data', 'link']
    told.sort(key=lambda t: t.at)
    assert said(told) == [(pair[0], b'one'), (pair[0], b'three'),
                          *((links.PAIR[n], data) for n, data in links.TEXT)]
    assert [t.kind for t in told[:7]] == ['offer', 'link', 'data', 'missed', 'data', 'offer', 'link']
    assert {(t.caller, t.called) for t in told[:5]} == {pair}
    assert {(t.caller, t.called) for t in told[5:]} == {links.PAIR}
    assert told[-1].kind == 'closed'


def test_the_same_pair_can_offer_again_without_waiting(monkeypatch):
    audio, marks = burst_link(turns=((0, b'again'),))
    mark = wire.mark
    with monkeypatch.context() as patch:
        patch.setattr(wire, 'mark', lambda b: mark(b'next' if b == b'abcd' else b))
        second, _ = burst_link(turns=((0, b'again'),))
    monitor = BurstMonitor((500,))
    told = feed(monitor, audio[:marks['closing']])
    stream, until = monitor._stream, monitor._until
    assert not feed(monitor, audio[:marks[0]])
    assert monitor._stream is stream and monitor._until == until
    told += feed(monitor, second)
    assert [t.kind for t in told] == ['offer', 'link', 'data'] * 2 + ['mode', 'closed']
    assert said(told) == [(links.PAIR[0], b'again')] * 2
    assert told[1].session != told[4].session


def test_a_link_resumes_under_its_own_names_after_another_closes(monkeypatch):
    pair = links.PAIR
    first, marks = burst_link()
    monkeypatch.setattr(links, 'PAIR', ('W1AW', 'N0CALL'))
    second, _ = burst_link(1000, hz=(-7., -2.))
    told = feed(BurstMonitor((500, 1000)), np.concatenate((first[:marks[2]], second,
                                                          first[marks[2]:])))
    assert [(t.caller, t.called) for t in told if t.kind == 'link'] == [pair, links.PAIR]
    assert [(t.caller, t.called) for t in told if t.kind == 'closed'] == [links.PAIR, pair]
    for calls in (pair, links.PAIR):
        lines = [t for t in told if (t.caller, t.called) == calls and t.session]
        assert len({t.session for t in lines}) == 1
        assert said(lines) == [(calls[n], data) for n, data in links.TEXT]


def test_an_unanswered_offer_leaves_the_link_alone(monkeypatch):
    pair = links.PAIR
    first, marks = burst_link()
    monkeypatch.setattr(links, 'PAIR', ('W1AW', 'N0CALL'))
    other, start = burst_link(1000, turns=(), hz=(-9., 0.))
    monitor = BurstMonitor((500, 1000))
    told = feed(monitor, first[:marks[1]])
    stream, hz = monitor._stream, monitor._hz
    monitor.called(*links.PAIR)
    [offer] = feed(monitor, other[:start['answer']])
    assert (offer.kind, offer.caller, offer.called, offer.session) == ('offer', *links.PAIR, 0)
    assert abs(offer.hz + 9) < 1
    assert monitor._stream is stream and monitor._width == 500 and monitor._hz == hz
    told += feed(monitor, first[marks[1]:marks[2]])
    monitor.called(*links.PAIR, at=marks[1])
    assert not feed(monitor, np.zeros(20 * SAMPLE_RATE))
    assert monitor._stream is stream
    told += feed(monitor, first[marks[2]:])
    assert {(t.caller, t.called) for t in told} == {pair}
    assert {t.session for t in told[1:]} == {told[1].session}
    assert said(told) == [(pair[n], data) for n, data in links.TEXT]
    assert told[-1].kind == 'closed'


@pytest.mark.parametrize('heard', ['request', 'offer'])
def test_a_link_without_its_answer_is_found_soon_after_a_cut(monkeypatch, heard):
    first, marks = burst_link(turns=links.TEXT[:1])
    monkeypatch.setattr(links, 'PAIR', ('W1AW', 'N0CALL'))
    other, start = burst_link()
    monitor = BurstMonitor((500,))
    feed(monitor, first[:marks['closing']])
    at = monitor._at
    if heard == 'request':
        feed(monitor, np.zeros(12 * SAMPLE_RATE))
        monitor.called(*links.PAIR, at=at)
    else:
        feed(monitor, other[:start['answer']])
    feed(monitor, np.zeros(at + 20 * SAMPLE_RATE - monitor._at))
    told = feed(monitor, other[start[0] - 3000:])
    assert joined(told).at < at + 21 * SAMPLE_RATE
    assert said(told) == [('station A' if n == 0 else 'station B', data) for n, data in links.TEXT]
    assert told[-1].kind == 'closed'


def test_a_neighbours_request_and_an_old_request_leave_a_live_link_alone():
    audio, marks = burst_link(turns=links.TEXT[:2])
    monitor = BurstMonitor((500,))
    told = feed(monitor, audio[:marks[1]])
    stream = monitor._stream
    assert stream is not None
    monitor.called('W1AW', 'N0CALL')
    monitor.called(*links.PAIR, at=0)
    assert monitor._stream is stream
    told += feed(monitor, audio[marks[1]:])
    assert said(told) == [(links.PAIR[n], data) for n, data in links.TEXT[:2]]
    assert told[-1].kind == 'closed'


@pytest.mark.parametrize('pair,calls,delay', [
    (links.PAIR, links.PAIR[::-1], 0), (('', ''), links.PAIR, 0),
    (links.PAIR, ('W1AW', 'N0CALL'), 31)])
def test_a_request_ends_the_watch_at_its_place_in_the_recording(pair, calls, delay):
    monitor = BurstMonitor((500,))
    monitor._pair, monitor._width = pair, 500
    monitor._begin(77, 0)
    at = (delay + 1) * SAMPLE_RATE
    monitor.called(*calls, at=at)
    monitor.feed(np.zeros(at + int(_CLOSED_S * SAMPLE_RATE) - 1, np.float32))
    assert monitor._stream is not None
    monitor.feed(np.zeros(2, np.float32))
    assert monitor._stream is None


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_a_link_joined_midway_is_read_without_its_names(width):
    audio, marks = burst_link(width)
    told = feed(BurstMonitor(), audio[marks[1] - 3000:])
    assert joined(told).text == f'Burst link heard midway, {width} Hz: only its call names the stations'
    assert not any(t.caller or t.called for t in told)
    assert said(told) == [('station A', b'hello, 73 '), ('station B', b'and to you '),
                          ('station A', b'see you ')]
    assert told[-1].kind == 'closed'


def test_a_real_exchange_joined_midway(install):  # noqa: F811
    audio = overheard(OFF, bandwidth=500, verb='burst_connect')
    start = next(t.at for t in feed(BurstMonitor(), audio) if t.kind == 'link') + 5 * SAMPLE_RATE
    told = feed(BurstMonitor(), audio[int(start):])
    streams = {}
    for sender, data in said(told):
        streams[sender] = streams.get(sender, b'') + data
    assert sorted(streams) == ['station A', 'station B']
    assert sorted(s[-8:] for s in streams.values()) == [b'and back', b'r to you']


def test_an_encrypted_exchange_joined_midway_is_listed_as_encrypted(install):  # noqa: F811
    install(FIXED)
    audio = overheard(FIXED, bandwidth=500, verb='burst_connect')
    told = feed(BurstMonitor(), audio[len(audio) // 3:])
    assert joined(told) and any(t.kind == 'encrypted' for t in told) and not said(told)


@pytest.mark.parametrize('offer', [False, True], ids=['request', 'offer'])
def test_only_the_answer_ties_a_pair_to_a_link(monkeypatch, offer):
    pair = links.PAIR
    audio, marks = burst_link(turns=links.TEXT[:1])
    monkeypatch.setattr(links, 'PAIR', ('W1AW', 'N0CALL'))
    other, start = burst_link(turns=())
    for answered in (True, False):
        monitor = BurstMonitor((500,))
        if answered:
            monitor.called(*pair)
            feed(monitor, audio[marks['answer'] - 3000:marks[0]])
        monitor.called(*links.PAIR)
        if offer:
            [heard] = feed(monitor, other[:start['answer']])
            assert heard.kind == 'offer' and (heard.caller, heard.called) == links.PAIR
        told = feed(monitor, audio[marks[0] - 3000:])
        names = pair if answered else ('', '')
        assert (joined(told).caller, joined(told).called) == names
        assert {(t.caller, t.called) for t in told} == {names}
        assert said(told) == [(names[0] or 'station A', b'good evening ')]


def test_a_neighbour_bounds_the_work_of_naming_but_leaves_the_centre_readable(monkeypatch):
    neighbour, _ = burst_link(hz=(550., 556.))
    audio, marks = burst_link()
    monitor = BurstMonitor()
    tried = []
    name = Midway._name

    def count(ear, look):
        tried.append(monitor._at)
        return name(ear, look)

    monkeypatch.setattr(Midway, '_name', count)
    half = SAMPLE_RATE // 2
    for at in range(0, 12 * SAMPLE_RATE, half):
        assert not monitor.feed(neighbour[at:at + half])
    centre = audio[marks[0] - 3000:]
    told = feed(monitor, centre + neighbour[-len(centre):])
    assert joined(told).at < 13 * SAMPLE_RATE
    assert said(told) == [('station A' if n == 0 else 'station B', data) for n, data in links.TEXT]
    assert told[-1].kind == 'closed'
    assert all(b - a >= 2 * SAMPLE_RATE for a, b in zip(tried, tried[1:])), tried


@pytest.mark.parametrize('stations,names', [
    (('N0CALL', 'K7ABC', 'W1AW', 'W9SSJ'), ('W9SSJ', 'K7ABC')), (('N0CALL', 'K7ABC'), ('', ''))])
def test_an_answer_gives_the_names_to_whoever_has_both_stations_listed(stations, names):
    audio, marks = burst_link()
    told = feed(BurstMonitor(stations=stations), audio[marks['answer'] - 3000:])
    assert (joined(told).caller, joined(told).called) == names


@pytest.mark.parametrize('hz,sender', [(0., ''), (-2.9, 'K7ABC')])
def test_the_frequency_tells_who_sends_after_missed_turns(hz, sender):
    turns = (0, b'one'), (0, bytes(150)), (1, bytes(150)), (1, b'two')
    audio, marks = burst_link(turns=turns, hz=(0., hz))
    audio[marks[1]:marks[3]] = np.random.default_rng(2).normal(0, 900, marks[3] - marks[1])
    told = feed(BurstMonitor(), audio)
    assert said(told) == [('W9SSJ', b'one'), (sender, b'two')]


def test_every_session_value_is_in_one_training_class_and_a_control_word_gives_it():
    audio, marks = burst_link()
    ear, seen = Midway(), []
    for at in range(marks[0] - 3000, len(audio), SAMPLE_RATE):
        seen += ear.push(audio[at:at + SAMPLE_RATE], at)
    assert len({s.session for s in seen}) == 1
    assert sum(s.body is not None for s in seen) >= 5
    assert sum(len(sessions(n)) for n in range(4096)) == 65535


def test_a_heading_read_twice_without_its_words_is_told_once():
    audio, marks = burst_link()
    for n in (0, 1, 2, 3):
        # What follows the first control word's heading, up to the next frame, is lost.
        at = marks[n] + 17 * 572
        audio[at:marks.get(n + 1, marks['closing'])] = 0
    audio = audio[marks[0] - 3000:marks['closing']]
    audio = audio + np.random.default_rng(4).normal(0, 900, len(audio))
    [told] = feed(BurstMonitor(), audio)
    assert told.kind == 'unread' and '500 Hz, format 17' in told.detail and not told.sender


def test_an_offer_heard_again_is_not_a_link():
    monitor = BurstMonitor((500,))
    call = wire.pack_control(wire.pack_burst_call('W9SSJ', 'K7ABC', wire.mark(b'abcd'), 0x85),
                             wire.CALLING)
    monitor._sight(Sighting(500, wire.CALLING, Frame(format_at(21, 500), 0, 0., 0., 1), call))
    assert monitor._stream is None and not monitor.feed(np.zeros(SAMPLE_RATE, np.float32))


def test_a_sender_is_unsure_after_data_that_was_not_read():
    monitor = BurstMonitor((500,))
    monitor._pair, monitor._width = ('W9SSJ', 'K7ABC'), 500
    monitor._begin(77, 0)

    def turn(at, payload=None, kind=wire.ANSWERING, received=0):
        for fid, body in ((17, wire.pack_control(wire.Control(kind, in_order=received).pack(), 77)),
                          (14, payload)):
            fmt = format_at(fid, 500)
            frame = Frame(fmt, fid, at, 0., 1, end=at + 9e3)
            if fid == 14 and body:
                body = wire.pack_data(fmt, wire.DataWord(0, body), 77)
            frame.words = [Word(0, body, np.zeros(fmt.n))]
            for what in ('begin', 'words', 'end'):
                monitor._follow(what, frame, frame.words)
        monitor._follow('over', frame, [])

    turn(0, b'one')
    assert monitor._named
    turn(20000)
    turn(40000)
    assert not monitor._named


def test_a_repeated_word_is_read_from_two_copies_that_fail_alone():
    fmt = format_at(14, 500)
    raw = wire.pack_data(fmt, wire.DataWord(0, b'twice'), 77)
    sent = 1 - 2. * stream_code(fmt.k, fmt.n).encode(wire.word_bits(raw))
    rng = np.random.default_rng(6)

    def copies(again):
        monitor = BurstMonitor((500,))
        monitor._pair, monitor._width = ('W9SSJ', 'K7ABC'), 500
        monitor._begin(77, 0)
        for value in (fmt.id, fmt.id | again << 17):
            soft = 1.1 * (.55 * sent + rng.normal(0, 1, len(sent)))
            frame = Frame(fmt, value, 0., 0., 1, end=9e4)
            frame.words = [Word(0, None, soft)]
            for what, words in (('begin', []), ('words', frame.words), ('end', []), ('over', [])):
                monitor._follow(what, frame, words)
        return [told.data for told in monitor._lines]

    assert copies(1) == [b'twice']
    assert copies(0) == []


def test_what_is_kept_is_bounded():
    side = _Side()
    for _ in range(40):
        side.add(wire.DataWord(side.end, bytes(5000)))
        side.take()
    side.skip(1 << 23)
    assert side.end == 200000 + (1 << 23) and len(side.tail) == 1 << 16
    monitor = BurstMonitor((500,))
    for n in range(500):
        monitor.called(f'W{n % 10}A{n:03}', 'K7ABC')
    feed(monitor, np.random.default_rng(3).normal(0, 1000, 60 * SAMPLE_RATE))
    assert len(monitor._stations) == 100 and len(monitor._recent) == 40 * SAMPLE_RATE
    assert len(monitor._midway._x) < 6 * SAMPLE_RATE


def test_noise_and_keyed_tones_are_no_burst():
    rng = np.random.default_rng(3)
    n = np.arange(90 * SAMPLE_RATE)
    keyed = np.sin(2 * np.pi * np.cumsum(1500 + 100 * (n // 1200 % 4)) / SAMPLE_RATE)
    for audio in (rng.normal(0, 1000, len(n)), 4000 * keyed + rng.normal(0, 300, len(n))):
        assert feed(BurstMonitor(), audio) == []
