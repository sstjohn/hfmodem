# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The receive audio from the program with the radio to a browser, with a simulated card."""
import json
import os
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import audio_copy, audio_io
from hfmodem.station import web_audio
from hfmodem.station.web_audio import BINS, KIND, OURS, RATE, UNSEEN, Narrow, Picture

from .test_web_chat import ask, console as console, until

FS, BLOCK = 48000, 128


def tone(hz, seconds=1., level=.1):
    return (level * np.sin(2 * np.pi * hz * np.arange(int(seconds * FS)) / FS)).astype(np.float32)


def heard(data):
    """The samples a mu-law message holds."""
    y = np.frombuffer(data, np.uint8) / 127.5 - 1
    return np.sign(y) * (256 ** np.abs(y) - 1) / 255


class Card:
    """A program with the radio: blocks in real time, each timed on its way into the copy."""

    def __init__(self, hz=1000.):
        self.copy = audio_copy.offer()
        self.air, self.n0, self.cost, self.stop = tone(hz), 0, [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        began = time.monotonic()
        while not self.stop.is_set():
            at = self.n0 % len(self.air)
            block = self.air[at:at + BLOCK]
            before = time.perf_counter()
            self.copy.block(self.n0, block)
            self.cost.append(time.perf_counter() - before)
            self.n0 += BLOCK
            time.sleep(max(0, began + self.n0 / FS - time.monotonic()))

    def close(self):
        self.stop.set()
        self.thread.join()
        audio_copy.withdraw()


@pytest.fixture
def card():
    card = Card()
    yield card
    card.close()


@pytest.fixture
def station(console):
    console._station = NS(radio=lambda: None, look_for_holder=lambda: None, cfg=NS(selected_rig='ft891'),
                          sessions=NS(expire=lambda: None))
    console.audio = web_audio.WebAudio(console)
    console.mount(web_audio.PREFIX, console.audio.handle)
    yield console
    console._station = None


class Browser:
    def __init__(self, service, **wants):
        self.socket = socket.create_connection(('127.0.0.1', service.port), timeout=5)
        host = f'127.0.0.1:{service.port}'
        self.socket.sendall((f'GET /receive HTTP/1.1\r\nHost: {host}\r\nOrigin: http://{host}\r\nUpgrade: websocket\r\n'
                             f'Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n'
                             f'Cookie: {service.web.cookie().split(";")[0]}\r\n\r\n').encode())
        self.stream = self.socket.makefile('rb')
        assert self.stream.readline() == b'HTTP/1.1 101 Switching Protocols\r\n'
        head = [line.strip() for line in iter(self.stream.readline, b'\r\n')]
        assert b'Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=' in head
        body, mask = json.dumps(wants).encode(), os.urandom(4)
        self.socket.sendall(bytes([0x81, 0x80 | len(body)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(body)))

    def message(self):
        head, size = self.stream.read(2)
        if size == 126:
            size, = struct.unpack('>H', self.stream.read(2))
        body = self.stream.read(size)
        return json.loads(body) if head == 0x81 else body

    def next(self, kind):
        """The next state, or the (source, flags, index, data) of the next sound or row."""
        while True:
            message = self.message()
            if isinstance(message, dict):
                if kind == 'state':
                    return message
            elif message[:1] == {'sound': b'S', 'row': b'W'}.get(kind):
                return *KIND.unpack_from(message)[1:], message[KIND.size:]

    def state(self, state):
        while (found := self.next('state'))['state'] != state:
            pass
        return found

    def close(self):
        self.stream.close()
        self.socket.close()


def test_a_browser_hears_and_sees_what_the_card_captures(station, card, monkeypatch):
    monkeypatch.setattr(audio_copy, 'dial_hz', 7_105_000)
    station.web.state = dict(mode='vara', dial_hz=7_105_000, calling_hz=7_105_000, slot_width_hz=500,
                             slots=((1, 7_105_750), (11, 7_104_250), (5, 7_108_750)))
    time.sleep(.3)
    assert not card.copy._blocks and station.audio._thread is None
    browser = Browser(station, sound=True, rows=True)
    state = browser.state('on')
    assert state['dial_hz'] == 7_105_000 and state['band'] == dict(mode='vara', low=1080., high=1870.)
    assert [(slot['name'], slot['hz']) for slot in state['slots']] == [
        ('calling', 1500), ('slot 1', 2250), ('slot 11', 750)]
    source, flags, index, data = browser.next('sound')
    parts = [data]
    for _ in range(8):
        again, _, at, data = browser.next('sound')
        assert (again, at) == (source, index + sum(map(len, parts)))
        parts.append(data)
    samples = heard(b''.join(parts))
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    assert abs(np.argmax(spectrum) * RATE / len(samples) - 1000) < 5
    assert samples[200:].std() == pytest.approx(.1 / 2 ** .5, rel=.05)
    _, flags, _, row = browser.next('row')
    levels = np.frombuffer(row, np.uint8) / 2 - 130
    assert flags == 0 and len(levels) == BINS and abs(np.argmax(levels) - 1000 / (RATE / 2048)) <= 2
    assert levels.max() == pytest.approx(-20, abs=1)
    browser.close()
    until(lambda: station.audio._thread is None)
    until(lambda: not card.copy._asked)


def test_a_stalled_browser_delays_neither_the_card_nor_another_browser(station, card):
    stalled = Browser(station, sound=True, rows=True)
    reading = Browser(station, sound=True, rows=True)
    until(lambda: len(station.audio._listeners) == 2)
    reading.next('sound')
    _, _, index, data = reading.next('sound')
    began, first, card.cost = time.monotonic(), index, []
    while time.monotonic() < began + 6:
        expected = index + len(data)
        _, _, index, data = reading.next('sound')
        assert index == expected
    assert (index - first) / RATE == pytest.approx(time.monotonic() - began, abs=.5)
    assert np.percentile(card.cost, 99) < 5e-4
    assert all(len(who.waiting) <= web_audio.BEHIND for who in station.audio._listeners)
    stalled.close()
    until(lambda: len(station.audio._listeners) == 1)
    reading.close()


def test_a_browser_that_never_reads_is_let_go(station, card, monkeypatch):
    monkeypatch.setattr(web_audio, 'WRITE_S', .3)
    stalled = Browser(station, sound=True, rows=True)
    until(lambda: station.audio._listeners)
    who, = station.audio._listeners
    # The system holds some seconds' worth for it first; that is made here.
    for _ in range(400):
        who.give(bytes(8000))
        time.sleep(.002)
        assert len(who.waiting) <= web_audio.BEHIND
    until(lambda: not station.audio._listeners)
    stalled.close()


def test_only_the_page_itself_can_listen(station, card):
    host = f'127.0.0.1:{station.port}'
    upgrade = {'Upgrade': 'websocket', 'Connection': 'Upgrade', 'Sec-WebSocket-Key': 'x'}
    assert ask(station, 'GET', '/receive', cookie=False, Origin=f'http://{host}', **upgrade)[0] == 403
    assert ask(station, 'GET', '/receive', Origin='http://elsewhere.example', **upgrade)[0] == 403
    assert ask(station, 'GET', '/receive', Origin='null', **upgrade)[0] == 403
    assert ask(station, 'GET', '/receive', **upgrade)[0] == 403
    assert ask(station, 'GET', '/receive', Origin=f'http://{host}')[0] == 426
    assert ask(station, 'POST', '/receive/monitor', {}, Origin='http://elsewhere.example')[0] == 403
    assert not station.audio._listeners and not card.copy._asked


def test_a_program_that_has_not_the_token_gets_no_audio(card):
    until(audio_copy.announced)
    offer, = audio_copy.announced()
    if os.name == 'posix':
        assert audio_copy.announcement(offer['tag']).stat().st_mode & 0o777 == 0o600
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
        other.settimeout(.5)
        other.sendto(b'x' * 32, ('127.0.0.1', offer['port']))
        with pytest.raises(TimeoutError):
            other.recv(1 << 16)
    assert not card.copy._asked


def test_with_no_program_the_page_is_told_and_can_start_the_monitor(station):
    browser = Browser(station, sound=True)
    assert browser.next('state')['state'] == 'off'
    station._station.radio = lambda: dict(pid=1, kind='console', operation='tune', here=False)
    assert browser.state('silent')['who'] == 'tune'
    browser.close()
    until(lambda: station.audio._thread is None)
    asked = []
    station.run = NS(start=lambda words, what: asked.append((words, what)))
    assert ask(station, 'POST', '/receive/monitor', {})[0] == 202
    assert asked == [(['monitor'], 'Monitor')]
    station.run = NS(start=lambda *_: 'a chat is running')
    assert ask(station, 'POST', '/receive/monitor', {})[0] == 409


def test_the_next_program_with_the_radio_is_followed(station, card):
    browser = Browser(station, sound=True)
    source, *_ = browser.next('sound')
    card.close()
    until(lambda: not audio_copy.announced())
    browser.state('off')
    other = Card(1500.)
    try:
        assert browser.next('sound')[0] == source + 1
    finally:
        other.close()
    browser.close()


def test_one_browser_too_many_is_told_so(station, card):
    browsers = [Browser(station, sound=True) for _ in range(web_audio.LISTENERS)]
    until(lambda: len(station.audio._listeners) == web_audio.LISTENERS)
    assert Browser(station, sound=True).next('state') == {'state': 'full', 'most': web_audio.LISTENERS}
    browsers.pop().close()
    until(lambda: len(station.audio._listeners) < web_audio.LISTENERS)
    browsers.append(Browser(station, sound=True))
    browsers[-1].state('on')
    for browser in browsers:
        browser.close()


def test_a_closing_console_ends_every_page(station, card):
    browser = Browser(station, sound=True)
    browser.next('sound')
    station._closed.set()
    with pytest.raises((ValueError, OSError)):
        while True:
            browser.message()


def pcm(samples):
    return (samples * 32767).astype('<i2')


def test_narrowing_leaves_no_seam_and_counts_across_a_gap():
    air = tone(1700, .5) + tone(6000, .5)
    whole, parts, at = Narrow(), Narrow(), 0
    index, expected = whole(1000, air)
    assert index == 167
    found = []
    for size in (128, 1, 2000, 7, 4096, len(air)):
        first, some = parts(1000 + at, air[at:at + size])
        assert first == index + sum(map(len, found))
        found.append(some)
        at += len(air[at:at + size])
    np.testing.assert_allclose(np.concatenate(found), expected, atol=1e-6)
    settled = expected[100:]
    power = np.abs(np.fft.rfft(settled * np.hanning(len(settled))))
    assert power[round(2000 * len(settled) / RATE)] < power.max() / 1000
    assert parts(1000 + at + 6000, air[:600])[0] == -(-(1000 + at + 6000) // 6)


def test_our_transmission_is_marked_and_heard_only_where_the_receiver_carries_it():
    for hears_us in (False, True):
        picture = Picture(1, hears_us)
        sounds, rows = [], []
        for step in range(30):
            sending = 10 <= step < 20
            for kind, message in picture.messages(
                    step * 4800, pcm(tone(1000, .1)), pcm(tone(2000, .1)) if sending else None, sending, sound=True, rows=True):
                if kind == 'sound':
                    sounds.append(step)
                else:
                    rows.append((step, KIND.unpack_from(message)[2],
                                 np.argmax(np.frombuffer(message[KIND.size:], np.uint8))))
        assert set(range(30)) - set(sounds) == (set() if hears_us else set(range(10, 22)))
        assert {flags for step, flags, _ in rows if 10 <= step < 20} == {OURS}
        assert {flags for step, flags, _ in rows if step < 10 or step > 21} == {0}
        assert all(abs(peak - (256 if hears_us else 512)) <= 2 for step, _, peak in rows if 14 <= step < 20)
    picture = Picture(1, False)
    unseen = {KIND.unpack_from(message)[2] for step in range(6) for kind, message in picture.messages(
        step * 4800, np.zeros(4800, '<i2'), None, True, sound=True, rows=True)}
    assert unseen == {OURS | UNSEEN}


def test_blocks_that_were_lost_show_as_a_step_in_the_count():
    copy = audio_copy.AudioCopy()
    copy._asked = {('127.0.0.1', 9): time.monotonic() + 60}
    played = (1, 0, 100, np.ones(28, np.float32), False)
    for n0 in (0, 128, 1000, 1128):
        copy.block(n0, np.zeros(128, np.float32), played if n0 == 1128 else None)
    assert [(start, sending, len(heard), None if sent is None else sent.sum())
            for start, sending, heard, sent in copy._runs()] == [
        (0, False, 256, None), (1000, False, 128, None), (1128, True, 128, 28.)]
    for n0 in range(0, 10_000 * 128, 128):
        copy.block(n0, np.zeros(128, np.float32))
    assert len(copy._blocks) == audio_copy.KEPT
    copy.close()


def test_a_stream_read_through_the_audio_core_is_copied_only_when_asked_for():
    io = audio_io.make(1, 1, FS)
    copy = audio_copy.offer(io)
    try:
        times = NS(inputBufferAdcTime=0., currentTime=0., outputBufferDacTime=0.)
        for asked in (False, True):
            copy._asked = {('127.0.0.1', 9): time.monotonic() + 60} if asked else {}
            audio_io.feed(io, io.frames, np.full((BLOCK, 1), .5, np.float32), np.zeros((BLOCK, 1), np.float32),
                          times, NS(), 0.)
            (n0, *_, capture, _), = audio_io.blocks(io)
            assert len(copy._blocks) == asked
        assert copy._blocks[0][0] == n0 == BLOCK and copy._blocks[0][1] is capture
        audio_copy.withdraw(object())
        assert audio_copy.offered is copy
    finally:
        audio_copy.withdraw(io)
    assert audio_copy.offered is None


def listening(offer):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.connect(('127.0.0.1', offer['port']))
    sock.settimeout(1)
    sock.send(offer['token'].encode())
    return sock


def test_a_capture_with_nobody_listening_needs_no_copy(monkeypatch):
    mine, others = object(), object()
    samples = np.zeros(BLOCK, np.float32)
    audio_copy.captured(mine, samples)
    monkeypatch.setattr(audio_copy, 'AudioCopy', lambda *_: (_ for _ in ()).throw(RuntimeError("can't start new thread")))
    audio_copy.offer(mine)
    audio_copy.captured(mine, samples)
    audio_copy.withdraw(mine)
    monkeypatch.undo()
    copy = audio_copy.offer(mine)
    copy._asked = {('127.0.0.1', 9): time.monotonic() + 9}
    audio_copy.captured(mine, samples)
    audio_copy.captured(others, samples)
    audio_copy.captured(mine, samples, transmitting=True)
    assert [(n0, sending) for n0, _, _, sending in copy._blocks] == [(0, False), (BLOCK, True)]
    audio_copy.withdraw(others)
    assert audio_copy.offered is copy
    audio_copy.withdraw(mine)


def test_reopening_a_stream_leaves_the_new_announcement():
    try:
        for _ in range(300):
            copy = audio_copy.offer()
        until(lambda: len(audio_copy.announced()) == 1)
        time.sleep(.1)
        offer, = audio_copy.announced()
        assert offer['tag'] == copy._tag.hex()
    finally:
        audio_copy.withdraw()
    until(lambda: not audio_copy.announced())


def test_the_first_program_is_heard_again_when_a_second_one_ends(station, card):
    browser = Browser(station, sound=True)
    source, *_ = browser.next('sound')
    second = audio_copy.AudioCopy()
    until(lambda: len(audio_copy.announced()) == 2)
    assert audio_copy.announced()[0]['tag'] == second._tag.hex()
    until(lambda: second._asked)
    second.close()
    while (again := browser.next('sound')[0]) == source:
        pass
    assert again == source + 2
    browser.close()


def test_a_program_that_ended_without_a_word_is_passed_over(station, card):
    until(audio_copy.announced)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as gone:
        gone.bind(('127.0.0.1', 0))
        port = gone.getsockname()[1]
    left = audio_copy.announcement('00' * 8)
    left.write_text(json.dumps(dict(port=port, token='x', tag='00' * 8)))
    # Two files written within a tick of the file system's clock get the same time.
    os.utime(left, (time.time() + 1,) * 2)
    assert audio_copy.announced()[0]['tag'] == '00' * 8
    browser = Browser(station, sound=True)
    browser.next('sound')
    assert not left.exists()
    browser.close()


def test_each_of_two_consoles_gets_all_the_audio(card):
    until(audio_copy.announced)
    offer, = audio_copy.announced()
    consoles = [listening(offer) for _ in range(2)]
    until(lambda: len(card.copy._asked) == 2)
    for sock in consoles:
        frames, last = 0, None
        for _ in range(8):
            _, n0, _, n, _ = audio_copy.HEADER.unpack_from(sock.recv(1 << 16))
            assert last in (None, n0)
            last, frames = n0 + n, frames + n
        assert frames > FS / 10
        sock.close()


def test_a_stream_open_for_weeks_is_still_heard():
    weeks = 60 * 86400 * FS
    messages = Picture(1, False).messages(weeks, pcm(tone(1000, .5)), None, False, sound=True, rows=True)
    assert [KIND.unpack_from(message)[3] - weeks // 6 for _, message in messages][0] == 0


def test_listening_starts_again_after_a_fault(station, card, monkeypatch):
    monkeypatch.setattr(web_audio, 'Picture', lambda *_: 1 / 0)
    monkeypatch.setattr(threading, 'excepthook', lambda *_: None)
    faulty = Browser(station, sound=True)
    with pytest.raises((ValueError, OSError)):
        while True:
            faulty.message()
    monkeypatch.setattr(web_audio, 'Picture', Picture)
    browser = Browser(station, sound=True)
    browser.next('sound')
    browser.close()


def test_an_ardop_mail_call_is_copied(monkeypatch):
    from hfmodem.besra import radio
    made = {}
    monkeypatch.setitem(sys.modules, 'sounddevice', NS(InputStream=lambda **options: made.update(options)))
    got = []
    radio.capture_stream('fake', got.append)
    copy = audio_copy.offered
    copy._asked = {('127.0.0.1', 9): time.monotonic() + 9}
    made['callback'](np.full((4800, 1), .25, np.float32), 4800, None, None)
    (n0, samples, _, _), = copy._blocks
    assert n0 == 0 and samples is got[0] and len(samples) == 4800
    made['finished_callback']()
    assert audio_copy.offered is None


@pytest.mark.parametrize('mode', ['wwv', 'monitor'])
def test_each_browser_can_choose_am_without_changing_the_waterfall(station, monkeypatch, mode):
    monkeypatch.setenv('HFMODEM_CAPTURE_MODE', mode)
    card = Card(1500.)
    card.air = tone(1500) * (1 + tone(600, level=.6))
    browsers = []
    try:
        for choice in ({}, {'am': True}, {'am': False}):
            browsers.append(Browser(station, sound=True, rows=True, **choice))
        for browser, hz in zip(browsers, [600 if mode == 'wwv' else 1500, 600, 1500]):
            while not (state := browser.state('on'))['am']:
                pass
            assert state['wwv'] == (mode == 'wwv')
            _, _, _, row = browser.next('row')
            assert abs(np.argmax(np.frombuffer(row, np.uint8)) * RATE / 2048 - 1500) < 4
            samples = heard(b''.join(browser.next('sound')[-1] for _ in range(8)))
            peak = np.argmax(abs(np.fft.rfft(samples))) * RATE / len(samples)
            assert peak == pytest.approx(hz, abs=5)
        card.air = np.zeros(FS, np.float32)
        while (state := browsers[0].state('on'))['am']:
            pass
        assert state['wwv'] == (mode == 'wwv')
    finally:
        for browser in browsers:
            browser.close()
        card.close()


def test_am_restarts_on_a_gap_and_never_changes_raw_samples_or_rows():
    normal, both = Picture(4, False), Picture(4, False)
    for start in (0, 90000):
        air = pcm(tone(1500, .5) * (1 + tone(600, .5, .5)))
        args = start, air, None, False
        expected = list(normal.messages(*args, sound=True, rows=True))
        got = list(both.messages(*args, sound=True, rows=True, voice=True))
        assert [(k, b) for k, b in got if k != 'voice'] == expected
        voice, = [heard(b[KIND.size:]) for k, b in got if k == 'voice']
        assert abs(voice[:640]).max() < .001
        assert np.std(voice[-1600:]) == pytest.approx(.175 / 2**.5, rel=.03)


@pytest.mark.parametrize('hears_us', [False, True])
def test_clean_voice_is_muted_even_on_a_radio_that_hears_its_transmission(hears_us):
    raw, both = Picture(4, hears_us), Picture(4, hears_us)
    clean = {}
    for step in range(15):
        sending = 5 <= step < 10
        args = step * 4800, pcm(tone(1550, .1)), pcm(tone(700, .1)) if sending else None, sending
        expected = list(raw.messages(*args, sound=True, rows=True))
        got = list(both.messages(*args, sound=True, rows=True, clean=True))
        assert [(k, b) for k, b in got if k != 'clean'] == expected
        for k, b in got:
            if k == 'clean':
                clean[step] = heard(b[KIND.size:])
    assert set(range(15)) - clean.keys() == set(range(5, 12))
    for n in (0, 12):
        assert abs(clean[n][:640]).max() < .001
        assert clean[n+1].std() > .03


def test_only_the_browser_asking_for_clean_voice_loses_the_whistle(station, card):
    browsers = [Browser(station, sound=True, clean=choice) for choice in (True, False)]
    try:
        for browser, clean in zip(browsers, (True, False)):
            blocks = []
            while sum(map(len, blocks)) < RATE:
                blocks.append(browser.next('sound')[-1])
            level = heard(b''.join(blocks))[-1600:].std()
            if clean:
                assert level < .01
            else:
                assert level == pytest.approx(.1 / 2**.5, rel=.05)
    finally:
        for browser in browsers:
            browser.close()
