# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.aplomado import messages
from hfmodem.contact.chat_channels import CARRIERS
from hfmodem.core.rates import CARD_RATE_HZ as RATE
from hfmodem.station.ohf2800 import Runtime

from .test_ion import Arbiter, Program

BLOCK = RATE // 20


class Lane:
    def __init__(self, call, width):
        arbiter = Arbiter()
        arbiter.identity.mycall = call
        arbiter.last_contact_protocol = None
        cfg = SimpleNamespace(rig=SimpleNamespace(ptt=SimpleNamespace(settle_s=.1), max_key_s=60),
                              station=SimpleNamespace(grid='EN52aa'), declared_power_w=10)
        self.station = SimpleNamespace(cfg=cfg, audio=self, arbiter=arbiter)
        self.now = 0
        self.air = np.zeros(0)
        self.sent = []
        self.runtime = Runtime(self)
        self.runtime.session.rng.seed(1)
        self.host = Program(self.runtime)
        self.modem = self.host.modem
        self.modem.set_mycall([call])
        self.modem.set_bandwidth(width)
        self.modem.set_listen(True)

    def sample_now(self):
        return self.now

    def emit(self, samples, width, *, at, on_ptt, identifies, **kw):
        driver = self.runtime.driver
        sent = driver.sent

        def aired(start, stop):
            assert (start, stop) == (begin / RATE, end / RATE)
            driver.sent = sent
            sent(start, stop)

        driver.sent = aired
        assert self.station.arbiter.held
        on_ptt(True)
        begin = self.now + 2 * BLOCK
        end = begin + len(samples)
        self.sent.append((begin, end, width, identifies))
        self.air = np.pad(samples, (2 * BLOCK, -len(samples) % BLOCK))
        on_ptt(False)
        return end


def run(a, b, done):
    for _ in range(1800):
        for lane, peer in ((a, b), (b, a)):
            samples = peer.air[:BLOCK] if len(peer.air) else np.zeros(BLOCK)
            lane.runtime.feed(SimpleNamespace(at=lane.now, samples=samples, faults=()))
            lane.now += BLOCK
        for lane in (a, b):
            lane.air = lane.air[BLOCK:]
            if not len(lane.air):
                lane.runtime.step()
        if done():
            return
    pytest.fail(str((a.host.said[-16:], b.host.said[-16:])))


@pytest.mark.parametrize('native', [True, False])
def test_chat_turns_and_closing_id(native):
    a, b = Lane('A1AA', 2800), Lane('B2BB', 500)
    a.modem.set_chat(True)
    b.modem.set_chat(not native)
    if native:
        b.runtime.session.link.stream = b.runtime.session.stream = messages.CHAT
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    assert 0 < b.sent[0][0] - a.sent[0][1] <= RATE
    assert b.sent[0][2] == '500'
    assert a.host.told('connected') == [('A1AA', 'B2BB', '500')]
    assert a.modem.native_chat == native
    data = 'hello ö\n'.encode() if native else CARRIERS['ohf2800'].records().frame('hello ö\n')
    a.modem.transmit(data)
    run(a, b, lambda: a.modem.confirmed == len(data))
    assert b.host.data == data
    b.modem.transmit(data)
    run(a, b, lambda: b.modem.confirmed == len(data))
    assert a.host.data == data
    a.modem.disconnect()
    run(a, b, lambda: all(l.host.told('disconnected') and not l.runtime.active for l in (a, b)))
    assert a.sent[-1][3] and b.sent[-1][3]
    assert b.station.arbiter.closings == [True]
    assert not a.modem.native_chat


def test_native_caller_selects_chat_for_the_reply():
    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    b.modem.set_chat(True)
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    a.runtime.session.chat('café')
    run(a, b, lambda: b.host.data)
    assert b.host.data == 'café\n'.encode() and b.modem.native_chat
    b.modem.transmit(b'copy\n')
    run(a, b, lambda: b.modem.confirmed == 5)
    assert not a.runtime.session.link.inbox[messages.CHAT].held
    assert a.runtime.session.link.inbox[messages.CHAT].offset == 5
    assert not a.host.data


@pytest.mark.parametrize('width', [500, 2800])
def test_ohf2800_marks(width, tools):
    mark_openings = pytest.importorskip('mark_openings', reason='the mark bench ships from the repo, not the package')
    from hfmodem.aplomado.receiver import Receiver
    from hfmodem.core import mark
    from hfmodem.station.openings import look
    for answer in (False, True):
        burst = mark_openings.opening('ohf2800', width, answer, 'A1AA', 'B2BB')
        plain, marked = mark_openings.pair('ohf2800', burst)
        for samples, expected in ((plain, False), (marked, True)):
            decoded, = Receiver().feed(np.pad(samples, RATE // 2))
            score = look(np.pad(samples, RATE // 2), 'ohf2800', 'A1AA', 'B2BB', answer, decoded)
            assert (score >= mark.FOUND) == expected


@pytest.mark.parametrize('width', [500, 2800])
def test_public_frames(width):
    a, b = Lane('A1AA', width), Lane('B2BB', width)
    a.modem.send_cq('A1AA-2', width, force=True)
    run(a, b, lambda: b.host.told('cqframe'))
    assert b.host.told('cqframe')[0][:2] == ('A1AA-2', str(width))
    a.modem.broadcast('hello')
    run(a, b, lambda: b.host.told('public'))
    assert b.host.told('public') == [('A1AA', 'hello')]
    a.modem.send_beacon('', force=True)
    run(a, b, lambda: len(b.host.told('cqframe')) == 2)
    assert b.host.told('cqframe')[1][:2] == ('A1AA-9', str(width))
    assert all(named and used == str(width) for _, _, used, named in a.sent)


@pytest.mark.parametrize('hz', [600, 1150, 1500, 1700, 2250])
def test_answers_on_callers_narrow_carrier(hz):
    a, b = Lane('A1AA', 500), Lane('B2BB', 2800)
    a.modem.connect('A1AA', 'B2BB')
    assert a.runtime.session.hz == 1500
    a.runtime.session.hz = hz
    run(a, b, lambda: a.modem.connected)
    assert b.runtime.session.hz == pytest.approx(hz, abs=.2)
    assert a.runtime.session.opening.hz == pytest.approx(hz, abs=.2)
    a.modem.transmit(b'hello')
    run(a, b, lambda: a.modem.confirmed == 5)
    assert b.host.data == b'hello'


def test_files_saved_before_ack_and_announced_once(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    s = a.runtime.session
    expected = [b'one', b'two']
    for content in expected:
        s.file(r'..\folder/notes.txt', content)
        run(a, b, lambda: not s.link.outbox.ready())
    paths = list((tmp_path / 'vmail/downloads').rglob('notes.txt'))
    assert sorted(path.read_bytes() for path in paths) == expected
    notices = [text for way, text in b.host.told('told') if way == 'file']
    assert len(notices) == 2
    for path in paths:
        assert any(str(path) in text and '3 bytes' in text for text in notices)
    assert not b.host.data


def test_failed_file_save_is_retried_before_ack(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    downloads = tmp_path / 'vmail/downloads'
    downloads.parent.mkdir()
    downloads.write_bytes(b'occupied')
    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    s = a.runtime.session
    s.file('notes.txt', b'one')
    run(a, b, lambda: len(b.sent) == 2)
    receipt, = b.runtime.session.link.receipts.values()
    assert not receipt.complete and not receipt.mask
    assert all(way != 'file' for way, text in b.host.told('told'))
    assert downloads.read_bytes() == b'occupied'
    downloads.unlink()
    run(a, b, lambda: not s.link.outbox.ready())
    saved, = downloads.rglob('notes.txt')
    assert saved.read_bytes() == b'one'


def test_native_chat_outside_chat_mode_is_shown_separately():
    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    a.runtime.session.chat('café')
    run(a, b, lambda: a.runtime.session.progress(messages.CHAT)[0])
    assert not b.host.data
    assert any('café' in text for way, text in b.host.told('told') if way == 'chat')


def test_reconnect_reports_the_end_before_the_next_answer():
    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    a.runtime.session.abort()
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    assert [e[0] for e in b.host.said if e[0] in ('disconnected', 'connected')] == [
        'connected', 'disconnected', 'connected']
    assert b.host.told('over') == [(False, 0)]


@pytest.mark.parametrize('hfcaller', [False, True])
def test_chat_answer_speaks_first_then_follows_the_callers_stream(hfcaller):
    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    a.modem.set_chat(hfcaller)
    b.modem.set_chat(True)
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    greeting = b'welcome\n'
    b.modem.transmit(greeting)
    run(a, b, lambda: b.modem.confirmed == len(greeting))
    assert a.runtime.session.link.inbox[messages.CHAT].offset == len(greeting)
    assert a.runtime.session.link.inbox[messages.MAIL].offset == 0
    if hfcaller:
        assert a.host.data == greeting and not a.modem.native_chat
    a.modem.transmit(b'BBS\n')
    run(a, b, lambda: b.host.data)
    assert b.host.data == b'BBS\n'
    b.modem.transmit(b'Board\n')
    stream = messages.CHAT if hfcaller else messages.MAIL
    run(a, b, lambda: len(a.host.data) >= 6 + len(greeting) * hfcaller)
    assert a.host.data.endswith(b'Board\n')
    assert a.runtime.session.link.inbox[stream].offset == 6 + len(greeting) * hfcaller


def test_chat_data_in_place_of_a_lost_reply_reaches_the_chat_client():
    from hfmodem.aplomado import frames as f
    from hfmodem.aplomado.session import Burst
    from hfmodem.tests.aplomado.channel import reception

    a = Lane('A1AA', 500)
    a.modem.set_chat(True)
    a.modem.connect('A1AA', 'B2BB')
    s = a.runtime.session
    part = f.Part(messages.CHAT, f.URGENT, 0, b'hello\n')
    frame = f.Frame(f.DATA, 'B2BB', 'A1AA', 3, s.peer.session, part.flags, part.stream, part)
    s.heard(reception(Burst(frame, 'N1', 1500), 1.))
    a.runtime._tell()
    assert a.modem.native_chat and a.host.data == b'hello\n'


def test_chat_and_download_notices_during_mail_reach_the_screen(tmp_path):
    from hfmodem.station.listener_chat import Bridge

    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    b.modem.set_chat(True)
    b.runtime.downloads = tmp_path
    bridge = Bridge('ohf2800', 'B2BB')
    screen = []
    bridge.session = SimpleNamespace(say=screen.append)
    b.host.modem_told = bridge.told
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    b.modem.routed('mail')
    b.modem.transmit(b'[LOCAL-1-B2F$]\r')
    run(a, b, lambda: a.host.data)
    assert a.host.data == b'[LOCAL-1-B2F$]\r'
    a.modem.transmit(b'FF\r')
    run(a, b, lambda: b.host.data)
    a.runtime.session.chat('hello')
    a.runtime.session.file('notes.txt', b'abc')
    run(a, b, lambda: not a.runtime.session.link.outbox.ready())
    assert not list(bridge.receive())
    assert any('hello' in line for line in screen)
    saved, = tmp_path.rglob('notes.txt')
    assert any(str(saved) in line and '3 bytes' in line for line in screen)
    assert b.host.data == b'FF\r'
    assert b.runtime.session.stream == messages.MAIL


def test_chat_caller_on_stream_five_receives_the_stream_one_greeting():
    a, b = Lane('A1AA', 2800), Lane('B2BB', 2800)
    for lane in (a, b):
        lane.modem.set_chat(True)
    a.runtime.session.default_stream = messages.MAIL
    a.modem.connect('A1AA', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    b.modem.transmit(b'welcome\n')
    run(a, b, lambda: b.modem.confirmed == 8)
    assert a.host.data == b'welcome\n'
    a.modem.transmit(b'BBS\n')
    run(a, b, lambda: b.host.data)
    assert b.runtime.session.stream == messages.MAIL
    b.modem.transmit(b'board\n')
    run(a, b, lambda: b.modem.confirmed == 6)
    assert a.host.data == b'welcome\nboard\n'
