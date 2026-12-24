# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import os
import select
import queue
import threading
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hfhost.ptc import PtcClient, Packet, PtcError, Response, LinkStatus, OK, MSG, LINK, DATA, REQUEST
from hfmodem.bbs.frontends.ptc import PtyStream, PtcEntrance, setup
from hfmodem.bbs.frontends.stream import Token
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.test_ptc_pduplex import Link


class Memory:
    deadline = float('inf')

    def __init__(self, host, fault=None):
        self.host, self.fault = host, fault
        self.pending = bytearray()
        self.frames = []

    def write(self, data):
        self.frames.append(data)
        response = self.host.feed(data)
        fault, self.fault = self.fault, None
        if fault == 'lost':
            response = b''
        elif fault == 'crc':
            response = response[:-1] + bytes([response[-1] ^ 1])
        elif fault == 'repeat':
            response = REQUEST
        self.pending.extend(response)
        return len(data)

    def read(self, size):
        data = bytes(self.pending[:size])
        del self.pending[:size]
        return data


@pytest.mark.parametrize('fault', ['lost', 'crc', 'repeat'])
def test_crc_repeat_and_lost_host_reply_submit_payload_once(fault):
    link = Link()
    stream = Memory(link.host)
    client = PtcClient(stream, channel=31)
    # A session's first packet carries bit 6, which tells the modem to execute
    # it whatever its counter, so only later packets are protected from repeats.
    client.status()
    stream.fault = fault
    before = link.host.arq.payload_ledger.accepted
    assert client.exchange(Packet(31, False, b'one command\r'), timeout=.01).code == OK
    assert client.repeats == 1
    assert stream.frames[-1] == stream.frames[-2] and not stream.frames[-1][3] & 0x40
    assert link.host.arq.payload_ledger.accepted - before == len(b'one command\r')


def test_setup_readbacks_and_channel_zero_identity():
    host = PtcHost(mycall='OLD')
    client = PtcClient(Memory(host), channel=31)
    setup(client, 'N0BBS-1', idle=True)
    assert host.mycall == 'N0BBS-1'
    assert host.settings['MYLEVEL'] == '3'
    assert host.settings['PDUPLEX'] == '1'
    assert host.settings['PDTIMER'] == '5'
    assert host.ptchn == 31 and host.hostmode
    assert client.ask('I', channel=0).text == 'N0BBS-1'


class Loaded(Memory):
    """A PTC that takes `late_s` over each terminal reply."""

    def __init__(self, host, late_s):
        super().__init__(host)
        self.late_s, self.due = late_s, []

    def write(self, data):
        self.frames.append(data)
        late = 0 if self.host.hostmode else self.late_s
        self.due.append((time.monotonic() + late, self.host.feed(data)))
        return len(data)

    def read(self, size):
        while self.due and self.due[0][0] <= time.monotonic():
            self.pending.extend(self.due.pop(0)[1])
        return super().read(size)


def test_setup_waits_out_slow_replies_and_passes_over_an_earlier_one():
    host = PtcHost(mycall='OLD')
    stream = Loaded(host, .3)
    stream.pending.extend(b'*** MYLEVEL: 1\r\n\r\ncmd: ')
    setup(PtcClient(stream, channel=31), 'N0BBS-1', idle=True)
    assert host.mycall == 'N0BBS-1' and host.settings['MYLEVEL'] == '3' and host.settings['LISTEN'] == '1'


def test_active_host_contact_is_never_reset():
    link = Link()
    host = link.host
    before = host.arq.state, host.mycall
    with pytest.raises(PtcError, match='idle'):
        setup(PtcClient(Memory(host), channel=31), 'N0BBS-1')
    assert (host.arq.state, host.mycall) == before


def test_terminal_recovery_requires_owner_idle_evidence():
    host = PtcHost(mycall='OLD')
    with pytest.raises(PtcError, match='idle proof'):
        setup(PtcClient(Memory(host)), 'N0BBS-1')
    assert not host.hostmode and host.mycall == 'OLD'


def test_raw_pty_completes_partial_writes_and_deadline(monkeypatch):
    master, slave = os.openpty()
    stream = PtyStream(os.ttyname(slave))
    original = os.write
    try:
        def partial(fd, data):
            return original(fd, data[:3] if fd == stream.fd else data)
        monkeypatch.setattr(os, 'write', partial)
        assert stream.write(b'abcdefghij') == 10
        # A Linux PTY delivers terminal-end writes to the controller endpoint asynchronously, so read until all ten arrive.
        got, until = b'', time.monotonic() + 5
        while len(got) < 10 and time.monotonic() < until:
            if select.select([master], [], [], .1)[0]:
                got += os.read(master, 20)
        assert got == b'abcdefghij'
        stream.deadline = time.monotonic()
        with pytest.raises(PtcError, match='deadline'):
            stream.read(1)
    finally:
        stream.close()
        os.close(master)
        os.close(slave)


class PollClient:
    def __init__(self, entrance, *, loss=False, disconnect=False, hangup_polls=0):
        self.entrance = entrance
        self.stream = SimpleNamespace(deadline=0)
        self.link = True
        self.notice = True
        self.sent = self.total = 0
        self.loss, self.disconnect, self.hangup_polls = loss, disconnect, hangup_polls
        self.dropping = None
        self.hold = False
        self.frames = []
        self.asked = []

    def connect(self):
        self.link = self.notice = True

    def ask(self, text, channel=31):
        self.asked.append(text)
        if text == 'G' and channel == 255:
            return Response(255, MSG, bytes([32, 255]) if self.notice else b'')
        if text == 'G3':
            return Response(254, DATA, b'\xa3\x03\x01\x80')
        if text == 'G':
            self.notice = False
            return Response(31, LINK, b'(31) CONNECTED to K1ABC')
        if text == '%T':
            return Response(31, MSG, str(self.total).encode())
        if text == 'D':
            self.dropping = self.hangup_polls
            return Response(31, OK)
        if text == 'DD':
            self.link = False
            return Response(31, OK)
        raise AssertionError(text)

    def status(self):
        if self.sent and self.disconnect:
            self.link = False
            self.entrance.stop.set()
        if self.dropping is not None:
            self.dropping -= 1
            if self.dropping < 0:
                self.link, self.dropping = False, None
        if not self.hold and not self.loss:
            self.total = self.sent
        return LinkStatus(0, 0, int(self.hold and self.sent > self.total), 0, 0, 4 if self.link else 0)

    def exchange(self, packet):
        self.frames.append(packet.data)
        self.sent += len(packet.data)
        if not self.loss and not self.hold:
            self.total += len(packet.data)
        return Response(31, OK)


@pytest.fixture
def polling():
    workers = []
    def start(events=None, client_type=PollClient, **kwargs):
        entrance = PtcEntrance.__new__(PtcEntrance)
        entrance.events, entrance.commands = events or queue.Queue(16), queue.Queue(1)
        entrance.stop = threading.Event()
        entrance.deadline = float('inf')
        entrance._abort_epoch = None
        entrance.observe = lambda event: None
        client = client_type(entrance, **kwargs)
        errors = []
        def run():
            try:
                entrance._poll(client)
            except PtcError as exc:
                errors.append(str(exc))
        worker = threading.Thread(target=run)
        worker.start()
        workers.append((entrance, worker))
        return entrance, client, errors
    yield start
    for entrance, worker in workers:
        # Use the entrance's bounded stop contract, including when a test fails.
        entrance._stop(time.monotonic() + 2)
        worker.join(3)
        assert not worker.is_alive()


def collect(entrance, until, timeout=2):
    end = time.monotonic() + timeout
    events = []
    while time.monotonic() < end and not until(events):
        try:
            events.append(entrance.events.get(timeout=.05))
        except queue.Empty:
            pass
    return events


@pytest.mark.parametrize('fault', ['none', 'loss', 'disconnect'])
def test_payload_accounting_and_disconnect_never_credit_empty_queue(polling, fault):
    entrance, client, errors = polling(loss=fault == 'loss', disconnect=fault == 'disconnect')
    token = Token('ptc', 1, 'sid')
    assert entrance.events.get(timeout=2) == ('up', 1, 'K1ABC')
    entrance.commands.put(('page', token, 'page', 256), timeout=2)
    entrance.commands.put(('data', token, 'page', b'x' * 256), timeout=2)
    events = collect(entrance, lambda events: events)
    if fault == 'none':
        assert events[0][0] == 'drain'
        assert events[0][2].confirmed == 256
    else:
        assert not any(event[0] == 'drain' for event in events)
    if fault == 'loss':
        assert events[0] == ('down', 1, 'PTC lost queued payload without confirmation')
        assert 'D' in client.asked and not errors
    assert client.frames == [b'x' * 256]


def test_only_one_unconfirmed_frame_while_polling_continues(polling):
    entrance, client, _ = polling()
    client.hold = True
    token = Token('ptc', 1, 'sid')
    assert entrance.events.get(timeout=2)[0] == 'up'
    entrance.commands.put(('page', token, 'page', 512), timeout=2)
    entrance.commands.put(('data', token, 'page', b'a' * 256), timeout=2)
    entrance.commands.put(('data', token, 'page', b'b' * 256), timeout=2)
    time.sleep(.05)
    assert client.frames == [b'a' * 256]
    assert entrance.events.empty()
    client.hold = False
    event = entrance.events.get(timeout=2)
    assert event[0] == 'drain' and event[2].confirmed == 512
    assert client.frames == [b'a' * 256, b'b' * 256]


class LordCounterClient(PollClient):
    """proof-lord-7: two drained pages, then a reset between L and %T."""
    confirmations = (
        (2205, 2210, 2246, 2282, 2318, 2354, 2390, 2426, 2437),
        (2440, 2445, 2481, 2517, 2553, 2567),
        (2570, 2575, 2611, 2647, 2683, 2719, 2755, 2791, 0),
    )

    def __init__(self, entrance, *, live_reset=False):
        super().__init__(entrance)
        self.sent = self.total = 2202
        self.confirming = deque()
        self.live_reset = live_reset

    def ask(self, text, channel=31):
        if text == '%T':
            if self.confirming:
                self.total = self.confirming.popleft()
                if self.total == 0 and not self.live_reset:
                    self.link, self.notice = False, True
            return Response(31, MSG, str(self.total).encode())
        if text == 'G' and channel == 31 and not self.link:
            self.notice = False
            return Response(31, LINK, b'(31) DISCONNECTED')
        return super().ask(text, channel)

    def status(self):
        if self.dropping is not None:
            # Keep the ordinary fake modem's D -> disconnected transition.
            # Scripted confirmations apply only while replaying the contact.
            return super().status()
        # The last L before the reset still reports connected with one
        # unacked frame. Only the recheck can see the disconnect.
        return LinkStatus(0, 0, 0, int(self.total < self.sent), 0, 4 if self.link else 0)

    def exchange(self, packet):
        self.confirming.extend(self.confirmations[len(self.frames)]
                               if len(self.frames) < 3 else (self.sent + len(packet.data),))
        self.frames.append(packet.data)
        self.sent += len(packet.data)
        return Response(31, OK)


@pytest.mark.parametrize('live_reset', [False, True])
def test_lord_counter_reset_between_status_and_total_never_drains_page(polling, live_reset):
    entrance, client, errors = polling(client_type=LordCounterClient, live_reset=live_reset)
    token = Token('ptc', 1, 'sid')
    assert entrance.events.get(timeout=2) == ('up', 1, 'K1ABC')
    for output_id, size in (('forest', 235), ('forest-prompt', 130)):
        entrance.commands.put(('page', token, output_id, size), timeout=2)
        entrance.commands.put(('data', token, output_id, b'x' * size), timeout=2)
        event = entrance.events.get(timeout=2)
        assert event[0] == 'drain'
        assert event[2].output_id == output_id and event[2].confirmed == size
    entrance.commands.put(('page', token, 'fight', 234), timeout=2)
    entrance.commands.put(('data', token, 'fight', b'y' * 234), timeout=2)
    events = collect(entrance, lambda events: bool(events) or bool(errors))
    assert [len(frame) for frame in client.frames] == [235, 130, 234]
    assert client.total == 0
    assert not any(event[0] == 'drain' for event in events)
    if live_reset:
        assert errors == ['PTC payload counter crossed epoch/page boundary']
        return
    assert events == [('down', 1, '(31) DISCONNECTED')] and not errors

    # The reset provides no completion evidence for the old fight page.
    # Reconnect with a fresh baseline and reject commands from its old epoch.
    client.sent = client.total = 0
    client.connect()
    assert entrance.events.get(timeout=2) == ('up', 2, 'K1ABC')
    entrance.commands.put(('data', token, 'fight', b'stale'), timeout=2)
    fresh = Token('ptc', 2, 'new-sid')
    entrance.commands.put(('page', fresh, 'new', 3), timeout=2)
    entrance.commands.put(('data', fresh, 'new', b'new'), timeout=2)
    event = entrance.events.get(timeout=2)
    assert event[0] == 'drain' and event[1] == 2
    assert event[2].token == fresh and event[2].confirmed == 3
    assert client.frames == [b'x' * 235, b'x' * 130, b'y' * 234, b'new']
    assert not errors
    entrance._stop(time.monotonic() + 2)
    collect(entrance, lambda _: not client.link)
    assert not client.link and 'D' in client.asked and 'DD' not in client.asked


@pytest.mark.parametrize('hangup_polls', [20, None])
def test_board_side_hangup_retires_epoch_and_rearms(polling, hangup_polls):
    entrance, client, errors = polling(hangup_polls=hangup_polls)
    entrance.disconnect_s = 1
    assert entrance.events.get(timeout=2) == ('up', 1, 'K1ABC')
    entrance._abort_epoch = 1
    started = time.monotonic()
    events = collect(entrance, lambda _: not client.link, timeout=3)
    assert not client.link
    if hangup_polls is None:
        assert time.monotonic() - started >= entrance.disconnect_s
    client.connect()
    events += collect(entrance, lambda events: events and events[-1][0] == 'up')
    reason = 'PTC disconnect deadline expired' if hangup_polls is None else 'PTC link no longer connected'
    assert events == [('down', 1, reason), ('up', 2, 'K1ABC')]
    assert ('DD' in client.asked) == (hangup_polls is None) and not errors


def test_station_lease_excludes_a_second_driver(tmp_path):
    from hfmodem.bbs.model import BusyError
    from hfmodem.station.bbs import StationBBS

    owner = StationBBS(None)
    release = threading.Event()
    future = owner.submit(lambda: release.wait(3), lambda deadline: release.set())
    try:
        with pytest.raises(BusyError):
            PtcEntrance(owner, tmp_path / 'absent.pty', 'N0BBS-1')
    finally:
        release.set()
        future.result(3)
        owner.close()


def test_refused_admission_hangs_up_only_that_epoch():
    from hfmodem.bbs.model import BusyError

    def busy(*args):
        raise BusyError('BBS stream busy')
    entrance = PtcEntrance.__new__(PtcEntrance)
    entrance.events = queue.Queue(16)
    entrance.stop = threading.Event()
    entrance.failure = entrance._abort_epoch = None
    entrance.capabilities = None
    entrance.pump = SimpleNamespace(token=None, up=busy, tick=lambda: None, down=lambda *args: None)
    entrance.events.put(('up', 3, 'K1ABC'))
    entrance.tick()
    assert entrance._abort_epoch == 3


def test_full_event_queue_holds_modem_reads_instead_of_dropping(polling):
    events = queue.Queue(16)
    for n in range(13):
        events.put(('stale', 0, n))
    entrance, client, errors = polling(events=events)
    time.sleep(.1)
    assert 'G' not in client.asked and not errors
    for _ in range(13):
        events.get_nowait()
    assert events.get(timeout=2) == ('up', 1, 'K1ABC')
    assert 'DD' not in client.asked and not errors


def board(tmp_path):
    from hfmodem.bbs.config import BBSConfig
    from hfmodem.bbs.service import Service
    from hfmodem.station.bbs import StationBBS

    return StationBBS(opener=lambda: Service(BBSConfig(state_root=tmp_path / 'state'), games={}))


def test_io_failure_fails_the_driver_and_close(tmp_path):
    owner = board(tmp_path)
    entrance = PtcEntrance(owner, tmp_path / 'absent.pty', 'N0BBS-1')
    assert entrance.ready.wait(5) and entrance.failure is not None
    with pytest.raises(RuntimeError, match='retirement failed'):
        entrance.close()
    owner.close()


def test_owner_failure_hangs_up_before_the_lease_returns(tmp_path, monkeypatch):
    owner = board(tmp_path)
    order = []
    def run(self):
        self.ready.set()
        self.stop.wait(5)
        time.sleep(.1)
        order.append('hung up')
    def tick(self):
        raise RuntimeError('store failed')
    monkeypatch.setattr(PtcEntrance, '_run', run)
    monkeypatch.setattr(PtcEntrance, 'tick', tick)
    entrance = PtcEntrance(owner, tmp_path / 'unused.pty', 'N0BBS-1')
    assert str(entrance.driver.exception(5)) == 'store failed'
    assert order == ['hung up'] and entrance.stop.is_set()
    owner.submit(lambda: None, lambda deadline: None).result(3)
    owner.close()


def test_station_close_gives_the_entrance_its_deadline(tmp_path, monkeypatch):
    from hfmodem.station.bbs import RETIRE_S

    owner = board(tmp_path)
    seen = []
    def run(self):
        self.ready.set()
        self.stop.wait(5)
        seen.append(self.deadline)
    monkeypatch.setattr(PtcEntrance, '_run', run)
    entrance = PtcEntrance(owner, tmp_path / 'unused.pty', 'N0BBS-1')
    assert entrance.ready.wait(5)
    deadline = time.monotonic() + 20
    owner.close(deadline=deadline)
    assert seen == [deadline - RETIRE_S]


class PtcCapabilityTests(unittest.TestCase):
    def test_ptc_forwards_ascii_and_utf8_caller_capabilities(self):
        for utf8 in (False, True):
            with self.subTest(utf8=utf8):
                entrance = PtcEntrance.__new__(PtcEntrance)
                entrance.events = queue.Queue()
                entrance.stop = threading.Event()
                entrance.failure = None
                entrance.capabilities = {'utf8': utf8}
                entrance.pump = Mock(token=None)
                entrance.events.put(('up', 3, 'K1ABC'))
                entrance.tick()
                entrance.pump.up.assert_called_once_with('ptc', 3, 'K1ABC', {'utf8': utf8})
