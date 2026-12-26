# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A directory and its files between two chats in the PACTOR and ARDOP records, on links as slow as the modes get."""
import hashlib
import random

import pytest

from hfmodem.contact.bbs import HostCatalog
from hfmodem.contact.bbs_download import STALL_SECONDS
from hfmodem.contact.bbs_server import BBSServer
from hfmodem.contact.chat_services import readiness
from hfmodem.contact.filetransfer import ANSWER_SECONDS
from hfmodem.contact.vchat import HostError
from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile
from hfmodem.tests.besra.test_burst import TimedAir, on_burst, pair
from hfmodem.tests.contact.test_games_other_links import chats, cross
from hfmodem.tests.contact.test_pchat_session import PROFILE, Station, WORKING, connected

SMALL = b'Net on Tuesday at 0100Z.\r\n' * 12
LARGE = random.Random(4).randbytes(30 * 1024)
FILES = {'large.bin': LARGE, 'small.txt': SMALL}
MODES = pytest.mark.parametrize('profile', [PchatWireProfile, ArdopWireProfile], ids=['pactor', 'ardop'])


@pytest.fixture
def catalog(tmp_path):
    root = tmp_path / 'public'
    root.mkdir()
    for name, data in FILES.items():
        (root / name).write_bytes(data)
    found = HostCatalog()
    found.enable(root)
    yield found
    found.close()


def serve(d, catalog):
    d.session.bbs_host = BBSServer(d.session, catalog)


def saved(d):
    return {path.name: path.read_bytes() for path in (d.mailbox.root / 'downloads').glob('bbs-*/*')}


def report(d, waiting):
    if d.reported != waiting:
        d.reported = waiting
        d.host.lines(f'BUFFER {waiting}')


class Wire:
    """A half-duplex link of so many bytes a second, reporting what each side still holds."""

    def __init__(self, *pair, rate):
        self.pair, self.rate, self.up = pair, rate, True
        self.held = [bytearray(), bytearray()]
        self.credit = 0
        for d in pair:
            d.reported, d.host.data.respond = 0, lambda data: None

    @property
    def now(self):
        return self.pair[0].host.now

    def step(self, seconds=5):
        for index, d in enumerate(self.pair):
            if d.host.data.sent:
                self.held[index] += b''.join(d.host.data.sent)
                d.reported = None
            d.host.data.sent.clear()
        self.credit += seconds * self.rate if self.up else 0
        for index, held in enumerate(self.held):
            count = min(len(held), int(self.credit))
            if count:
                self.credit -= count
                self.pair[1 - index].host.data.incoming.append(bytes(held[:count]))
                del held[:count]
        if not any(self.held):
            self.credit = 0
        now = max(d.host.now for d in self.pair) + seconds
        for index, d in enumerate(self.pair):
            d.host.now = now
            report(d, len(self.held[index]))
            d.tick()

    def until(self, done, limit):
        end = self.now + limit
        while not done():
            assert self.now < end, self.pair[0].said[-8:] + self.pair[1].said[-8:]
            self.step()


@MODES
@pytest.mark.parametrize('rate', [6, 200])
def test_list_and_get_at_the_slowest_and_an_ordinary_rate(tmp_path, catalog, profile, rate):
    a, b = chats(tmp_path, profile())
    serve(b, catalog)
    cross(a, b)
    wire = Wire(a, b, rate=rate)
    a.session.command('/bbs list')
    wire.until(lambda: a.session.files.entries and a.session.steps is None, 600)
    assert [entry.name for entry in a.session.files.entries] == ['large.bin', 'small.txt']
    began = wire.now
    for number, name in ((2, 'small.txt'), (1, 'large.bin')):
        a.session.command(f'/bbs get {number}')
        wire.until(lambda: any(line.startswith('BBS file receipt confirmed') and line.endswith(name)
                               for line in b.said), 10_000)
        wire.step()
        assert hashlib.sha256(saved(a)[name]).digest() == hashlib.sha256(FILES[name]).digest()
    assert not [line for line in a.said + b.said if 'Warning' in line]
    assert (wire.now - began > 1800) == (rate == 6)
    assert not a.session.files.active and not b.session.bbs_host.active
    a.session.command('Got them, thanks')
    wire.until(lambda: any('Got them, thanks' in line for line in b.said), 60)


@MODES
def test_progress_counts_what_has_arrived(tmp_path, catalog, profile):
    a, b = chats(tmp_path, profile())
    serve(b, catalog)
    cross(a, b)
    wire = Wire(a, b, rate=100)
    a.session.command('/bbs get large.bin')
    wire.until(lambda: a.session.files.received_bytes > 10_000, 1000)
    assert not saved(a)


@MODES
def test_a_station_without_files_and_a_missing_name_are_refused(tmp_path, catalog, profile):
    a, b = chats(tmp_path, profile())
    cross(a, b)
    a.host.data.sent.clear()
    a.session.command('/bbs get small.txt')
    cross(a, b)
    a.tick()
    assert not a.session.files.active and not saved(a)
    serve(b, catalog)
    a.session.command('/bbs get missing.txt')
    cross(a, b)
    a.tick()
    assert not a.session.files.active and not b.session.bbs_host.active
    assert a.session.client.connected and b.session.client.connected


@MODES
def test_the_link_lost_midway_leaves_no_file_on_either_side(tmp_path, catalog, profile):
    a, b = chats(tmp_path, profile())
    serve(b, catalog)
    cross(a, b)
    wire = Wire(a, b, rate=100)
    a.session.command('/bbs get large.bin')
    wire.until(lambda: a.session.files.received_bytes > 10_000, 1000)
    for d in (a, b):
        d.hear('DISCONNECTED')
    assert not a.session.files.active and not b.session.bbs_host.active and not saved(a)


@MODES
def test_a_transfer_that_stops_moving_ends(tmp_path, catalog, profile):
    a, b = chats(tmp_path, profile())
    serve(b, catalog)
    cross(a, b)
    wire = Wire(a, b, rate=100)
    a.session.command('/bbs get large.bin')
    wire.until(lambda: a.session.files.received_bytes > 10_000, 1000)
    wire.up, stopped = False, wire.now
    wire.until(lambda: not a.session.files.active, STALL_SECONDS + 60)
    assert wire.now - stopped >= STALL_SECONDS - 10 and not saved(a)


@MODES
def test_the_wait_for_a_directory_starts_when_the_request_has_gone(tmp_path, profile):
    a, b = chats(tmp_path, profile())
    cross(a, b)
    a.reported, a.host.data.respond = 0, lambda data: None
    a.session.command('/bbs list')

    def wait(seconds, waiting):
        for _ in range(seconds):
            a.host.now += 1
            report(a, waiting)
            a.tick()
    wait(3 * ANSWER_SECONDS, 7)
    assert a.session.steps is not None
    wait(ANSWER_SECONDS - 10, 0)
    assert a.session.steps is not None
    try:
        wait(20, 0)
    except (HostError, TimeoutError):
        pass
    assert a.session.steps is None and not a.session._bbs_waiting


@MODES
def test_a_station_with_files_advertises_a_board(tmp_path, catalog, profile):
    a, _ = chats(tmp_path, profile())
    a.session.bbs_host.advertise()
    assert not readiness(a.session, 'bbs', advertisement=True).allowed and 'B' not in (a.flow.services or '')
    serve(a, catalog)
    a.session.bbs_host.advertise()
    assert readiness(a.session, 'bbs', advertisement=True).allowed and 'B' in a.flow.services
    assert not a.host.data.sent


def test_files_cross_the_pactor_host_and_its_link_protocol(tmp_path, catalog):
    """The serving chat is on the PTC emulator and its ARQ; the caller's chat is the far end's application."""
    a, _ = chats(tmp_path, PROFILE)
    s = Station(tmp_path / 'board', channel=WORKING)
    s.session.bbs_host = BBSServer(s.session, catalog)
    s.do('/call OE8RGL')
    connected(s)
    a.host.data.respond = lambda data: None
    read = 0

    def step():
        nonlocal read
        s.session.tick()
        data = b''.join(a.host.data.sent)
        a.host.data.sent.clear()
        if data:
            s.peer.send(data)
            a.host.lines(f'BUFFER {len(data)}', 'BUFFER 0')
        heard = s.received[read:]
        read += len(heard)
        if heard:
            a.host.data.incoming.append(heard)
        a.host.now = max(a.host.now, s.now)
        a.tick()

    def until(done):
        for _ in range(40_000):
            step()
            if done():
                return
        raise AssertionError(a.said[-10:] + s.said[-10:])
    for _ in range(200):
        step()
    a.session.command('/bbs list')
    until(lambda: a.session.files.entries and a.session.steps is None)
    for number, name in ((2, 'small.txt'), (1, 'large.bin')):
        a.session.command(f'/bbs get {number}')
        until(lambda: any(line.startswith('BBS file receipt confirmed') and line.endswith(name) for line in s.said))
        assert saved(a)[name] == FILES[name]


@pytest.mark.parametrize('burst', [False, True], ids=['no-burst', 'burst'])
def test_files_cross_an_ardop_link_at_audio(tmp_path, catalog, burst):
    a, b = chats(tmp_path, ArdopWireProfile())
    serve(b, catalog)
    cross(a, b)
    air, near, far, near_heard, far_heard = pair(2000, burst=(burst, burst), air=TimedAir())
    ends = (a, near, near_heard), (b, far, far_heard)
    for d, _, _ in ends:
        d.reported, d.host.data.respond = 0, lambda data: None
    near.connect('K7ABC')
    read = [0, 0]

    def until(done, limit):
        end = air.clock + limit
        while not done():
            assert air.clock < end, a.said[-8:] + b.said[-8:]
            air.run(air.clock + 1)
            for index, (d, modem, heard) in enumerate(ends):
                if data := b''.join(d.host.data.sent):
                    modem.transmit(data)
                    d.host.data.sent.clear()
                fresh = bytes(heard.rx[read[index]:])
                read[index] += len(fresh)
                if fresh:
                    d.host.data.incoming.append(fresh)
                d.host.now += 1
                report(d, modem.queued)
                d.tick()
    until(lambda: near.connected and far.connected, 40)
    a.session.command('/bbs list')
    until(lambda: a.session.files.entries and a.session.steps is None, 200)
    for number, name in ((2, 'small.txt'), (1, 'large.bin')):
        began = air.clock
        a.session.command(f'/bbs get {number}')
        until(lambda: any(line.startswith('BBS file receipt confirmed') and line.endswith(name) for line in b.said),
              3000)
        assert saved(a)[name] == FILES[name]
        print(f'{name}: {air.clock - began:.0f} s')
    assert on_burst(near_heard) == on_burst(far_heard) == burst
