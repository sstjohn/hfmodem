# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Another project's program as a station modem, with a stand-in for the program."""
from configparser import ConfigParser
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost.config import ConfigError
from hfmodem.core.config import load
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Control, NotPermitted, profile
from hfmodem.station import programs
from hfmodem.station.arbiter import TxLease
from hfmodem.station.link import LINKS, ProgramLane
from hfmodem.station.programs import ProgramRuntime
from hfmodem.tests import hermetic
from hfmodem.tests.osprey.test_station import Contact
from hfmodem.tests.station.air import BLOCK, Card

GUIDE = Path(__file__).parents[5] / 'docs/ORIGINAL-MODEMS.md'

#: Speaks either program's audio and ports. A CQ's callsign says how it misbehaves.
STAND_IN = '''
import math, os, signal, socket, struct, sys, threading, time
args = sys.argv
data2g = '--audio-io' in args
port = int(args[args.index('--command-port' if data2g else '-p') + 1])
servers = [socket.create_server(('127.0.0.1', n)) for n in (port, port + 1)]
clients, texts = [], []
left, fault = 0, ''
heard = threading.Event()
def say(text):
    clients[-1].sendall(text.encode() + b'\\r')
def commands(client):
    global left, fault
    for line in client.makefile('r', newline='\\r'):
        # Its only clock is what it hears.
        heard.clear()
        heard.wait()
        words = line.split()
        say('VERSION STAND-IN' if words[0] == 'VERSION' else 'OK')
        if words[0] == 'CQFRAME':
            fault, left = words[1], 10 ** 6 if words[1] in ('STUCK', 'SILENT') else 100
            if fault == 'CHILD' and not os.fork():
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                time.sleep(600)
        elif words[0] == 'CONNECT':
            say('CONNECTED %s %s 500' % (words[1], words[2]))
        elif words[0] == 'DISCONNECT':
            say('DISCONNECTED')
            time.sleep(.02)
            texts[-1].sendall(b'73')
        elif words[0] == 'BW2750':
            os._exit(3)
def serve(server, held, talk):
    while True:
        held.append(server.accept()[0])
        threading.Thread(target=talk, args=(held[-1],), daemon=True).start()
threading.Thread(target=serve, args=(servers[0], clients, commands), daemon=True).start()
threading.Thread(target=serve, args=(servers[1], texts, lambda client: None), daemon=True).start()
def tone(n, peak):
    global left
    on, left = left > 0, max(0, left - 1)
    if fault == 'HANG' and left == 50:
        time.sleep(600)
    loud = on and fault != 'SILENT'
    return on, [loud * peak * math.sin(2 * math.pi * 1500 * i / 8000) for i in range(n)]
def take(read, n):
    out = b''
    while len(out) < n:
        more = read(n - len(out))
        if not more:
            sys.exit()
        out += more
    return out
if data2g:
    into, out = [os.open(path, mode) for path, mode in zip(
        args[args.index('--audio-io') + 1][5:].split(','), (os.O_RDONLY, os.O_WRONLY))]
    keyed = False
    while True:
        take(lambda n: os.read(into, n), 640)
        heard.set()
        on, sound = tone(160, 26000 / 32768 / .8)
        if on != keyed:
            keyed = on
            say('PTT ' + ('ON' if on else 'OFF'))
        if on and fault != 'SILENT':
            os.write(out, struct.pack('<160f', *sound))
else:
    audio = socket.socket(socket.AF_UNIX)
    audio.connect(os.environ['MERCURY_AUDIO_SOCK'])
    while True:
        frame = take(audio.recv, struct.unpack('<I', take(audio.recv, 4))[0])
        heard.set()
        n = struct.unpack_from('<H', frame, 16)[0]
        on, sound = tone(n, 26000)
        audio.sendall(struct.pack('<IQBH', 11 + 2 * n, 0, on, n) + struct.pack('<%dh' % n, *map(int, sound)))
'''


class Transmitter:
    """A lane and its keyed lease, on a simulated card."""

    def __init__(self, card):
        self.card, self.station = card, SimpleNamespace(audio=card, arbiter=SimpleNamespace(drive=.6))

    def lease(self, bandwidth, *, on_ptt=None, **_):
        self.on_ptt, self.tx = on_ptt, self.card.arm_stream(int(self.card.samples), CARD_RATE_HZ)
        if on_ptt:
            on_ptt(True)
        return self

    def stream(self):
        return self

    def touch(self):
        pass

    def write(self, samples):
        self.tx.write(samples)

    def write_blocking(self, samples):
        while self.tx.queued + len(samples) > self.tx.capacity:
            time.sleep(.002)
        self.write(samples)

    def end(self):
        self.tx.close()
        while not self.tx.drained:
            time.sleep(.002)
        if self.on_ptt:
            self.on_ptt(False)
        return int(self.card.samples)

    def halt(self, why):
        self.end()


class Host:
    """What an application is told."""

    def __init__(self):
        self.told, self.changed = [], threading.Condition()

    def __getattr__(self, name):
        def tell(*args, **kw):
            with self.changed:
                self.told.append((name.removeprefix('modem_'), *args))
                self.changed.notify_all()
        return tell

    def wait(self, *event):
        with self.changed:
            assert self.changed.wait_for(lambda: event in self.told, 20), (event, self.told)


@pytest.fixture
def stand_in(tmp_path):
    script = tmp_path / 'stand_in.py'
    script.write_text(STAND_IN)
    return sys.executable, str(script)


@pytest.fixture(params=('mercury', 'data2g'))
def program(request, stand_in):
    card, heard, stop = Card(), [], threading.Event()
    runtime = ProgramRuntime(Transmitter(card), request.param, stand_in, contact=Contact())
    card._lanes.append(SimpleNamespace(push=lambda block: runtime.feed(block.n0, block.samples)))

    def clock():
        while not stop.is_set():
            heard.append(card.sent())
            card.hear(np.zeros(BLOCK, np.float32))
            time.sleep(BLOCK / CARD_RATE_HZ / 2)

    thread = threading.Thread(target=clock)
    thread.start()
    runtime.start()
    try:
        host, modem, faults = Host(), runtime.attach(), []
        modem.start(host)
        modem.fault = faults.append
        yield SimpleNamespace(runtime=runtime, modem=modem, host=host, heard=heard, faults=faults)
    finally:
        try:
            runtime.stop()
        finally:
            stop.set()
            thread.join()


def soon(test, seconds=10):
    limit = time.monotonic() + seconds
    while not test() and time.monotonic() < limit:
        time.sleep(.01)
    return test()


@pytest.mark.parametrize('mode', ['mercury', 'data2g'])
def test_host_counts_bytes_until_the_program_reports_its_buffer(mode):
    sent = []
    runtime = SimpleNamespace(mode=mode, state=programs.State(), warn=print,
                              client=SimpleNamespace(send_data=sent.append))
    modem = runtime.attached = programs.Attachment(runtime, None, None)
    modem.transmit(b'hello')
    assert sent == [b'hello'] and modem.unacknowledged == 5
    ProgramRuntime._said(runtime, 'BUFFER', {'n': 2})
    assert modem.unacknowledged == 2 and modem.room == 65534


def test_an_over_whose_sound_comes_before_its_word_on_the_key_is_one_over(tmp_path):
    modem = programs.Data2gProgram([], tmp_path, 0)
    try:
        def step():
            keyed = modem.step(np.zeros(160))[1]
            os.read(modem.pipes[0], 640)
            return keyed
        os.write(modem.pipes[1], np.full(BLOCK, .5, '<f4').tobytes())
        assert all(step() for _ in range(3))
        modem.ptt(True)
        assert all(step() for _ in range(20))
        # And what is left of its sound when it lets go adds no wait after it.
        os.write(modem.pipes[1], np.full(BLOCK, .5, '<f4').tobytes())
        modem.ptt(False)
        assert [step(), step()] == [True, False]
    finally:
        modem.close()


def running(pid):
    """Whether any process of a program's group is left."""
    try:
        os.killpg(pid, 0)
    except (ProcessLookupError, PermissionError):     # macOS: all have ended, one unreaped
        return False
    return True


def on_air(heard):
    sound = np.flatnonzero(np.abs(np.concatenate(heard)) > .1)
    return (sound[-1] - sound[0]) / CARD_RATE_HZ if len(sound) else 0


def test_the_programs_over_goes_out_whole_at_the_stations_drive(program):
    program.modem.set_mycall(['K1ABC'])
    program.modem.send_cq('K1ABC', 500)
    program.host.wait('ptt', False)
    assert on_air(program.heard) == pytest.approx(2, abs=.03)
    assert np.abs(np.concatenate(program.heard)).max() == pytest.approx(.6 * 26000 / 32768 / .8, abs=.03)
    assert not program.runtime.active and program.runtime.contact.token is None


def test_an_abort_ends_the_over_at_once(program):
    program.modem.send_cq('K1ABC', 500)
    program.host.wait('ptt', True)
    program.modem.abort()
    program.host.wait('ptt', False)
    assert on_air(program.heard) < 1


def test_a_contact_holds_the_station_until_it_ends(program):
    program.modem.connect('K1ABC', 'N0CALL')
    program.host.wait('connected', 'K1ABC', 'N0CALL', '500')
    assert program.runtime.active and program.runtime.contact.token is not None


def test_nothing_goes_out_during_another_modes_contact(program):
    program.runtime.contact.free = False
    notices = []
    program.modem.notice = notices.append
    program.modem.send_cq('K1ABC', 500)
    assert soon(lambda: notices) == ['not sent: another mode has the station']
    with pytest.raises(ValueError, match='another mode'):
        program.modem.connect('K1ABC', 'N0CALL')
    assert soon(lambda: not program.runtime.transmitting) and not on_air(program.heard)


def test_a_program_that_stops_ends_its_contact_and_says_so(program):
    program.modem.connect('K1ABC', 'N0CALL')
    try:
        program.modem.set_bandwidth('2750')
    except ConnectionAbortedError:
        pass
    assert soon(lambda: program.faults) and program.runtime.failure
    assert not program.runtime.active and program.runtime.contact.token is None


@pytest.mark.parametrize('fault, said', [('HANG', 'it stopped answering|it keyed without'),
                                         ('SILENT', 'it keyed without'), ('STUCK', 'it did not stop sending')])
def test_a_program_that_hangs_while_keyed_loses_the_key_and_the_station(program, monkeypatch, fault, said):
    monkeypatch.setattr(programs, 'SILENT_S', 1)
    monkeypatch.setattr(programs, 'OVER_S', 3)
    assert soon(program.runtime.ready.is_set)
    program.runtime._program.patience = 1
    program.modem.send_cq(fault, 500)
    program.host.wait('ptt', True)
    assert soon(lambda: program.faults) and re.match(said, program.faults[0])
    program.host.wait('ptt', False)
    assert not program.runtime.active and program.runtime.contact.token is None
    assert not running(program.runtime._process.pid)


def test_a_program_that_hangs_while_it_listens_is_found_out(program, monkeypatch):
    assert soon(program.runtime.ready.is_set)
    program.runtime._program.patience = 1
    os.killpg(program.runtime._process.pid, signal.SIGSTOP)
    assert soon(lambda: program.faults, 20) == ['it stopped answering']


def test_the_last_text_of_a_contact_comes_before_its_end(program):
    program.modem.connect('K1ABC', 'N0CALL')
    program.host.wait('connected', 'K1ABC', 'N0CALL', '500')
    program.modem.disconnect()
    program.host.wait('disconnected')
    told = [event[0] for event in program.host.told]
    assert told.index('data_received') < told.index('disconnected')


def test_stopping_ends_whatever_the_program_started(program):
    program.modem.send_cq('CHILD', 500)
    program.host.wait('ptt', False)
    pid = program.runtime._process.pid
    program.runtime.stop()
    assert not running(pid)


def test_a_hung_program_does_not_outlive_a_station_that_is_killed(stand_in):
    code = '''
import sys, time
from types import SimpleNamespace
from hfmodem.station.programs import ProgramRuntime
from hfmodem.tests.osprey.test_station import Contact
runtime = ProgramRuntime(SimpleNamespace(station=None), 'mercury', sys.argv[1:], contact=Contact())
runtime.start()
print(runtime._process.pid, flush=True)
time.sleep(60)
'''
    with subprocess.Popen([sys.executable, '-c', code, *stand_in], stdout=subprocess.PIPE, text=True) as station:
        pid = int(station.stdout.readline())
        os.killpg(pid, signal.SIGSTOP)
        assert running(pid)
        station.kill()
    assert soon(lambda: not running(pid))


def test_a_long_temporary_folder_still_leaves_room_for_the_sound_socket(stand_in, tmp_path, monkeypatch):
    deep = tmp_path / ('deep' * 30)
    deep.mkdir()
    monkeypatch.setattr(programs.tempfile, 'tempdir', str(deep))
    runtime = ProgramRuntime(Transmitter(Card()), 'mercury', stand_in, contact=Contact())
    try:
        runtime.start()
        assert runtime.client is not None and not runtime.failure
        home = runtime._home
    finally:
        runtime.stop()
    assert not home.exists()


def test_programs_keep_to_ports_a_firewall_rule_can_name(stand_in):
    pair = [ProgramRuntime(Transmitter(Card()), 'mercury', stand_in, contact=Contact()) for _ in range(2)]
    try:
        for runtime in pair:
            runtime.start()
        first, second = [runtime.client.cfg.cmd_port for runtime in pair]
        assert first != second and {first, second + 3} <= set(programs.PORTS)
        assert '21500 to 21579' in pair[0].advice and '21500:21579' in GUIDE.read_text()
        settings = ConfigParser()
        settings.read(pair[0]._home / 'mercury.ini')
        assert settings['crypto']['mode'] == 'off'
    finally:
        for runtime in pair:
            runtime.stop()
    # The same ones at the next start, unless something else listens there meanwhile.
    port, guard = programs._ports()
    guard.close()
    assert port <= first
    for address in '', '127.0.0.1':
        with socket.create_server((address, port + 1)):
            other, guard = programs._ports()
            guard.close()
            assert other > port


def test_a_built_in_modem_is_offered_only_once_it_is_ready():
    lane = SimpleNamespace(command=None, runtime=SimpleNamespace(failure=None, ready=threading.Event()))
    assert not ProgramLane.revive(lane)
    lane.runtime.ready.set()
    assert ProgramLane.revive(lane)


def test_a_built_in_modem_that_stops_while_it_starts_is_reported_then_started_again():
    runtime = SimpleNamespace(failure='its process ended', ready=threading.Event(), told=False)
    restarts = []
    lane = SimpleNamespace(command='', runtime=runtime, restart=lambda: restarts.append(1))
    with pytest.raises(ConnectionAbortedError, match='the built-in modem stopped: its process ended'):
        ProgramLane.revive(lane)
    assert not restarts and not ProgramLane.revive(lane) and restarts


@pytest.mark.parametrize('mode', ['mercury', 'data2g'])
@pytest.mark.parametrize('command, why', [('/nonexistent/modem', 'No such file'), ('/usr/bin/false', 'status 1')])
def test_a_program_that_cannot_start_is_reported_once_then_tried_again(mode, command, why):
    hermetic.guard.admit([command], {})
    station = SimpleNamespace(arbiter=None, cfg=SimpleNamespace(protocols={mode: SimpleNamespace(program=command)}))
    lane = LINKS[mode](station)
    lane.start()
    try:
        for _ in range(2):
            with pytest.raises(ConnectionAbortedError, match=why):
                assert soon(lane.revive)
            with pytest.raises(ConnectionAbortedError, match=why):
                lane.runtime.attach()
            first = lane.runtime
            assert not lane.revive() and lane.runtime is not first
    finally:
        lane.stop()


def test_the_owners_key_limit_holds_for_a_program(monkeypatch):
    made = []

    class Lease(TxLease):
        def __enter__(self):
            made.append(self)
            return self
    station = SimpleNamespace(
        arbiter=SimpleNamespace(lease=lambda **kw: Lease(None, kw['protocol'], kw['emission'], kw['settle_s'],
                                                         'fault', kw['authority'], 1)),
        rig=SimpleNamespace(dial=lambda: 14_105_000),
        cfg=SimpleNamespace(protocols={}, declared_power_w=20,
                            rig=SimpleNamespace(max_key_s=8., ptt=SimpleNamespace(settle_s=.02))))
    lane = LINKS['data2g'](station)
    monkeypatch.setattr(lane, 'dial_exchange', nullcontext)
    lane.lease(500, responding=False)
    assert made[0].longest_s == 8 and made[0].shares_authority


@pytest.mark.parametrize('settings, widths', [
    (dict(name='part97', licence='extra'), ('500', '2300')),
    (dict(name='unregulated', because='a test'), ('500', '2300', '2750'))])
def test_the_original_mercury_is_judged_by_its_own_width(settings, widths, monkeypatch):
    applied, sent = profile(**settings), []

    @contextmanager
    def lease(*, emission, protocol, **_):
        assert protocol == 'mercury'
        applied.check(emission, control=Control.LOCAL)
        sent.append(emission)
        yield SimpleNamespace()
    station = SimpleNamespace(
        arbiter=SimpleNamespace(lease=lambda **kw: lease(**kw)), rig=SimpleNamespace(dial=lambda: 14_105_000),
        cfg=SimpleNamespace(protocols={'mercury': SimpleNamespace(program='mercury')}, declared_power_w=20,
                            rig=SimpleNamespace(max_key_s=35., ptt=SimpleNamespace(settle_s=.02))))
    lane = LINKS['mercury'](station)
    monkeypatch.setattr(lane, 'dial_exchange', nullcontext)
    for width in ('500', '2300', '2750'):
        with nullcontext() if width in widths else pytest.raises(NotPermitted, match='2890 Hz exceeds'):
            lane.lease(width, responding=False)
    assert len(sent) == len(widths)


def test_only_modes_with_an_original_program_take_one(tmp_path):
    path = tmp_path / 'station.toml'
    path.write_text('schema = 1\n[station]\nmycall = "N0CALL"\n[protocols.vara]\nprogram = "/bin/vara"\n')
    with pytest.raises(ConfigError, match='only supported for mercury and data2g'):
        load(path)
