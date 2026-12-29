# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A radio whose USB connection goes and comes back, on stand-in devices only."""
from pathlib import Path
from types import SimpleNamespace as NS
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from hfmodem.core import audio, coexist, quiet, rig as rig_module, usb, volume
from hfmodem.core.audio import AudioError, StationAudio
from hfmodem.core.cat import _Driver
from hfmodem.core.ptt import PttError
from hfmodem.core.regulatory import Control, Unregulated
from hfmodem.core.rig import Rig, RigError, StuckTransmitter
from hfmodem.station import reconnect
from hfmodem.station.arbiter import TxArbiter
from hfmodem.station.link import ProtocolLink, Waveform
from hfmodem.tests.core.fakerig import FakePtt
from hfhost.waits import sleep_until

DIAL = 7_100_000


class World:
    """The one cable, and what the radio at its end is set to."""

    def __init__(self, root):
        self.here, self.serial, self.pause = True, 'A1', 0
        self.dial, self.mode, self.tx, self.level = DIAL, 'PKTUSB', '0', ((41, 'on'),)
        self.restores, self.nodes = True, [root / 'cat', root / 'ptt']
        self.plug()

    def plug(self):
        for node in self.nodes:
            node.touch()
        self.here = True

    def unplug(self):
        self.here = False
        for node in self.nodes:
            node.unlink()

    def port(self, path):
        return (0x10c4, 0xea70, self.serial, Path(path).name) if self.here else None

    def card(self, name, kind):
        return ('08bb', '29b3', '1-2.1') if self.here else None


class Line(FakePtt):
    def __init__(self, world):
        super().__init__()
        self.world, self.port = world, str(world.nodes[1])

    def open(self):
        self.calls.append('open')
        if not self.world.here:
            raise PttError('no such port')
        self.released = self.line = False

    def assert_(self, on):
        if not self.world.here:
            self.calls.append('lost')
            raise PttError('TIOCMBIC failed')
        super().assert_(on)

    def sense(self):
        return super().sense() if self.world.here else None

    def release(self):
        super().release()
        self.released_low = self.released_low and self.world.here


class RadioCat(_Driver):
    def __init__(self, world):
        super().__init__('ftdx10')
        self.world = world

    def open(self):
        self.poisoned = False

    def close(self):
        self.poisoned = True
        self._intervals.clear()

    def _ask(self, answer):
        if self.poisoned or not self.world.here:
            raise RigError('CAT does not answer')
        return answer

    def freq(self):
        return self._ask(self.world.dial)

    def mode_name(self):
        return self._ask(self.world.mode)

    def ptt_state(self, *, _arming=False):
        self.reads_ptt = False

    def read(self, command, prefix):
        assert command == 'TX;'
        return self._ask(self.world.tx)

    def emergency_unkey(self):
        return None


class Card:
    """A duplex stream that runs in real time for as long as the cable holds."""

    def __init__(self, world, callback, blocksize):
        self.world, self.callback, self.blocksize = world, callback, blocksize
        self.channels, self.latency = 1, (.01, .01)
        self._stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    @property
    def active(self):
        return self.thread.is_alive()

    def start(self):
        if not self.world.here:
            raise OSError('no such card')
        self.thread.start()

    def run(self):
        out, began, n = np.zeros((self.blocksize, 1), np.float32), time.monotonic(), 0
        while self.world.here and not self._stopped.is_set():
            at = began + n * self.blocksize / 48000
            time.sleep(max(0, at - time.monotonic()))
            pause, self.world.pause = self.world.pause, 0
            if pause:
                time.sleep(pause)
                began += pause
            self.callback(np.zeros((self.blocksize, 1), np.float32), out, self.blocksize,
                          NS(currentTime=at, inputBufferAdcTime=at, outputBufferDacTime=at + .02), None)
            n += 1

    def stop(self):
        self._stopped.set()
        if self.thread.is_alive():
            self.thread.join(2)

    abort = stop

    def close(self, ignore_errors=True):
        self.stop()


class Link(ProtocolLink):
    waveform = Waveform('ardop', 48000, '500')


@pytest.fixture
def bench(tmp_path, monkeypatch):
    world = World(tmp_path)
    sd = NS(Stream=lambda callback, blocksize, **_: Card(world, callback, blocksize),
            _terminate=lambda: None, _initialize=lambda: None)
    monkeypatch.setitem(sys.modules, 'sounddevice', sd)
    monkeypatch.setattr(usb, 'port', world.port)
    monkeypatch.setattr(usb, 'card', world.card)
    monkeypatch.setattr(volume, 'level', lambda name: world.level if world.here else None)
    monkeypatch.setattr(volume, 'restore', lambda name, level: world.restored.append(level) or world.restores)
    world.restored = []

    def find(name, kind, *, required=False):
        if not world.here:
            raise SystemExit(f'no {kind} device')
        return name

    monkeypatch.setattr(reconnect.devices, 'find_device', find)
    monkeypatch.setattr(reconnect, 'AWAY_S', 3.0)
    monkeypatch.setattr(reconnect, 'ANSWER_S', 1.0)
    card = StationAudio(input_device='fake-in', output_device='fake-out')
    card.open()
    line = Line(world)
    rig = Rig(model='ftdx10', cat=RadioCat(world), ptt=line, profile=Unregulated(because='unit test, no radio present'),
              control=Control.LOCAL, mycall='N0CALL', transmit=True)
    rig._armed, rig.line_state = True, 'low'
    rig.dial()
    told = []
    cfg = NS(audio=NS(input='fake-in', output='fake-out'), declared_power_w=10,
             rig=NS(model='ftdx10', ptt=NS(backend='rts', port=str(world.nodes[1]), settle_s=.01)),
             resolved_profile=dict(cat_port=str(world.nodes[0])))
    station = NS(cfg=cfg, rig=rig, audio=card, arbiter=TxArbiter(card, rig), replay=None, receive=False,
                 tell=told.append, reconnect=None)
    station.reconnect = reconnect.attach(station)
    link = Link(station)
    lane = card.subscribe(audio.StreamLane(48000, depth=8192))
    yield NS(world=world, audio=card, line=line, rig=rig, told=told, station=station, link=link, lane=lane)
    if station.reconnect is not None:
        assert station.reconnect.stop()
    rig._cancel_watchdog()
    card.close()


def send(b, seconds=.3):
    """The link's transmission on a thread of its own, as a protocol's owner makes it."""
    result = []
    thread = threading.Thread(target=lambda: result.append(b.link.transmit(np.full(int(48000 * seconds), .1, np.float32))))
    thread.start()

    def done():
        thread.join(12)
        assert not thread.is_alive()
        return result[0]
    return done


def until(condition, seconds=8):
    assert sleep_until(condition, time.monotonic() + seconds)


def contact(b):
    assert b.station.arbiter.claim_contact('ardop') is not None


def test_a_contact_goes_on_after_a_drop_in_the_middle_of_a_burst(bench):
    contact(bench)
    done = send(bench, 1.0)
    until(lambda: bench.line.line)
    before = len(bench.line.calls)
    bench.world.unplug()
    until(lambda: bench.told)
    assert bench.rig.retired and bench.rig.line_state == 'unconfirmed'
    assert bench.station.arbiter.contact_protocol == 'ardop'
    time.sleep(.5)
    bench.world.plug()
    assert isinstance(done(), int)
    assert bench.told == [reconnect.GONE, reconnect.BACK]
    assert 'assert up' not in bench.line.calls[before:]
    assert not bench.rig.retired and bench.rig.line_state == 'low' and bench.rig._timer is None
    assert bench.world.restored == [((41, 'on'),)]
    assert bench.audio.lost > 24000 and bench.audio.lost_at[-1][1] == bench.audio.lost
    chunks = bench.lane.poll()
    assert any(f.cause == 'timestamp loss' for c in chunks for f in c.faults)
    ends = [(c.at, c.at + len(c.samples)) for c in chunks]
    assert all(a[1] == b[0] for a, b in zip(ends, ends[1:]))
    assert send(bench)() is not None
    assert bench.line.calls[-2:] == ['assert up', 'assert down']


@pytest.mark.parametrize('pause', [.031, .5])
def test_a_contact_goes_on_after_the_card_pauses_in_a_burst(bench, pause):
    contact(bench)
    done = send(bench, 1.0)
    until(lambda: bench.line.line)
    time.sleep(.2)
    bench.world.pause = pause
    assert isinstance(done(), int)
    assert not bench.line.line and not bench.rig.retired and not bench.told
    assert bench.station.arbiter.contact_protocol == 'ardop'
    assert isinstance(send(bench)(), int)
    assert bench.line.calls[-2:] == ['assert up', 'assert down']


def test_a_card_that_stays_stopped_ends_the_burst_as_a_fault(bench, monkeypatch):
    from hfmodem.station import link
    monkeypatch.setattr(link, 'CARD_RESUMES_S', .2)
    contact(bench)
    bench.world.pause = 1.5
    with pytest.raises(audio.BurstDamaged):
        bench.link.transmit(np.full(24000, .1, np.float32))
    assert not bench.line.line


def test_a_waiting_station_listens_again_and_keeps_the_receive_epoch(bench):
    from hfmodem.kestrel.host.station_runtime import StationTransport
    epoch = bench.station.arbiter.receive_boundary
    transport = NS(link=NS(station=bench.station))
    bench.world.unplug()
    time.sleep(.05)
    assert StationTransport._capture_ended(transport) is None
    assert bench.link.transmit(np.zeros(480)) is None and bench.link.refused
    bench.world.plug()
    until(lambda: len(bench.told) == 2)
    assert bench.told[-1] == reconnect.BACK
    assert StationTransport._capture_ended(transport) is None
    assert bench.station.arbiter.receive_boundary == epoch
    assert 'assert up' not in bench.line.calls


def test_it_rides_out_a_plug_that_moves_twice(bench):
    contact(bench)
    opened, cat_open = [], bench.rig.cat.open

    def loosened():
        cat_open()
        if bench.line.calls[-1:] == ['open'] and not opened:
            opened.append(True)
            bench.world.unplug()
            threading.Timer(.3, bench.world.plug).start()

    bench.rig.cat.open = loosened
    bench.world.unplug()
    done = send(bench)
    time.sleep(.2)
    bench.world.plug()
    assert isinstance(done(), int) and opened and not bench.rig.retired


def test_a_radio_that_stays_away_ends_the_contact_as_an_unconfirmed_unkey(bench, monkeypatch):
    monkeypatch.setattr(reconnect, 'AWAY_S', .4)
    contact(bench)
    done = send(bench, 1.0)
    until(lambda: bench.line.line)
    bench.world.unplug()
    assert done() is None
    until(lambda: bench.rig.panic_confirmed is False and not bench.station.reconnect.away)
    assert bench.rig.retired and len(bench.told) == 2 and 'did not come back' in bench.told[1]
    bench.world.plug()
    assert bench.link.transmit(np.zeros(480)) is None
    assert bench.line.calls.count('assert up') == 1


@pytest.mark.parametrize('change', [
    dict(tx='1'), dict(tx='2'), dict(dial=7_103_000), dict(mode='LSB'), dict(restores=False), dict(serial='B2')])
def test_anything_unconfirmed_ends_the_contact(bench, change):
    contact(bench)
    bench.world.unplug()
    done = send(bench)
    until(lambda: bench.told)
    vars(bench.world).update(change)
    bench.world.plug()
    assert done() is None
    until(lambda: bench.rig._panic_confirmed is not None)
    assert bench.rig.retired and reconnect.BACK not in bench.told
    assert 'assert up' not in bench.line.calls


def test_a_stopped_contact_does_not_wait(bench):
    contact(bench)
    allowed = [True]
    bench.world.unplug()
    result = []
    thread = threading.Thread(target=lambda: result.append(bench.link.transmit(
        np.zeros(4800), authority=('station', 0), fence=lambda: allowed[0])))
    thread.start()
    until(lambda: bench.told)
    allowed[0] = False
    thread.join(2)
    assert result == [None]


def test_a_line_that_fails_with_its_port_present_panics_at_once(bench):
    bench.line.refuse_assert = bench.line.stick = bench.line.line = True
    began = time.monotonic()
    with pytest.raises(StuckTransmitter):
        bench.rig.unkey()
    assert time.monotonic() - began < 2.5 and bench.rig._panicked and not bench.rig.adrift


def test_a_rig_nobody_regains_panics_by_itself(bench, monkeypatch):
    monkeypatch.setattr(rig_module, 'ADRIFT_S', .1)
    monkeypatch.setattr(bench.station.reconnect, '_ride', lambda: None)
    bench.world.unplug()
    until(lambda: bench.rig.panic_confirmed is False)
    bench.world.plug()
    bench.line.open()
    with pytest.raises(RigError, match='retired'):
        bench.rig.regain()


@pytest.mark.parametrize('why', ['receive', 'quiet', 'vox', 'serial', 'card'])
def test_devices_that_could_not_be_told_again_are_not_waited_for(bench, monkeypatch, why):
    station = NS(**vars(bench.station))
    bench.rig.unplugged = None
    if why == 'receive':
        station.receive = True
    elif why == 'quiet':
        monkeypatch.setattr(quiet, '_on', True)
    elif why == 'vox':
        monkeypatch.setattr(station.cfg.rig.ptt, 'backend', 'vox')
    elif why == 'serial':
        monkeypatch.setattr(usb, 'port', lambda path: None)
    else:
        monkeypatch.setattr(usb, 'card', lambda name, kind: None)
    assert reconnect.attach(station) is None and bench.rig.unplugged is None


def test_closing_the_station_ends_the_wait(bench):
    contact(bench)
    done = send(bench, 1.0)
    until(lambda: bench.line.line)
    bench.world.unplug()
    until(lambda: bench.told)
    began = time.monotonic()
    assert bench.station.reconnect.stop()
    assert done() is None and time.monotonic() - began < 2.5
    assert bench.rig.retired and bench.told == [reconnect.GONE]


def test_a_detached_card_is_not_alive_and_closes(bench):
    assert bench.audio.detach()
    with pytest.raises(AudioError, match='went away'):
        bench.audio.alive()


def test_a_port_is_its_adapter_and_its_place_on_it(monkeypatch):
    from serial.tools import list_ports
    ports = [NS(device=f'/dev/fake{n}', vid=1, pid=2, serial_number='S', location=f'1-2:1.{n}') for n in (0, 1)]
    ports.append(NS(device='/dev/fake2', vid=1, pid=2, serial_number=None, location='1-3'))
    monkeypatch.setattr(list_ports, 'comports', lambda: ports)
    monkeypatch.setattr(usb, 'sys', NS(platform='linux'))
    first, second = usb.port('/dev/fake0'), usb.port('/dev/fake1')
    assert first == (1, 2, 'S', '1.0') and second == (1, 2, 'S', '1.1')
    ports[0].device, ports[0].location = '/dev/fake7', '1-4:1.0'
    assert usb.port('/dev/fake7') == first and usb.port('/dev/fake0') is None
    assert usb.port('/dev/fake2') is None
    monkeypatch.setattr(usb, 'sys', NS(platform='darwin'))
    assert usb.port('/dev/fake1') == (1, 2, 'S', '/dev/fake1')


def test_the_output_level_is_put_back_and_read_again(monkeypatch):
    control = ['64', 'off']
    said = []

    def amixer(command, **_):
        said.append(command)
        if 'sset' in command:
            control[:] = command[5].split(',')[0], {'unmute': 'on', 'mute': 'off'}[command[6]]
        return NS(returncode=0, stdout='  Limits: Playback 0 - 64\n' + ''.join(
            f'  Front {side}: Playback {control[0]} [64%] [-23.00dB] [{control[1]}]\n' for side in ('Left', 'Right')))

    monkeypatch.setattr(coexist, 'test_run', lambda: False)
    monkeypatch.setattr(volume, 'sys', NS(platform='linux'))
    monkeypatch.setattr(volume, 'subprocess', NS(run=amixer, SubprocessError=subprocess.SubprocessError))
    wanted = ((41, 'on'), (41, 'on'))
    assert volume.level('hw:7,0') == ((64, 'off'), (64, 'off'))
    assert volume.restore('hw:7,0', wanted) and volume.level('hw:7,0') == wanted
    assert ['amixer', '-c', '7', 'sset', 'PCM', '41,41', 'unmute'] in said
    said.clear()
    assert volume.restore('hw:7,0', wanted) and not any('sset' in command for command in said)
