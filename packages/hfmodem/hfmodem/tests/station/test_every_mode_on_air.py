# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A station listening in every mode on one frequency answers a caller in any, through one WMHI port."""
from contextlib import contextmanager
import random
import socket
import threading
from types import SimpleNamespace

import pytest

from hfmodem.core.config import ChainAudio, ProtocolConfig, Ptt, Wmhi
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Control
from hfmodem.station import hosts
from hfmodem.station.arbiter import Identity, TxArbiter
from hfmodem.station.link import LINKS
from hfmodem.tests.brubru.test_station import Rig as BareRig
from hfmodem.tests.station.air import TICK, Air
from hfmodem.tests.station.test_wmhi import Host, free_port, until

#: Each mode, the widest it is called at, and what its station file adds.
MODES = {'pactor': (2400, dict(host='ptc', options={'mylevel': 4})), 'vara': (2750, dict(host='vara')),
         'ardop': (2400, dict(host='ardop')), 'mercury': (2750, dict(host='vara')),
         'data2g': (2300, dict(host='vara')), 'aether': (2300, dict(host='vara')), 'ion': (2450, dict(host='vara')),
         'ohf2800': (2800, dict(host='vara')), 'modem73': (2400, dict(host='vara'))}


def distinct_ports():
    given = set()
    while True:
        port = free_port()
        if not given & {port - 1, port, port + 1}:
            given.add(port)
            yield port


PORTS = distinct_ports()


class Rig(BareRig):
    closed = asynchronous = False

    @contextmanager
    def pin_dial(self):
        yield self.dial()


class Station:
    """Lanes for `modes` on one card, all behind one WMHI port."""

    def __init__(self, card, call, modes, pty, **options):
        self.card, self.call = card, call
        protocols = {}
        for mode in modes:
            ports = {}
            if mode != 'pactor':
                ports['cmd_port'] = next(PORTS)
                ports['data_port'] = ports['cmd_port'] + 1
            extra = dict(MODES[mode][1], **ports)
            if mode == 'pactor':
                extra['pty'] = str(pty)
            if mode in options:
                extra['options'] = options[mode]
            protocols[mode] = ProtocolConfig(enabled=True, **extra)
        self.cfg = SimpleNamespace(
            declared_power_w=10, protocols=protocols, profile=None, selected_rig='ft891', audio_chain='virtual',
            station=SimpleNamespace(mycall=call, id_mode='mode', recognize=False, mark=(), regulatory='unregulated'),
            control=Control.LOCAL, audio=ChainAudio(tx_latency_ms=0.), resolved_profile={}, wmhi=Wmhi(port=next(PORTS)),
            rig=SimpleNamespace(power_w=10, max_key_s=40., ptt=Ptt(settle_s=.04)))
        self.station = SimpleNamespace(audio=card, lanes={}, rig=Rig(card), cfg=self.cfg, enabled=list(modes),
                                       transmissions=[], hosts={})
        self.arbiter = self.station.arbiter = TxArbiter(card, self.station.rig, settle_s=.04, identity=Identity(call))
        self.lanes = self.station.lanes
        for mode in modes:
            self.lanes[mode] = lane = LINKS[mode](self.station)
            card._lanes.append(lane.lane)
            if mode == 'vara':
                card.queues.append(lane.runtime.transport.frames)
            if hasattr(lane, 'start'):
                lane.start()
        self.arbiter.active_protocols = lambda: tuple(name for name, lane in self.lanes.items() if lane.active)
        self.failed = []
        hosts.build(self.cfg, station=self.station, log=lambda line: None, failed=self.failed,
                    retain=self.station.hosts)
        self.halt = threading.Event()
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()
        self.host, self.said = None, []

    def _pump(self):
        while not self.halt.wait(TICK / CARD_RATE_HZ):
            for lane in self.lanes.values():
                lane.poll()

    def attach(self, width):
        self.host = Host(self.cfg.wmhi.port)
        for line, answer in (('CAPABILITIES', 'CAPABILITIES'), ('MODES', 'MODES'), (f'MYCALL {self.call}', 'OK'),
                             (f'BW{width}', 'OK'), ('LISTEN ON', 'OK')):
            self.host.say(line)
            self.seen(answer)
        self.host.data = socket.create_connection(('127.0.0.1', self.host.port + 1), 5)
        self.host.data.settimeout(120)
        self.seen('DATAREADY')

    def seen(self, start, seconds=120):
        while True:
            line = self.host.line(seconds)
            self.said.append(line)
            assert line not in (None, 'WRONG'), self.said
            if line.startswith(start):
                return line

    def read(self, count):
        got = b''
        while len(got) < count and (chunk := self.host.data.recv(4096)):
            got += chunk
        return got

    def close(self):
        if self.host is not None:
            self.host.close()
        try:
            hosts.stop_all(self.station.hosts)
        finally:
            self.halt.set()
            self.pump.join(5)
            for lane in self.lanes.values():
                lane.stop()


def contact(tmp_path, mode, width, *, size=60, noise=.002, called_modes=tuple(MODES), **options):
    """How a contact went: both ends of it, and the seconds of air until it was up."""
    out, back = random.Random(1).randbytes(size), random.Random(2).randbytes(size)
    # PACTOR's answer has to be back within its own cycle.
    with Air(path_ms=10, noise=noise) as air:
        caller = Station(air.card(), 'K1ABC', (mode,), tmp_path / 'caller', **options)
        called = Station(air.card(), 'N0CALL', called_modes, tmp_path / 'called')
        try:
            assert not caller.failed and not called.failed
            for lane in [*caller.lanes.values(), *called.lanes.values()]:
                until(lambda: getattr(lane, 'ready', True), 60)
            air.start()
            caller.attach(width)
            called.attach(max(MODES[m][0] for m in called_modes))
            began = called.card.samples
            caller.host.say('CONNECT K1ABC N0CALL')
            called.seen('CONNECTED')
            caller.seen('CONNECTED')
            took = (called.card.samples - began) / CARD_RATE_HZ
            caller.host.data.sendall(out)
            assert called.read(size) == out
            called.host.data.sendall(back)
            assert caller.read(size) == back
            called.host.data.shutdown(socket.SHUT_WR)
            called.host.say('DISCONNECT')
            for end in (called, caller):
                end.seen('DISCONNECTED')
            return caller, called, took
        finally:
            caller.close()
            called.close()


@pytest.mark.slow
@pytest.mark.realtime
@pytest.mark.posix_only('the PTC serial endpoint is a pty')
@pytest.mark.parametrize('mode,width', [*((mode, MODES[mode][0]) for mode in MODES), ('vara', 500), ('ohf2800', 500)])
def test_a_caller_in_any_mode_is_answered_in_it(tmp_path, mode, width):
    caller, called, _ = contact(tmp_path, mode, width, size=60 if width > 500 else 20)
    assert {line for line in called.said if line.startswith('MODE ')} == {f'MODE {mode.upper()}'}
    assert set(called.arbiter.last_sent) <= {mode, 'ident'}
    assert not [line for end in (caller, called) for line in end.said if line.startswith('SESSIONFAILED')]
