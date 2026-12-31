# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Whole WMHI sessions between two stations' own modems on one simulated channel."""
import random
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from hfmodem.core.config import Ptt
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.station import hosts
from hfmodem.station.arbiter import TxArbiter
from hfmodem.station.link import LINKS
from hfmodem.tests.brubru.test_station import Rig
from hfmodem.tests.station.air import Air
from hfmodem.tests.station.test_wmhi import Host, free_port


class End:
    """One mode's lane on a card of the channel, and a WMHI host on its ports."""

    def __init__(self, air, mode, call, width):
        self.card = air.card()
        self.station = SimpleNamespace(
            audio=self.card, lanes={}, rig=Rig(self.card),
            cfg=SimpleNamespace(declared_power_w=10, protocols={}, profile=None, station=SimpleNamespace(mycall=call),
                                rig=SimpleNamespace(power_w=10, max_key_s=30., ptt=Ptt(settle_s=0))))
        self.station.arbiter = TxArbiter(self.card, self.station.rig)
        self.link = self.station.lanes[mode] = LINKS[mode](self.station)
        self.card._lanes.append(self.link.lane)
        if mode == 'vara':
            self.card.queues.append(self.link.runtime.transport.frames)
        port = free_port()
        self.served = hosts._build(mode, SimpleNamespace(host='vara', cmd_port=0, data_port=0, high_speed=True,
                                                         wmhi_port=port), self.station)
        if hasattr(self.link, 'start'):
            self.link.start()
        self.served.start()
        self.stop = threading.Event()
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()
        self.host, self.call, self.width, self.said = Host(port), call, width, []

    def _pump(self):
        while not self.stop.wait(.005):
            self.link.poll()

    def seen(self, start, seconds=90):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.said.append(self.host.line(until - time.monotonic()))
            assert self.said[-1] is not None, self.said
            if self.said[-1].startswith(start):
                return self.said[-1]
        raise AssertionError(self.said)

    def ready(self):
        self.host.say('CAPABILITIES')
        self.seen('CAPABILITIES')
        for line in (f'MYCALL {self.call}', f'BW{self.width}', 'LISTEN ON'):
            self.host.say(line)
            self.seen('OK')
        self.host.data = socket.create_connection(('127.0.0.1', self.host.port + 1), 5)
        self.seen('DATAREADY')

    def rest(self):
        got = b''
        self.host.data.settimeout(180)
        while chunk := self.host.data.recv(4096):
            got += chunk
        return got

    def close(self):
        self.host.close()
        self.served.stop()
        self.stop.set()
        self.pump.join(5)
        self.link.stop()


@pytest.mark.realtime
@pytest.mark.parametrize('mode, width', [('vara', 2750), ('data2g', 2300), ('ohf2800', 2800), ('ohf2800', 500), ('modem73', 2400)])
def test_a_session_delivers_both_ways_and_says_so_at_both_ends(mode, width):
    out, back = random.Random(1).randbytes(900), random.Random(2).randbytes(700)
    with Air() as air:
        ends = caller, called = [End(air, mode, call, width) for call in ('K1ABC', 'N0CALL')]
        try:
            air.start()
            for end in ends:
                end.ready()
            caller.host.say('CONNECT K1ABC N0CALL')
            assert caller.seen('CONNECTED') == f'CONNECTED K1ABC N0CALL {width}'
            assert called.seen('CONNECTED') == f'CONNECTED K1ABC N0CALL {width}'
            assert any(line.startswith('PENDING') for line in called.said)
            caller.host.data.sendall(out)
            called.host.data.sendall(back)
            got = [b'', b'']
            for i, (end, wants) in enumerate(((called, out), (caller, back))):
                end.host.data.settimeout(180)
                while len(got[i]) < len(wants):
                    got[i] += end.host.data.recv(4096)
            assert got == [out, back]
            caller.seen('BUFFER 0')
            time.sleep(4)                       # VARA's called side has the turn by then, to close in
            called.host.data.shutdown(socket.SHUT_WR)
            called.host.say('DISCONNECT')
            for end in ends:
                assert end.rest() == b''
                end.seen('DISCONNECTED')
                assert end.said[-2] == 'BUFFER 0'
                assert not [line for line in end.said if line.startswith('SESSIONFAILED')]
        except Exception:
            for end in ends:
                end.host.control.settimeout(1)
                try:
                    while (line := end.host.line(1)) is not None:
                        end.said.append(line)
                except OSError:
                    pass
                print(end.call, int(end.card.samples) / CARD_RATE_HZ, end.said[-60:])
            raise
        finally:
            for end in ends:
                end.close()
