# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost over modem host interfaces: two fake modems joined by a wire that breaks."""
import queue
import threading
import time

import pytest
from hfhost.config import ModemConfig
from hfhost.link import CONNECTED, open_link
from hfhost.testing.fakemodem import FakeModem, ThreadFaults
from hfhost.transcript import Transcript

from hfmodem.radiopost.link import call, exchange
from hfmodem.radiopost.session import Answerer, Caller

from .test_session import NOW, long_mail
from .vectors import message, station


class Joined:
    """Two modems on one air: what one is given to send, the other delivers."""

    def __init__(self, path):
        self.cut = None
        self.crossed = 0
        self.modems = [FakeModem(on_command=lambda line, side=side: self.command(side, line)).start()
                       for side in (0, 1)]
        self.links = []
        for side, modem in enumerate(self.modems):
            link = open_link(ModemConfig(f'modem{side}', modem.cmd_port, modem.data_port), '127.0.0.1',
                             Transcript(str(path / f'{side}.jsonl'), 'test'))
            link.configure(('KK4ODA', 'N0CALL')[side])
            link.attach()
            self.links.append(link)
        self.taken = [0, 0]
        self.running = True
        self.thread = threading.Thread(target=self.carry, daemon=True)
        self.thread.start()

    def command(self, side, line):
        verb = line.split()[0]
        if verb == 'CONNECT':
            self.crossed = 0
            self.taken = [len(modem.received_data) for modem in self.modems]
            for modem in self.modems:
                modem.notify('CONNECTED KK4ODA N0CALL 2300')
        elif verb in ('DISCONNECT', 'ABORT'):
            self.flush()
            self.drop()
        return None

    def drop(self):
        for modem in self.modems:
            if modem.connected:
                modem.notify('DISCONNECTED')

    def flush(self):
        moved = False
        for side, modem in enumerate(self.modems):
            data = bytes(modem.received_data[self.taken[side]:])
            if not data or not modem.connected:
                continue
            self.taken[side] += len(data)
            if self.cut is not None:
                data = data[:max(0, self.cut - self.crossed)]
            self.crossed += len(data)
            if data:
                self.modems[1 - side].send_data(data)
                moved = True
            if self.crossed == self.cut:
                time.sleep(.02)
                self.drop()
        return moved

    def carry(self):
        while self.running:
            if not self.flush():
                time.sleep(.002)

    def close(self):
        self.running = False
        self.thread.join(5)
        for link in self.links:
            link.close()
        for modem in self.modems:
            modem.stop()


@pytest.fixture
def air(tmp_path):
    joined = Joined(tmp_path)
    yield joined
    joined.close()


def mail_call(air, one, two):
    """One call between two stations, each on its own modem; both sessions."""
    up = queue.Queue()
    air.links[1].subscribe(up)
    called = Answerer(two, 'N0CALL', clock=lambda: NOW)

    def answer():
        while up.get(timeout=10).kind != CONNECTED:
            pass
        exchange(air.links[1], called, poll_s=.01)
    faults = ThreadFaults()
    thread = faults.watch('called station', answer)
    caller = call(air.links[0], Caller(one, 'N0CALL', clock=lambda: NOW), connect_s=5, close_s=5)
    thread.join(10)
    air.links[1].unsubscribe(up)
    faults.raise_any()
    assert not thread.is_alive()
    return caller, called


def test_mail_crosses_two_modems_and_the_caller_hangs_up(air, tmp_path):
    one = station(tmp_path, 'facundo', now=NOW, outgoing=('facundo-direct',))
    two = station(tmp_path, 'ana', now=NOW, outgoing=('ana-to-facundo',))
    caller, called = mail_call(air, one, two)
    assert not caller.failure and not called.failure
    assert called.received == [message('facundo-direct')] and caller.received == [message('ana-to-facundo')]
    assert any(line == 'DISCONNECT' for line in air.modems[0].commands)
    assert 'DISCONNECT' not in air.modems[1].commands and 'ABORT' not in air.modems[0].commands


def test_a_broken_link_resumes_on_the_next_call(air, tmp_path):
    one, two = station(tmp_path, 'facundo', now=NOW), station(tmp_path, 'ana', now=NOW)
    one.queue(long_mail('facundo@radiopost.org', 'ana@hampost.org', 6000))
    two.queue(long_mail('ana@hampost.org', 'facundo@radiopost.org', 6000))
    crossed = []
    for cut in (400, 4000, 8500, None):
        air.cut = cut
        caller, called = mail_call(air, one, two)
        assert bool(caller.failure) == (cut is not None)
        crossed.append(air.crossed)
    assert not one.queued() and not two.queued()
    assert len(one.inbox()) == len(two.inbox()) == 1
    assert crossed[-1] < 12000


def test_a_call_nobody_answers(tmp_path):
    modem = FakeModem(on_command=lambda line: ['OK', 'DISCONNECTED'] if line.startswith('CONNECT ') else None).start()
    link = open_link(ModemConfig('modem', modem.cmd_port, modem.data_port), '127.0.0.1',
                     Transcript(str(tmp_path / 'link.jsonl'), 'test'))
    link.configure('KK4ODA')
    link.attach()
    try:
        caller = call(link, Caller(station(tmp_path, 'facundo', now=NOW), 'N0CALL', clock=lambda: NOW),
                      connect_s=5)
        assert caller.failure == 'no link with N0CALL' and not modem.received_data
    finally:
        link.close()
        modem.stop()
