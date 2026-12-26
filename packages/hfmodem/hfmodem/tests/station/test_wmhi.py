# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Winlink Modem Host Interface: a host on TCP, and a modem that does what the test says."""
from collections import deque
import os
import queue
import random
import socket
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import hfmodem
from hfhost.client import ModemError
from hfhost.wmhi import Refused, SessionFailed, WmhiClient
from hfmodem.station.ardop_link import ArdopLink
from hfmodem.station.ptc_link import PactorLink
from hfmodem.besra.host.modem_core import LoopbackModem as ArdopLoopback
from hfmodem.besra.host.server import HostServer
from hfmodem.kestrel.host.modem_core import LoopbackModem, ModemCore
from hfmodem.kestrel.host.server import VaraServer
from hfmodem.station import hosts, wmhi

PTY = pytest.mark.posix_only('the PTC serial endpoint is a pty')


class Modem(ModemCore):
    """Takes everything, acknowledges nothing, and ends what it is told to."""
    connected = calling = False

    def __init__(self):
        self.did, self.unacknowledged, self.stubborn = [], 0, False

    def start(self, observer):
        self.observer = observer

    def stop(self):
        self.did.append('stop')

    def set_mycall(self, calls):
        self.did.append(('calls', *calls))

    def set_bandwidth(self, bw):
        self.did.append(('width', bw))

    def set_listen(self, on):
        self.did.append(('listen', on))

    def set_cwid(self, on):
        self.did.append(('cwid', on))

    def connect(self, src, dst, vias=None):
        self.did.append(('connect', src, dst))
        self.calling = True

    def up(self, src='K1ABC', dst='N0CALL', bw='500'):
        self.connected, self.calling = True, False
        self.observer.modem_connected(src, dst, bw)

    def down(self, orderly=True, lost=0):
        self.observer.modem_over(orderly, lost)
        self.connected = False
        self.unacknowledged = 0
        self.observer.modem_disconnected()

    def transmit(self, blob):
        self.did.append(bytes(blob))
        self.unacknowledged += len(blob)

    def acknowledge(self, count):
        self.unacknowledged -= count
        self.observer.modem_buffer(self.unacknowledged)

    def disconnect(self):
        self.did.append('disconnect')
        self.end()

    def abort(self):
        self.did.append('abort')
        self.end(False, self.unacknowledged)

    def end(self, *how):
        if self.stubborn:
            return
        if self.connected:
            self.down(*how)
        elif self.calling:
            self.calling = False
            self.observer.modem_disconnected()


class Host:
    def __init__(self, port):
        self.port, self.data, self._read = port, None, b''
        self.control = socket.create_connection(('127.0.0.1', port), 5)

    def say(self, line):
        self.control.sendall(line.encode('latin-1') + b'\r')

    def line(self, seconds=5):
        self.control.settimeout(seconds)
        while b'\r' not in self._read:
            chunk = self.control.recv(4096)
            if not chunk:
                return None
            self._read += chunk
        line, _, self._read = self._read.partition(b'\r')
        return line.decode()

    def told(self, *lines):
        for line in lines:
            assert self.line() == line

    def quiet(self):
        with pytest.raises(TimeoutError):
            self.line(.4)

    def ask(self, line, *answers):
        self.say(line)
        self.told(*answers or ('OK',))

    def arm(self):
        self.data = socket.create_connection(('127.0.0.1', self.port + 1), 5)
        self.told('DATAREADY')

    def ready(self, listen=False):
        self.say('CAPABILITIES')
        assert self.line().startswith('CAPABILITIES WMHI=1.1 ')
        self.told('BUSY OFF')
        self.ask('MYCALL K1ABC K1ABC-0 K1ABC-T')
        self.ask('BW500')
        self.arm()
        if listen:
            self.ask('LISTEN ON')

    def call(self):
        self.ready()
        self.ask('CONNECT K1ABC-T N0CALL', 'OK', 'CONNECTING 120000')

    def close(self):
        for sock in (self.control, self.data):
            if sock is not None:
                sock.close()


def until(what, seconds=5):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end
        time.sleep(.01)


def free_port():
    """A port whose next one is free too, below those the system hands out."""
    while True:
        port = random.randrange(20000, 30000)
        try:
            for each in (port, port + 1):
                socket.create_server(('127.0.0.1', each)).close()
        except OSError:
            continue
        return port


@pytest.fixture
def station():
    modems = []

    def factory():
        modems.append(Modem())
        return modems[-1]
    native = VaraServer(cmd_port=0, data_port=0, modem_factory=LoopbackModem)
    native.start_background()
    server = wmhi.WmhiServer(native, wmhi.serve_with(factory),
                             wmhi.Profile('hfmodem-Test', (500, 2300), ('BUSY', 'CWID')), port=free_port())
    server.start()
    clients = []

    def attach():
        clients.append(Host(server.port))
        return clients[-1]
    try:
        yield SimpleNamespace(attach=attach, modems=modems, server=server, native=native)
    finally:
        for client in clients:
            client.close()
        server.stop()
        native.stop()


@pytest.fixture
def host(station):
    host = station.attach()
    until(lambda: station.modems)
    host.modem = station.modems[0]
    return host


# -- lines and discovery

def test_lines_end_in_cr_and_a_bad_one_is_one_wrong():
    lines = wmhi.Lines()
    assert lines.feed(b'MYCALL K1ABC\r') == ['MYCALL K1ABC']
    assert lines.feed(b'\nBW500\r\n\rLIS') == ['BW500', None]
    assert lines.feed(b'TEN ON\r') == ['LISTEN ON']
    assert lines.feed(b'A\nB\r\xff\r' + b'x' * 513 + b'\r' + b'x' * 512 + b'\r') == [None, None, None, 'x' * 512]


def test_nothing_is_answered_before_capabilities(host):
    host.ask('MYCALL K1ABC', 'WRONG')
    host.say('CAPABILITIES')
    said = host.line()
    assert said == (f'CAPABILITIES WMHI=1.1 PROFILE=HF NAME=hfmodem-Test VER={hfmodem.__version__} '
                    'KEYING=MODEM BW=500,2300 FEATURES=BUSY,CWID')
    host.told('BUSY OFF')
    host.modem.observer.modem_busy(True)
    host.told('BUSY ON')
    host.ask('CAPABILITIES', said)
    host.quiet()


def test_what_each_setting_takes(host):
    host.ready()
    for line in ('', 'BW1000', 'BW', 'MYCALL', 'MYCALL AB', 'MYCALL K1ABC-16', 'MYCALL K1ABC-07',
                 'MYCALL A11 A12 A13 A14 A15 A16', 'LISTEN', 'CWID', 'RETRIES 5', 'PTTREADY', 'CHAT ON', 'VERSION',
                 'CONNECT K1ABC', 'CONNECT W1AW N0CALL', 'CONNECT K1ABC N0CALL VIA W1AW'):
        host.ask(line, 'WRONG')
    for line in ('BW2300', 'MYCALL A11 A12-R A13-L A14-T A15-15', 'CWID ON', 'CWID OFF', 'COMPRESSION FILES',
                 'PUBLIC ON', 'WINLINK SESSION', 'P2P SESSION', 'CHAT OFF', 'ABORT', 'DISCONNECT'):
        host.ask(line)
    assert ('width', '2300') in host.modem.did and ('cwid', True) in host.modem.did


def test_a_call_needs_everything_ready(host):
    host.say('CAPABILITIES')
    host.line(), host.line()
    for line in ('MYCALL K1ABC', 'BW500', None):
        host.ask('CONNECT K1ABC N0CALL', 'WRONG')
        host.ask(line) if line else host.arm()
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 120000')
    host.ask('CONNECT K1ABC N0CALL', 'WRONG')
    host.ask('BW2300', 'WRONG')


# -- calls

def test_a_session_from_call_to_goodbye(host):
    host.call()
    assert host.modem.did[-1] == ('connect', 'K1ABC-T', 'N0CALL')
    host.modem.up()
    host.told('CONNECTED K1ABC-T N0CALL 500')
    host.data.sendall(b'GET / HTTP/1.0\r\n')
    host.told('BUFFER 16')
    host.modem.observer.modem_data_received(b'\x00\xffhello')
    assert host.data.recv(100) == b'\x00\xffhello'
    host.ask('DISCONNECT')
    host.modem.acknowledge(10)
    host.told('BUFFER 6')
    assert 'disconnect' not in host.modem.did
    host.data.shutdown(socket.SHUT_WR)
    until(lambda: host.modem.did[-1] == 'disconnect')


@pytest.mark.parametrize('eof_first', [True, False])
def test_the_link_closes_once_both_goodbyes_are_in(host, eof_first):
    host.call()
    host.modem.stubborn = True
    host.modem.up()
    host.line()
    host.data.sendall(b'last')
    host.told('BUFFER 4')
    first, second = ((lambda: host.data.shutdown(socket.SHUT_WR), lambda: host.ask('DISCONNECT')) if eof_first
                     else (lambda: host.ask('DISCONNECT'), lambda: host.data.shutdown(socket.SHUT_WR)))
    first()
    time.sleep(.3)
    assert 'disconnect' not in host.modem.did
    second()
    until(lambda: 'disconnect' in host.modem.did)
    host.modem.observer.modem_data_received(b'and theirs')
    host.modem.acknowledge(4)
    host.told('BUFFER 0')
    host.modem.down()
    host.told('BUFFER 0', 'DISCONNECTED')
    assert host.data.recv(100) == b'and theirs' and host.data.recv(100) == b''
    host.data.close()
    host.ask('CONNECT K1ABC N0CALL', 'WRONG')
    host.arm()
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 120000')


@pytest.mark.parametrize('orderly, lost, said', [
    (True, 0, []), (True, 3, ['SESSIONFAILED DATA_LOST']),
    (False, 0, ['SESSIONFAILED DELIVERY_FAILED']), (False, 3, ['SESSIONFAILED DELIVERY_FAILED'])])
def test_how_a_link_that_ends_by_itself_is_told(host, orderly, lost, said):
    host.call()
    host.modem.up()
    host.line()
    host.modem.down(orderly, lost)
    host.told(*said, 'BUFFER 0', 'DISCONNECTED')


def test_bytes_a_departing_modem_took_were_not_delivered(host):
    host.call()
    host.modem.up()
    host.line()
    host.modem.observer.modem_over(True, 0)
    host.data.sendall(b'late')
    until(lambda: b'late' in host.modem.did)
    host.modem.unacknowledged = 0
    host.modem.observer.modem_disconnected()
    host.told('SESSIONFAILED DATA_LOST', 'BUFFER 0', 'DISCONNECTED')


@pytest.mark.parametrize('held_up', [False, True])
def test_bytes_the_session_never_read_were_not_delivered(host, held_up):
    host.call()
    host.modem.up()
    host.line()
    if held_up:             # read from the connection, behind the modem's report
        host.modem.observer._late = lambda: (host.modem.down(), host.data.sendall(b'mail'), time.sleep(.3))
        host.modem.observer._post('_late')
    else:                   # still in the connection, which is read no further for now
        host.modem.unacknowledged = wmhi.WAITING_LIMIT
        host.data.sendall(b'first')
        until(lambda: b'first' in host.modem.did)
        time.sleep(.3)
        host.data.sendall(b'mail')
        host.modem.down()
    assert to_the_end(host)[-3:] == ['SESSIONFAILED DATA_LOST', 'BUFFER 0', 'DISCONNECTED']


def test_bytes_a_modem_dropped_before_it_told_the_end_were_not_delivered(host):
    host.call()
    host.modem.up()
    host.line()
    host.modem.transmit, host.modem.connected = host.modem.did.append, False
    host.data.sendall(b'late')
    until(lambda: b'late' in host.modem.did)
    host.modem.down()
    host.told('SESSIONFAILED DATA_LOST', 'BUFFER 0', 'DISCONNECTED')


def test_draining_has_a_limit(host, monkeypatch):
    monkeypatch.setattr(wmhi, 'DRAIN_S', .5)
    host.call()
    host.modem.up()
    host.line()
    host.data.sendall(b'stuck')
    host.told('BUFFER 5')
    host.ask('DISCONNECT')
    host.told('SESSIONFAILED DRAIN_TIMEOUT', 'BUFFER 0', 'DISCONNECTED')
    assert 'abort' in host.modem.did


def test_stopping_a_call_and_a_session(host, monkeypatch):
    host.call()
    host.ask('DISCONNECT', 'OK', 'DISCONNECTED')
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 120000')
    host.ask('ABORT', 'OK', 'DISCONNECTED')
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 120000')
    host.modem.up()
    host.line()
    host.ask('ABORT', 'OK', 'SESSIONFAILED ABORTED', 'BUFFER 0', 'DISCONNECTED')


@pytest.mark.parametrize('up', [False, True])
def test_a_late_end_belongs_to_its_own_call(host, up):
    host.call()
    host.modem.stubborn = True
    if up:
        host.modem.up()
        host.line()
        host.ask('ABORT')
    else:
        host.ask('DISCONNECT')
    time.sleep(2.5)
    host.ask('CONNECT K1ABC N0CALL', 'WRONG')
    aborts = host.modem.did.count('abort')
    host.ask('ABORT')
    until(lambda: host.modem.did.count('abort') == aborts + 1)
    host.modem.stubborn = False
    host.modem.end(False, 0)
    host.told(*['SESSIONFAILED ABORTED', 'BUFFER 0'] * up, 'DISCONNECTED')
    if up:
        host.arm()
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 120000')
    host.modem.up()
    host.told('CONNECTED K1ABC N0CALL 500')


def test_a_modem_that_never_ends_its_call_is_let_go(host, monkeypatch):
    monkeypatch.setattr(wmhi, '_STOP_S', .3)
    host.call()
    host.modem.stubborn = True
    host.ask('ABORT')
    assert host.line() is None
    until(lambda: 'stop' in host.modem.did)


def test_a_link_nobody_wants_ends_before_the_next_call(host):
    host.ready()
    host.modem.stubborn = True
    host.modem.up('N0CALL', 'K1ABC')
    until(lambda: 'abort' in host.modem.did)
    host.ask('CONNECT K1ABC N0CALL', 'WRONG')
    host.modem.stubborn = False
    host.modem.down(False)
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 120000')
    host.quiet()


def test_a_call_ends_before_its_stated_bound(host, monkeypatch):
    monkeypatch.setattr(wmhi, 'CONNECTING_S', 2.4)
    host.ready()
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 2400', 'DISCONNECTED')


# -- answering

def test_calls_are_taken_only_while_the_host_can_have_one(host):
    listens = lambda: [what[1] for what in host.modem.did if what[0] == 'listen']
    host.say('CAPABILITIES')
    host.line(), host.line()
    for line in ('LISTEN ON', 'MYCALL K1ABC-0', 'BW500'):
        host.ask(line)
    assert not listens()
    host.arm()
    until(lambda: listens() == [True])
    host.modem.observer.modem_pending()
    host.told('PENDING 20000')
    host.modem.observer.modem_pending(cancel=True)
    host.told('CANCELPENDING')
    host.modem.observer.modem_pending()
    host.told('PENDING 20000')
    host.modem.up('N0CALL', 'K1ABC')
    host.told('CONNECTED N0CALL K1ABC-0 500')
    host.modem.down()
    host.told('BUFFER 0', 'DISCONNECTED')
    until(lambda: listens() == [True, False])


@pytest.mark.parametrize('command', ['LISTEN OFF', 'DISCONNECT', 'ABORT'])
def test_a_host_may_turn_a_call_away(host, command):
    host.ready(listen=True)
    host.modem.observer.modem_pending()
    host.told('PENDING 20000')
    host.ask(command, 'OK', 'CANCELPENDING')
    until(lambda: 'abort' in host.modem.did)
    host.ask('CONNECT K1ABC N0CALL', 'OK', 'CONNECTING 120000')


def test_a_detection_that_comes_to_nothing_is_cancelled(host, monkeypatch):
    monkeypatch.setattr(wmhi, 'PENDING_S', 2.3)
    host.ready(listen=True)
    host.modem.observer.modem_pending()
    host.told('PENDING 2300', 'CANCELPENDING')


# -- hfhost's client

def test_the_client_calls_sends_and_learns_the_end(station):
    with WmhiClient(station.server.port) as client:
        modem = station.modems[0]
        assert (client.name, client.widths, client.features) == ('hfmodem-Test', (500, 2300), {'BUSY', 'CWID'})
        with pytest.raises(Refused):
            client.configure('K1ABC', width=1000)
        client.configure('K1ABC', width=500)
        modem.connect = lambda src, dst: modem.observer.modem_disconnected()
        with pytest.raises(ModemError, match='did not answer'):
            client.connect('N0CALL')
        modem.connect = lambda src, dst: modem.up(src, dst)
        for lost, wrong in ((0, None), (4, 'DATA_LOST')):
            assert client.connect('N0CALL') == ('K1ABC', 'N0CALL', '500')
            client.send(b'mail')
            until(lambda: client.buffer == 4)
            modem.observer.modem_data_received(b'theirs')
            assert client.recv(5) == b'theirs'
            modem.disconnect = lambda lost=lost: modem.down(True, lost)
            if wrong:
                with pytest.raises(SessionFailed, match=wrong):
                    client.finish()
            else:
                client.finish()
        assert client.answer(.3) is None
        modem.set_listen = lambda on: on and modem.up('N0CALL', 'K1ABC')
        assert client.answer(5) == ('N0CALL', 'K1ABC', '500')


@pytest.mark.parametrize('when', ['after the end', 'as it ends'])
def test_the_client_never_takes_bytes_past_the_end_for_delivered(station, when):
    with WmhiClient(station.server.port) as client:
        modem = station.modems[0]
        client.configure('K1ABC', width=500)
        modem.connect = lambda src, dst: modem.up(src, dst)
        client.connect('N0CALL')
        if when == 'as it ends':
            sock = client._data

            def sendall(data):
                modem.down()
                until(lambda: station.server._host.armed is None)
                sock.sendall(data)
            client._data = SimpleNamespace(sendall=sendall, shutdown=sock.shutdown, close=sock.close)
        else:
            modem.down()
            until(lambda: client._state == 'idle')
        client.send(b'mail')
        with pytest.raises(SessionFailed, match='DATA_LOST'):
            client.finish()
        client.connect('N0CALL')
        modem.down()
        client.finish()


# -- one host, and how it goes

def test_one_host_at_a_time_over_both_interfaces(station, host):
    host.ready()
    second = station.attach()
    assert second.line() is None
    for port in (station.native.cmd_port, station.native.data_port):
        with socket.create_connection(('127.0.0.1', port), 5) as native:
            assert native.recv(10) == b''
    with socket.create_connection(('127.0.0.1', station.server.data_port), 5) as extra:
        assert extra.recv(10) == b''
    host.close()
    until(lambda: 'stop' in host.modem.did)
    natives = []

    def native_answers():
        natives[:] = [socket.create_connection(('127.0.0.1', port), 5)
                      for port in (station.native.cmd_port, station.native.data_port)]
        natives[0].sendall(b'MYCALL K1ABC\r')
        try:
            return natives[0].recv(100)
        except ConnectionResetError:
            return b''
    until(native_answers)
    assert station.attach().line() is None
    for sock in natives:
        sock.close()


def test_a_data_connection_waits_for_capabilities(station, host):
    with socket.create_connection(('127.0.0.1', station.server.data_port), 5) as early:
        assert early.recv(10) == b''


@pytest.mark.parametrize('goes', ['payload', 'eof', 'control'])
def test_a_host_that_breaks_off_loses_the_pair(host, goes):
    host.call()
    if goes == 'payload':
        host.data.sendall(b'too soon')
    elif goes == 'eof':
        host.data.shutdown(socket.SHUT_WR)
    else:
        host.control.shutdown(socket.SHUT_WR)
    until(lambda: host.modem.did[-2:] == ['abort', 'stop'])
    assert host.data.recv(10) == b'' and host.line() is None


def reset(sock):
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
    sock.close()


def test_a_connection_reset_as_it_is_made_costs_only_itself(station):
    for _ in range(20):
        reset(socket.create_connection(('127.0.0.1', station.server.port), 5))

    def answered():
        # Resets still in the queue have the modem first, and this one is then turned away.
        host = station.attach()
        try:
            host.call()
            return host
        except (AssertionError, AttributeError, OSError):
            host.close()
    host = None
    for _ in range(50):
        if host := answered():
            break
        time.sleep(.1)
    host.modem = station.modems[-1]
    host.modem.up()
    host.line()
    for _ in range(20):
        reset(socket.create_connection(('127.0.0.1', station.server.data_port), 5))
    host.ask('ABORT', 'OK', 'SESSIONFAILED ABORTED', 'BUFFER 0', 'DISCONNECTED')
    for _ in range(20):
        reset(socket.create_connection(('127.0.0.1', station.server.data_port), 5))
    time.sleep(.3)
    assert station.server._thread.is_alive()


def test_a_host_is_read_only_while_little_waits(host):
    host.call()
    host.modem.up()
    host.line()
    host.data.settimeout(1)
    with pytest.raises(TimeoutError):
        while True:
            host.data.sendall(b'x' * 65536)
    assert wmhi.WAITING_LIMIT <= host.modem.unacknowledged < wmhi.WAITING_LIMIT + 8192


def test_iamalive_comes_from_the_modem(host, monkeypatch):
    host.say('CAPABILITIES')
    host.line(), host.line()
    monkeypatch.setattr(wmhi, 'ALIVE_S', .1)
    asked = queue.SimpleQueue()
    host.modem.request_heartbeat = asked.put
    # The first is 30 s away, set as the host attached.
    monkeypatch.setattr(wmhi.time, 'monotonic', lambda now=time.monotonic: now() + 31)
    reply = asked.get(timeout=5)
    host.quiet()
    reply()
    host.told('IAMALIVE')


# -- the ARDOP modem, which its own server lends

@pytest.fixture
def ardop():
    modem = ArdopLoopback()
    port = free_port()
    served = hosts._build('ardop', SimpleNamespace(host='ardop', cmd_port=0, data_port=0, wmhi_port=port))
    served.server.modem = modem
    served.start()
    clients = []
    try:
        yield SimpleNamespace(native=served.server, modem=modem, port=port, clients=clients, served=served)
    finally:
        for client in clients:
            client.close()
        assert served.stop()


def native_pair(server):
    control = socket.create_connection(('127.0.0.1', server.control_port), 5)
    return control, socket.create_connection(('127.0.0.1', server.data_port), 5)


def ask_native(control, line):
    control.sendall(line + b'\r')
    got = b''
    while b'\r' not in got:
        chunk = control.recv(4096)
        if not chunk:
            return b''
        got += chunk
    return got


def test_ardop_is_lent_and_given_back_as_it_was(ardop):
    control, data = native_pair(ardop.native)
    assert ask_native(control, b'VERSION').endswith(b' WMHI=%d\r' % ardop.port)
    for line in (b'MYCALL N0CALL', b'MYAUX N0CALL-5', b'ARQBW 1000FORCED', b'PROTOCOLMODE FEC'):
        ask_native(control, line)
    control.close(), data.close()
    until(lambda: ardop.native._cmd_sock is None and ardop.native._pairs._active is None)

    host = Host(ardop.port)
    ardop.clients.append(host)
    host.say('CAPABILITIES')
    assert ' NAME=hfmodem-ARDOP ' in (said := host.line()) and said.endswith(' FEATURES=CWID')
    host.ask('MYCALL K1ABC K1ABC-5')
    host.ask('BW200')
    host.arm()
    host.ask('CONNECT K1ABC-5 W1AW', 'OK', 'CONNECTING 120000')
    host.told('CONNECTED K1ABC-5 W1AW 200')
    assert ardop.modem._mycall == 'K1ABC-5' and ardop.modem._myaux == ('K1ABC',)
    host.data.sendall(b'echo')
    assert host.data.recv(10) == b'echo'
    host.data.shutdown(socket.SHUT_WR)
    host.say('DISCONNECT')
    said = [host.line()]
    while said[-1] != 'DISCONNECTED':
        said.append(host.line())
    assert not any(line.startswith('SESSIONFAILED') for line in said)
    host.close()
    until(lambda: not ardop.native._pairs._lent)
    modem = ardop.modem
    assert (modem._mycall, modem._myaux, modem._bandwidth, modem._bw_forced, modem._protocolmode, modem._listen) == (
        'N0CALL', ('N0CALL-5',), 1000, True, 'FEC', False)


def refused_goodbye(monkeypatch):
    """The real ARDOP modem, its contact over, and a station that will not send its identification."""
    from hfmodem.besra.arq import session as S
    from hfmodem.besra.host.modem_core import TransmitRefused
    from hfmodem.tests.besra.test_auxiliary_controls import setup
    from hfmodem.tests.besra.test_closing_identification import connect
    modem, server, *_ = setup()
    for line in ('MYCALL N0CALL', 'MYAUX N0CALL-5', 'PROTOCOLMODE FEC'):
        server._dispatch(line)
    taken = []
    monkeypatch.setattr(server, '_pairs', SimpleNamespace(take_back=lambda: taken.append(True)))
    link = ArdopLink(server)
    link.start(Mock())
    link.set_mycall(['K1ABC', 'K1ABC-5'])
    link.set_listen(True)
    session, sid = connect(modem)
    session.on_receive(S.DISC, b'', sid, True)

    def refuse(samples):
        raise TransmitRefused('the station has another contact')
    modem.audio_out = refuse
    assert modem.identification_pending
    return modem, server, link, taken


def test_ardop_has_its_own_settings_back_though_an_identification_is_owed(monkeypatch):
    modem, server, link, taken = refused_goodbye(monkeypatch)
    began = time.monotonic()
    link.stop()
    server.take_back()
    assert time.monotonic() - began < 2 and taken
    assert modem.identification_pending and modem._closing_id[1][0] == 'K1ABC'
    assert (modem._mycall, modem._session.mycall, modem._myaux, modem._protocolmode, modem._listen) == (
        'N0CALL', 'N0CALL', ('N0CALL-5',), 'FEC', server._cfg['LISTEN'] == 'TRUE')


def test_one_setting_refused_leaves_the_others_put_back(monkeypatch):
    modem, server, link, taken = refused_goodbye(monkeypatch)

    def refuse(call):
        raise ValueError('no')
    monkeypatch.setattr(modem, 'restore_mycall', refuse)
    link.stop()
    server.take_back()
    assert taken and modem._mycall == 'K1ABC'
    assert (modem._myaux, modem._protocolmode) == (('N0CALL-5',), 'FEC')


def test_the_modems_own_server_stops_though_its_wmhi_host_does_not():
    did = []

    def stop(timeout):
        raise RuntimeError('the WMHI host did not retire')
    served = hosts.Served('ardop', SimpleNamespace(stop=lambda timeout: did.append(timeout) or True), (), True,
                          wmhi=SimpleNamespace(stop=stop))
    with pytest.raises(RuntimeError):
        served.stop()
    assert did and did[0] >= 1


def test_nothing_changes_where_it_is_off():
    served = hosts._build('ardop', SimpleNamespace(host='ardop', cmd_port=0, data_port=0, wmhi_port=0))
    served.start()
    try:
        assert served.wmhi is None and len(served.endpoints) == 2
        control, data = native_pair(served.server)
        assert b'WMHI' not in ask_native(control, b'VERSION')
        control.close(), data.close()
    finally:
        served.stop()


def test_an_ardop_call_nobody_answers_ends(monkeypatch):
    modem, told = ArdopLoopback(), []
    modem.connect = lambda target, repeats: None
    link = ArdopLink(HostServer(modem))
    link.start(SimpleNamespace(modem_disconnected=lambda: told.append('over')))
    link.set_mycall(['K1ABC'])
    link.connect('K1ABC', 'W1AW')
    link.modem_newstate('ISS')
    assert not told
    link.modem_newstate('DISC')
    link.modem_newstate('DISC')
    assert told == ['over']


@pytest.mark.parametrize('how', ['the host', 'the limit'])
def test_an_ardop_call_stops_at_once(monkeypatch, how):
    from hfmodem.besra.arq.modem import BesraModem
    if how == 'the limit':
        monkeypatch.setattr(wmhi, 'CONNECTING_S', 3.)
    modem, sent = BesraModem(), []
    modem.audio_out = sent.append
    native = HostServer(modem, control_port=0, quiet=True)
    native.start()
    server = wmhi.WmhiServer(native, wmhi.serve_with(lambda: ArdopLink(native)), wmhi.profile('ardop'),
                             port=free_port())
    server.start()
    host = Host(server.port)
    try:
        host.say('CAPABILITIES')
        assert ' NAME=hfmodem-ARDOP ' in host.line()
        for line in ('MYCALL K1ABC', 'BW500'):
            host.ask(line)
        host.arm()
        host.ask('CONNECT K1ABC W1AW', 'OK', f'CONNECTING {wmhi.CONNECTING_S * 1000:.0f}')
        until(lambda: sent)
        if how == 'the host':
            host.ask('DISCONNECT', 'OK')
        host.told('DISCONNECTED')
        keyed = len(sent)
        assert modem.state.name == 'DISC' and keyed == 1
        time.sleep(3)
        assert len(sent) == keyed
    finally:
        host.close()
        server.stop()
        native.stop()


# -- VARA, whose modem the station's chat may also reserve

def test_vara_is_reserved_for_the_host_and_free_again_after_it():
    from hfmodem.station.link import KestrelLink
    from hfmodem.tests.kestrel.test_station_runtime import station as vara_station
    radio, sent = vara_station()
    radio.cfg.station = SimpleNamespace(mycall='K1ABC')
    link = KestrelLink(radio)
    radio.lanes = {'vara': link}
    port = free_port()
    served = hosts._build('vara', SimpleNamespace(host='vara', cmd_port=0, data_port=0, high_speed=True,
                                                  wmhi_port=port), radio)
    link.start()
    served.start()
    reservation, host = link.runtime.attachments, Host(port)
    try:
        host.say('CAPABILITIES')
        assert ' NAME=hfmodem-VARA ' in host.line()
        for line in ('MYCALL K1ABC', 'BW500'):
            host.say(line)
        host.arm = lambda: setattr(host, 'data', socket.create_connection(('127.0.0.1', port + 1), 5))
        host.arm()
        seen = lambda what: next(line for line in iter(host.line, None) if line == what)
        seen('DATAREADY')
        host.say('CONNECT K1ABC N0CALL')
        seen('CONNECTING 120000')
        until(lambda: sent)
        with pytest.raises(RuntimeError):
            reservation.reserve('chat')
        host.say('DISCONNECT')
        seen('DISCONNECTED')
        host.say('CONNECT K1ABC N0CALL')
        seen('CONNECTING 120000')
        host.say('ABORT')
        seen('DISCONNECTED')
        host.close()
        until(lambda: not served.server._pairs._lent)
        reservation.reserve('chat')
        reservation.release('chat')
    finally:
        host.close()
        served.stop()
        link.stop()


# -- PACTOR, whose modem is a program's to attach to through the PTC serial name

class PtcOwner:
    """The station's PTC with a simulated station at the far end, and one thread that owns both."""
    from hfmodem.shrike.station_runtime import StationPtcRuntime as _Real
    lend, take_back, withdraw = _Real.lend, _Real.take_back, _Real.withdraw
    _restore, serving = _Real._restore, _Real.serving

    def __init__(self, name):
        from hfmodem.shrike.ptc import PtcHost, SimPeer
        self.endpoint, self.failure, self._loan, self.served = str(name), None, None, 0
        self.active, self.tx, self._stop = False, SimpleNamespace(p4_probe=None), threading.Event()
        self.peer, self.work = SimPeer(), queue.SimpleQueue()
        self.host = PtcHost(self.peer, mycall='N0CALL')
        self.host._store('MYLEVEL', '3')
        self.mylevel = 3
        self.peer.attach(self.host)
        self.link = SimpleNamespace(station=SimpleNamespace(transmissions=deque(maxlen=256)))
        self.host.arq.rx_listener = self.link.station.transmissions.append
        self._opened = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        assert self._opened.wait(5)

    def _run(self):
        from hfmodem.shrike.serial_endpoint import PtcSerialEndpoint
        while not self._stop.is_set():
            self._endpoint = PtcSerialEndpoint(self.host, endpoint=self.endpoint)
            self._endpoint.open()
            self.served += 1
            self._opened.set()
            while self._endpoint.service(timeout=.002) and not self._stop.is_set():
                while not self.work.empty():
                    self.work.get()()
                self.host.tick()
            self._endpoint.close()
            self._restore(self._endpoint)

    def fade(self):
        self.peer.pump = lambda: (self.peer._to_far.clear(), self.peer._to_near.clear())

    def stop(self, timeout=5):
        self._stop.set()
        self._thread.join(timeout)
        return not self._thread.is_alive()


@pytest.fixture
def pactor(tmp_path):
    runtime, port = PtcOwner(tmp_path / 'ptc'), free_port()
    server = SimpleNamespace(runtime=runtime, start=runtime.start, stop=runtime.stop,
                             lend=runtime.lend, take_back=runtime.take_back)
    front = wmhi.WmhiServer(server, wmhi.serve_with(lambda: PactorLink(runtime)), wmhi.profile('pactor'), port=port)
    runtime.start()
    runtime.before = dict(runtime.host.settings)
    front.start()
    host = Host(port)
    try:
        host.say('CAPABILITIES')
        assert ' NAME=hfmodem-PACTOR ' in (said := host.line()) and said.endswith(' BW=500,2400')
        yield runtime, host
    finally:
        host.close()
        front.stop()
        assert runtime.stop()


def pactor_ready(host, *lines):
    for line in ('MYCALL K1ABC K1ABC-5', 'BW2400', *lines):
        host.ask(line)
    host.arm()


def to_the_end(host):
    said = [host.line(20)]
    while said[-1] not in ('DISCONNECTED', None):
        said.append(host.line(20))
    return said


def received(host, count):
    got = b''
    host.data.settimeout(20)
    while len(got) < count:
        got += host.data.recv(4096)
    return got


@PTY
def test_a_pactor_session_both_ways_and_the_ptc_given_back(pactor):
    runtime, host = pactor
    pactor_ready(host)
    assert runtime.host.settings['CONTYPE'] == '0' and runtime.before['CONTYPE'] == '3'
    host.ask('CONNECT K1ABC-5 W1AW', 'OK', 'CONNECTING 120000')
    host.told('CONNECTED K1ABC-5 W1AW 2400')
    message = random.Random(4).randbytes(3000)
    host.data.sendall(message)
    until(lambda: message in bytes(runtime.peer.received), 20)
    runtime.work.put(lambda: runtime.peer.send(b'and back'))
    assert received(host, 8) == b'and back'
    with pytest.raises(FileNotFoundError):
        os.open(runtime.endpoint, os.O_RDWR | os.O_NOCTTY)
    host.data.shutdown(socket.SHUT_WR)
    host.say('DISCONNECT')
    said = to_the_end(host)
    counts = [int(line.split()[1]) for line in said if line.startswith('BUFFER')]
    assert counts[0] == 3000 and counts[-1] == 0 and len(set(counts)) > 2
    assert not any(line.startswith('SESSIONFAILED') for line in said)
    assert runtime.host.settings['MYCALL'] == 'K1ABC-5'
    host.close()
    until(lambda: runtime.served == 2)
    until(lambda: not runtime._endpoint.attached)
    assert runtime.host.settings == runtime.before
    os.close(os.open(runtime.endpoint, os.O_RDWR | os.O_NOCTTY))


@PTY
def test_pactor_goes_as_high_as_the_station_is_set_whatever_a_program_left(pactor):
    runtime, host = pactor
    for owner, left, narrow, wide in ((3, '4', '2', '3'), (4, '1', '2', '4'), (1, '4', '1', '1')):
        runtime.mylevel = owner
        runtime.host._store('MYLEVEL', left)
        for width, level in ((500, narrow), (2400, wide)):
            host.ask(f'BW{width}')
            assert runtime.host.settings['MYLEVEL'] == level
    assert [wmhi.profile('pactor', mylevel=level).widths for level in (1, 2, 3, 4)] == [
        (500,), (500,), (500, 2400), (500, 2400)]


@PTY
def test_a_pactor_call_taken_and_closed_by_the_other_station(pactor):
    runtime, host = pactor
    pactor_ready(host, 'LISTEN ON')
    until(lambda: runtime.host.settings['CONTYPE'] == '3')

    def call():
        runtime.peer._far.on_host_connect('W1AW', 'K1ABC')
        runtime.peer.pump()
    runtime.work.put(call)
    host.told('PENDING 20000')
    runtime.work.put(lambda: runtime.peer.send(b'1w1aw\rhello'))
    host.told('CONNECTED W1AW K1ABC 2400')
    assert received(host, 5) == b'hello'
    runtime.work.put(lambda: runtime.peer._far.on_host_disconnect())
    assert to_the_end(host) == ['BUFFER 0', 'DISCONNECTED']


@PTY
def test_a_pactor_link_that_runs_out_says_so(pactor):
    runtime, host = pactor
    pactor_ready(host)
    host.ask('CONNECT K1ABC W1AW', 'OK', 'CONNECTING 120000')
    host.told('CONNECTED K1ABC W1AW 2400')
    host.data.sendall(b'first')
    until(lambda: b'first' in bytes(runtime.peer.received), 20)
    runtime.work.put(runtime.fade)
    host.data.sendall(b'second')
    assert 'SESSIONFAILED DELIVERY_FAILED' in to_the_end(host)
    # A call nobody answers ends too, and takes no session with it.
    host.arm()
    host.ask('CONNECT K1ABC W1AW', 'OK', 'CONNECTING 120000')
    host.told('DISCONNECTED')


@PTY
def test_pactor_is_not_lent_while_a_program_has_the_ptc(tmp_path):
    runtime = PtcOwner(tmp_path / 'ptc')
    runtime.start()
    try:
        fd = os.open(runtime.endpoint, os.O_RDWR | os.O_NOCTTY)
        os.write(fd, b'\r')
        until(lambda: runtime._endpoint.attached)
        assert not runtime.lend()
        os.close(fd)
        until(lambda: runtime.served == 2)
        silent = os.open(runtime.endpoint, os.O_RDWR | os.O_NOCTTY)
        assert not runtime.lend() and not runtime._endpoint.attached
        os.write(silent, b'\r')
        until(lambda: runtime._endpoint.attached)
        os.close(silent)
        until(lambda: runtime.served == 3)
        runtime.active = True
        assert not runtime.lend()
        runtime.active = False
        assert runtime.lend()
        runtime.take_back()
        assert runtime._loan is None
    finally:
        assert runtime.stop()
