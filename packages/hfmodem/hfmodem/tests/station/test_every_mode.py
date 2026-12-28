# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One WMHI port over several modems: which of them has the call, and what the host hears of it."""
import random
import socket
from types import SimpleNamespace

import pytest

from hfhost.wmhi import WmhiClient
from hfmodem.kestrel.host.modem_core import LoopbackModem
from hfmodem.core.config import ProtocolConfig, Wmhi
from hfmodem.kestrel.host.server import VaraServer
from hfmodem.station import every_mode, hosts, wmhi
from hfmodem.tests.station.test_wmhi import Host, Modem, free_port, until

PROFILES = {'vara': wmhi.Profile('a', (500, 2300, 2750), ('BUSY',)),
            'ardop': wmhi.Profile('b', (200, 500, 2000), ('CWID',)),
            'mercury': wmhi.Profile('c', (500, 2300))}


class Named(Modem):
    refuses = broken = gone = False

    def start(self, observer):
        if self.broken:
            raise RuntimeError('no decoder')
        super().start(observer)

    def set_mycall(self, calls):
        if self.refuses:
            raise ValueError('too long')
        super().set_mycall(calls)

    def set_bandwidth(self, bw):
        if self.gone:
            raise ConnectionAbortedError('its owner stopped')
        super().set_bandwidth(bw)

    def set_listen(self, on):
        if self.gone:
            raise ConnectionAbortedError('its owner stopped')
        super().set_listen(on)

    @property
    def listens(self):
        return [what[1] for what in self.did if what[0] == 'listen'][-1:] == [True]


@pytest.fixture
def port():
    """`attach()` gives a host in front of three modems, each with a server of its own."""
    modems = {mode: Named() for mode in PROFILES}
    servers = {mode: VaraServer(cmd_port=0, data_port=0, modem_factory=LoopbackModem) for mode in modems}
    for server in servers.values():
        server.start_background()
    fronts = {mode: (wmhi.serve_with(lambda mode=mode: modems[mode]), PROFILES[mode]) for mode in modems}
    server = wmhi.WmhiServer(every_mode.Servers(lambda: list(servers.values())),
                             every_mode.serve_all(lambda: fronts, 'vara'),
                             every_mode.profile(PROFILES.values()), port=free_port())
    server.start()
    hosts = []

    def attach():
        hosts.append(Host(server.port))
        return hosts[-1]
    try:
        yield SimpleNamespace(attach=attach, server=server, servers=servers, fronts=fronts, **modems)
    finally:
        for host in hosts:
            host.close()
        server.stop()
        for each in servers.values():
            each.stop()


def ready(port, *, width=2750, modes=True):
    host = port.attach()
    host.say('CAPABILITIES')
    said = host.line()
    host.told('BUSY OFF')
    if modes:
        host.ask('MODES', 'MODES VARA ARDOP MERCURY')
    host.ask('MYCALL N0CALL')
    host.ask(f'BW{width}')
    host.arm()
    host.ask('LISTEN ON')
    host.capabilities = said
    return host


def test_the_port_offers_what_its_modes_do_between_them(port):
    said = ready(port).capabilities
    assert ' NAME=hfmodem ' in said and said.endswith(' BW=200,500,2000,2300,2750 FEATURES=BUSY,CWID,MODES')


@pytest.mark.parametrize('width, each', [
    (2750, dict(vara='2750', ardop='2000', mercury='2300')),
    (2000, dict(vara='500', ardop='2000', mercury='500')),
    (200, dict(ardop='200'))])
def test_every_mode_listens_that_fits_the_width(port, width, each):
    ready(port, width=width)
    for mode in PROFILES:
        modem = getattr(port, mode)
        assert modem.listens == (mode in each)
        assert [bw for what, *bw in modem.did if what == 'width'] == ([[each[mode]]] if mode in each else [])


@pytest.mark.parametrize('mode', PROFILES)
def test_a_call_in_any_mode_is_the_hosts(port, mode):
    host, modem = ready(port), getattr(port, mode)
    modem.observer.modem_pending()
    host.told(f'MODE {mode.upper()}', 'PENDING 20000')
    modem.up(bw='')
    width = min(2750, max(PROFILES[mode].widths))
    host.told(f'MODE {mode.upper()}', f'CONNECTED K1ABC N0CALL {width}')
    host.data.sendall(b'hello')
    host.told('BUFFER 5')
    assert modem.did[-1] == b'hello'
    modem.observer.modem_data_received(b'there')
    assert host.data.recv(9) == b'there'
    modem.acknowledge(5)
    host.told('BUFFER 0')
    modem.down()
    host.told('BUFFER 0', 'DISCONNECTED')
    others = [getattr(port, other) for other in PROFILES if other != mode]
    assert not [what for other in others for what in other.did if what in (b'hello', 'disconnect', 'abort')]


def test_a_host_that_never_asked_hears_nothing_the_draft_lacks(port):
    host = ready(port, modes=False)
    port.ardop.up(bw='500')
    host.told('PENDING 20000', 'CONNECTED K1ABC N0CALL 500')


def test_two_modes_hearing_one_call_are_one_pending(port):
    host = ready(port)
    port.vara.observer.modem_pending()
    host.told('MODE VARA', 'PENDING 20000')
    port.ardop.observer.modem_pending()
    port.vara.observer.modem_pending(cancel=True)
    host.quiet()
    port.ardop.up(bw='500')
    host.told('MODE ARDOP', 'CONNECTED K1ABC N0CALL 500')


def test_a_pending_ends_with_the_last_mode_that_heard_it(port):
    host = ready(port)
    for modem in (port.vara, port.mercury):
        modem.observer.modem_pending()
    host.told('MODE VARA', 'PENDING 20000')
    port.mercury.observer.modem_pending(cancel=True)
    host.quiet()
    port.vara.observer.modem_pending(cancel=True)
    host.told('CANCELPENDING')


def test_turning_a_call_away_stops_every_mode_that_heard_it(port):
    host = ready(port)
    for modem in (port.vara, port.mercury):
        modem.observer.modem_pending()
    host.told('MODE VARA', 'PENDING 20000')
    host.ask('ABORT', 'OK', 'CANCELPENDING')
    assert [getattr(port, mode).did.count('abort') for mode in PROFILES] == [1, 0, 1]


def test_what_another_mode_reports_leaves_the_link_alone(port):
    host = ready(port)
    port.ardop.up(bw='500')
    host.told('MODE ARDOP', 'PENDING 20000', 'CONNECTED K1ABC N0CALL 500')
    port.vara.observer.modem_pending()
    port.vara.observer.modem_pending(cancel=True)
    port.vara.observer.modem_data_received(b'stray')
    port.mercury.observer.modem_disconnected()
    port.vara.up()
    host.quiet()
    assert port.vara.did[-1] == 'abort'
    host.data.settimeout(.2)
    with pytest.raises(TimeoutError):
        host.data.recv(9)
    port.ardop.down()
    host.told('BUFFER 0', 'DISCONNECTED')


def test_the_host_calls_in_the_mode_it_names(port):
    host = ready(port)
    host.ask('CONNECT N0CALL K1ABC', 'OK', 'CONNECTING 120000')
    assert port.vara.did[-1] == ('connect', 'N0CALL', 'K1ABC')
    host.ask('MODE ARDOP', 'WRONG')                 # not during a call
    host.ask('ABORT', 'OK', 'DISCONNECTED')
    host.ask('MODE PSK31', 'WRONG')
    host.ask('MODE ARDOP')
    host.ask('CONNECT N0CALL K1ABC', 'OK', 'CONNECTING 120000')
    port.ardop.up('N0CALL', 'K1ABC', '2000')
    host.told('MODE ARDOP', 'CONNECTED N0CALL K1ABC 2000')


def test_a_call_in_a_mode_the_width_leaves_out_is_refused(port):
    host = ready(port, width=200)
    host.ask('CONNECT N0CALL K1ABC', 'WRONG')
    host.ask('MODE ARDOP')
    host.ask('CONNECT N0CALL K1ABC', 'OK', 'CONNECTING 120000')


def test_the_channel_is_busy_while_any_mode_says_so(port):
    host = ready(port)
    port.vara.observer.modem_busy(True)
    host.told('BUSY ON')
    port.mercury.observer.modem_busy(True)
    port.vara.observer.modem_busy(False)
    host.quiet()
    port.mercury.observer.modem_busy(False)
    host.told('BUSY OFF')


def test_a_mode_that_cannot_use_the_calls_stays_silent(port):
    port.ardop.refuses = True
    ready(port)
    assert port.vara.listens and port.mercury.listens and not port.ardop.listens


def test_calls_no_mode_can_use_are_refused(port):
    for mode in PROFILES:
        getattr(port, mode).refuses = True
    host = port.attach()
    host.say('CAPABILITIES')
    host.line()
    host.told('BUSY OFF')
    host.ask('MYCALL N0CALL', 'WRONG')


@pytest.mark.parametrize('where', ['attaching', 'starting'])
def test_a_mode_that_fails_leaves_the_others_answering(port, where):
    if where == 'starting':
        port.vara.broken = True
    else:
        def fails(make):
            raise RuntimeError('its decoder stopped')
        port.fronts['vara'] = fails, PROFILES['vara']
    host = port.attach()
    host.say('CAPABILITIES')
    host.line()
    host.told('BUSY OFF')
    host.ask('MODES', 'MODES ARDOP MERCURY')
    host.ask('MYCALL N0CALL')
    host.ask('BW2300')
    host.arm()
    host.ask('LISTEN ON')
    port.mercury.up(bw='500')
    host.told('MODE MERCURY', 'PENDING 20000', 'CONNECTED K1ABC N0CALL 500')


def test_a_mode_that_did_not_start_is_stopped(port):
    port.vara.broken = True
    ready(port, modes=False)
    assert port.vara.did == ['stop'] and port.ardop.listens


@pytest.mark.parametrize('when', ['width', 'after a session'])
def test_a_mode_that_fails_later_leaves_the_others_answering(port, when):
    host = ready(port, modes=False)
    port.vara.observer.modem_busy(True)
    host.told('BUSY ON')
    port.vara.gone = True
    if when == 'width':
        host.ask('BW2300', 'OK', 'BUSY OFF')
    else:
        port.ardop.up(bw='500')
        host.told('PENDING 20000', 'CONNECTED K1ABC N0CALL 500')
        port.ardop.down()
        host.told('BUFFER 0', 'DISCONNECTED', 'BUSY OFF')
        host.arm()
    assert port.vara.did[-1] == 'stop'
    until(lambda: port.mercury.listens)
    port.mercury.up(bw='500')
    host.told('PENDING 20000', 'CONNECTED K1ABC N0CALL 500')


def test_the_modes_are_lent_together_and_given_back(port):
    program = socket.create_connection(('127.0.0.1', port.servers['mercury'].cmd_port), 5)
    data = socket.create_connection(('127.0.0.1', port.servers['mercury'].data_port), 5)
    until(lambda: not port.servers['mercury'].lend())
    assert port.attach().line() is None
    program.close()
    data.close()
    until(port.servers['mercury'].lend)
    port.servers['mercury'].take_back()
    host = ready(port)
    assert not any(server.lend() for server in port.servers.values())
    host.close()
    until(lambda: all('stop' in getattr(port, mode).did for mode in PROFILES))
    for server in port.servers.values():
        until(server.lend)
        server.take_back()


def test_the_client_learns_the_mode(port):
    with WmhiClient(port.server.port) as client:
        assert client.modes() == ('VARA', 'ARDOP', 'MERCURY')
        client.configure('N0CALL', width=2750)
        client.call_in('mercury')
        until(lambda: port.mercury.did)
        port.mercury.connect = lambda src, dst, vias=None: port.mercury.up(src, dst, '2300')
        assert client.connect('K1ABC') == ('N0CALL', 'K1ABC', '2300') and client.mode == 'MERCURY'


def test_a_random_run_of_reports_never_mixes_two_links():
    rng = random.Random(4)
    said = []

    class Observer:
        def __getattr__(self, name):
            return lambda *args: said.append((name, *args))
    modems = {mode: Named() for mode in PROFILES}
    both = every_mode.EveryMode(modems, {mode: PROFILES[mode].widths for mode in modems}, 'vara')
    both.start(Observer())
    both.set_mycall(['N0CALL'])
    both.set_bandwidth('2300')
    both.set_listen(True)
    up = None
    for _ in range(3000):
        mode = rng.choice(list(modems))
        what = rng.choice(['pending', 'cancel', 'up', 'data', 'down'])
        ear = modems[mode].observer
        if what in ('pending', 'cancel'):
            ear.modem_pending(what == 'cancel')
        elif what == 'up' and up is None:
            up = mode
            ear.modem_connected('K1ABC', 'N0CALL', '500')
            assert said[-2:] == [('modem_mode', mode), ('modem_connected', 'K1ABC', 'N0CALL', '500')]
        elif what == 'data':
            count = len(said)
            ear.modem_data_received(b'x')
            assert (len(said) > count) == (mode == up)
        elif what == 'down' and mode == up:
            up = None
            ear.modem_disconnected()
            assert ('modem_disconnected',) in said[-3:]
    pending = False
    for name, *args in said:
        if name == 'modem_pending':
            assert args == [pending]
            pending = not pending
        elif name == 'modem_connected':
            pending = False


def test_a_mode_that_can_answer_any_narrower_caller_does():
    class Wide(LoopbackModem):
        answers_any_width = True

        def set_bandwidth(self, bw, *, answer_max=None):
            self.set = bw, answer_max

    modem = Wide()
    every_mode.EveryMode({'vara': modem}, {'vara': (500, 2300, 2750)}, 'vara').set_bandwidth('2400')
    assert modem.set == ('2300', '2300')


@pytest.mark.parametrize('protocol, modes', [(ProtocolConfig(enabled=True), ()),
                                             (ProtocolConfig(enabled=True, host='vara'), ('ardop',))])
def test_a_session_with_none_of_the_ports_modes_is_ready_without_it(protocol, modes):
    """The station file's port is not for a chat or a mail session that runs other modes."""
    failed = []
    served = hosts.build(SimpleNamespace(protocols={'vara': protocol}, wmhi=Wmhi(free_port(), modes)),
                         log=lambda line: None, failed=failed)
    try:
        assert not failed and hosts.TOGETHER not in served
    finally:
        hosts.stop_all(served)
