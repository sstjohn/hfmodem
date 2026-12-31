# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`/auto off` in a console that receives VARA, PACTOR and ARDOP at once, against each mode's own modem."""
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.besra.frame import callsign
from hfmodem.besra.arq import session as S
from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.host.server import HostServer
from hfmodem.contact.chat_roam import Roam, Stack, builtin
from hfmodem.contact.vchat import Flow, Operator, Session, State
from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact.wire_profile import ArdopWireProfile
from hfmodem.kestrel.host.vara_modem import VaraHostModem
from hfmodem.kestrel.vara import vara_arq as A
from hfmodem.shrike import p1rx, rxfront
from hfmodem.shrike.arq import State as PtcState
from hfmodem.station.chat import PrivateSession
from hfmodem.station.listener import Host, MODES as EVERY, Service, VARA_HOSTS
from hfmodem.station.listener_chat import Bridge, _Sink, plan
from hfmodem.tests.contact.test_chat_runtime import Fence
from hfmodem.tests.contact.test_listener_chat import ptc_session
from hfmodem.tests.kestrel.test_compression import IO
from hfmodem.tests.station.test_listener import listener as listener

CALL = 'N0CALL'
#: Those with their own modem here; the rest are asked what their modem was told.
MODES = ('vara', 'pactor', 'ardop')
CHANNEL = builtin('vchat20')


class Radio:
    """The three stacks on one listener; `call` puts a caller's request to a mode's receiver."""

    def __init__(self, listener, tmp_path, monkeypatch, *, auto=True):
        self.listener, self.said, self.bridges, stacks = listener, [], {}, []
        self.operator = Operator(auto=auto)
        self.keyed = []
        monkeypatch.setattr(A.VaraStationHandshake, '_send_burst',
                            lambda station, *a, **kw: self.keyed.append('vara') or True)
        listener.mycall = CALL
        listener.table = {CALL: 'sense', CALL + '-1': 'mail'}
        for mode in MODES:
            bridge = self.bridges[mode] = Bridge(mode, CALL)
            bridge.listener = listener
            getattr(self, 'start_' + mode)(bridge, tmp_path / mode)
            listener.hosts[mode] = bridge.host
            listener._armed_calls.pop(mode, None)
        listener.enter(CHANNEL)
        for mode, bridge in self.bridges.items():
            if mode != 'pactor':
                client = bridge.factory()
                client.initialize(CALL)
                flow = Flow(client, lambda hz: None, band=20, channel=plan(CHANNEL, mode),
                            wire_profile=ArdopWireProfile() if mode == 'ardop' else None)
                flow.dial = listener.dial_hz
                bridge.session = Session(client, flow, say=self.said.append, line_state=lambda: False,
                                         mailbox=ChatRows(tmp_path / mode))
                client.event = bridge.session.handle
            bridge.session.say = self.said.append
            bridge.session.operator = self.operator
            bridge.session.flow.state = State.MONITORING
            stacks.append(Stack(mode, bridge.session))
        listener.register(Service('chat', lambda link: self.bridges[link.mode].connected(link),
                                  answers=lambda mode: self.takes(mode)))
        self.bridges['pactor'].native.answers = lambda: True
        self.roam = Roam(listener, stacks, CHANNEL, say=self.said.append)
        self.settle()

    def takes(self, mode):
        return self.bridges[mode].takes_calls() if mode in self.bridges else self.operator.auto

    def start_vara(self, bridge, directory):
        self.vara = VaraHostModem(IO(), bandwidth='500')
        native = bridge.native = PrivateSession(
            _Sink(lambda data: bridge.emit('line', data.decode('ascii').rstrip('\r'))),
            _Sink(lambda data: bridge.emit('data', data)), self.vara, fence=Fence())
        self.vara.start(native)
        native._dispatch('CHAT ON')
        bridge.host = Host(native._dispatch, bridge.receive, write=self.vara.transmit,
                           engaged=lambda: native.state not in ('disconnected', 'listening'))

    def start_ardop(self, bridge, directory):
        self.ardop = BesraModem(threaded=False)
        self.ardop.audio_out = lambda samples: self.keyed.append('ardop')
        native = bridge.native = HostServer(self.ardop, quiet=True)
        native._send_cmd = lambda text: bridge.emit('line', text)
        native._send_data = lambda kind, data: None
        native.modem_accept_caller = bridge.accept_caller
        self.ardop.start(native, threaded=False)
        bridge.host = Host(native._dispatch, bridge.receive, write=self.ardop.transmit,
                           engaged=lambda: self.ardop.state not in ('DISC', 'OFFLINE'))

    def start_pactor(self, bridge, directory):
        directory.mkdir()
        _, self.ptc, _, _ = ptc_session(directory, bridge, builtin('pchat20'))
        self.link = bridge.native.link

        def command(text):
            name, _, value = text.partition(' ')
            return self.link.disconnect() if name == 'D' else self.link._ask(f'#{name} {value}')
        bridge.host = Host(command, bridge.receive, write=self.link.write,
                           engaged=lambda: not self.link.idle or self.link.answering)

    def settle(self):
        for _ in range(4):
            self.vara.poll()
            self.ptc.tick()
            self.roam.tick(0)

    def call(self, mode, called=CALL, *, caller='K1ABC'):
        if mode == 'vara':
            self.vara.station.on_rx_audio(vara_request(called))
            self.vara.poll()
        elif mode == 'ardop':
            payload = callsign.pack_callsign(caller) + callsign.pack_callsign(called)
            self.ardop._session.on_receive(S.CONREQ_MAX[500], payload, 0xFF, True)
        else:
            self.ptc.on_rx_event(rxfront.Event(0., 'connect', '###CONNECT',
                                               connect=p1rx.Connect('Normal', called, False)))

    def answered(self, mode):
        if mode == 'vara':
            return self.vara.station.state not in (A.VaraState.DISCONNECTED, A.VaraState.LISTENING)
        return (self.ardop.state != 'DISC' if mode == 'ardop'
                else self.ptc.arq.state not in (PtcState.DISCONNECTED, PtcState.LISTENING))

    def close(self):
        for bridge in self.bridges.values():
            bridge.session.parking.store.close()
        self.bridges['vara'].native.close()
        self.ardop.stop()


def vara_request(called):
    """The audio of one 500 Hz connect request from K1ABC."""
    sent = []

    class Caller(IO):
        def tx(self, audio):
            sent.append(np.asarray(audio))
            return True
    station = A.VaraStationHandshake(['K1ABC'], Caller(), bw=500)
    original(station).originate(called, 'K1ABC')
    return np.concatenate((np.zeros(4800), *sent, np.zeros(24000)))


SEND_BURST = A.VaraStationHandshake._send_burst


def original(station):
    station._send_burst = SEND_BURST.__get__(station)
    return station


@pytest.fixture
def radio(listener, tmp_path, monkeypatch):
    item = Radio(listener, tmp_path, monkeypatch)
    yield item
    item.close()


@pytest.mark.parametrize('mode', MODES)
def test_each_modem_answers_a_call_with_auto_answer_on(radio, mode):
    radio.call(mode)
    assert radio.answered(mode)


@pytest.mark.parametrize('active', MODES)
@pytest.mark.parametrize('mode', MODES)
def test_auto_off_stops_every_modem_at_once_whichever_is_active(radio, active, mode):
    radio.roam.command(f'/mode {active}')
    radio.roam.command('/auto off')
    radio.vara.poll()
    radio.call(mode)
    assert not radio.answered(mode)
    radio.settle()
    radio.roam.command('/auto on')
    radio.settle()
    radio.call(mode)
    assert radio.answered(mode)


@pytest.mark.parametrize('variant', ['Normal', 'Longpath', 'Robust'])
def test_auto_off_refuses_every_kind_of_pactor_call(radio, variant):
    # PACTOR-3 and PACTOR-4 links are opened by these same calls.
    radio.ptc.robust_callee = True
    radio.roam.command('/auto off')
    radio.settle()
    assert radio.ptc.refuses_call(variant)


def test_auto_answer_off_holds_over_moves_restarts_and_a_session_that_listens_again(radio):
    radio.roam.command('/auto off')
    radio.roam.move(builtin('pchat40'))
    radio.roam.move(builtin('vchat20'))
    for mode in MODES:
        host = radio.listener.hosts[mode]
        radio.listener.drop(mode)
        if mode == 'vara':
            host.command('CHAT ON')         # what a VARA stack sends as it starts, and it listens from there
        radio.listener.add(mode, host)
        radio.bridges[mode].session.monitor()
    radio.settle()
    for mode in MODES:
        radio.call(mode)
        assert not radio.answered(mode)


@pytest.mark.parametrize('mode', MODES)
def test_auto_off_leaves_the_contact_that_is_up_and_holds_once_it_ends(radio, mode):
    host, sent = radio.listener.hosts[mode], []
    up = [True]
    radio.listener.hosts[mode] = replace(host, engaged=lambda: up[0], command=lambda text: (
        sent.append(text), host.command(text))[1])
    radio.roam.command('/auto off')
    radio.roam.tick(0)
    assert sent == []
    up[0] = False
    radio.settle()
    assert sent == [{'vara': 'LISTEN OFF', 'pactor': 'CONTYPE 0', 'ardop': 'LISTEN FALSE'}[mode]]
    radio.call(mode)
    assert not radio.answered(mode)


def test_a_linked_vara_contact_is_engaged_until_it_ends(radio):
    native = radio.bridges['vara'].native
    native.modem_connected('K1ABC', CALL, '500')
    radio.vara.station.state = A.VaraState.CONNECTED
    radio.roam.command('/auto off')
    radio.settle()
    assert radio.bridges['vara'].session.client.connected
    assert not radio.vara._closing and not radio.operator.auto


def test_heard_cqs_are_listed_with_auto_answer_off(radio):
    radio.roam.command('/auto off')
    radio.vara.poll()
    radio.bridges['vara'].native.modem_cqframe('K7QB-5', '500', -3.)
    radio.roam.tick(0)
    radio.listener.receive('ardop', 'fec', b'CQFRAME K1ABC 500')
    assert [entry.call for entry in radio.listener.heard] == ['K7QB', 'K1ABC']
    assert radio.ptc.listening


def with_mail(radio):
    radio.listener.register(Service('mail', lambda link: None))
    radio.roam.command('/auto off')
    radio.settle()


@pytest.mark.parametrize('mode', MODES)
def test_mail_on_its_own_call_still_answers_with_chat_auto_answer_off(radio, mode):
    with_mail(radio)
    assert radio.said[-1] == f'P2P mail still answers {CALL}-1'
    radio.call(mode)
    assert not radio.answered(mode)
    radio.call(mode, CALL + '-1')
    assert radio.answered(mode)


@pytest.mark.parametrize('expired', [False, True])
def test_auto_off_answers_only_the_agreed_call(radio, monkeypatch, expired):
    radio.roam._wait_here('K1ABC', ('ardop',))
    with_mail(radio)
    assert radio.said[-1] == f'P2P mail still answers {CALL}-1'
    radio.call('ardop', caller='W1AW')
    assert not radio.answered('ardop') and not radio.keyed
    if expired:
        deadline = radio.roam.following[-1]
        monkeypatch.setattr(radio.roam, 'clock', lambda: deadline)
    radio.call('ardop')
    assert radio.answered('ardop') is not expired


def test_a_call_we_place_goes_out_under_our_own_call_whatever_mail_answers(radio):
    with_mail(radio)
    assert radio.ardop._session.mycall == radio.ptc.mycall == CALL + '-1'
    for mode, target in (('ardop', 'K1ABC'), ('pactor', 'K1ABC')):
        radio.bridges[mode].session.operator_send = True
        radio.bridges[mode].commands(f'CONNECT {CALL} {target}\r'.encode())
    assert radio.ardop._session.mycall == radio.ptc.mycall == CALL
    assert radio.answered('ardop') and radio.answered('pactor')
    radio.roam.tick(0)
    assert radio.ardop._session.mycall == radio.ptc.mycall == CALL


def test_auto_alone_and_status_say_which_it_is(radio):
    radio.roam.command('/auto')
    on = radio.said[-1]
    radio.roam.command('/auto off')
    radio.roam.command('/auto')
    off = radio.said[-1]
    assert on.startswith('Auto-answer: on') and off.startswith('Auto-answer: off')
    radio.roam.command('/status')
    assert off in radio.said
    radio.roam.command('/auto maybe')
    assert radio.said[-1] == 'usage: /auto [on|off]' and not radio.operator.auto


@pytest.mark.parametrize('mode', MODES)
def test_our_own_cq_is_answerable_with_auto_answer_off(radio, mode):
    radio.roam.command('/auto off')
    session = radio.bridges[mode].session
    session.steps, session.intent = iter(()), 'cq'
    radio.listener.poll()
    radio.vara.poll()
    radio.call(mode)
    assert radio.answered(mode)


def test_a_modem_that_refuses_the_change_is_asked_again(radio):
    host, refusing = radio.listener.hosts['pactor'], [True]

    def command(text):
        if refusing[0]:
            raise RuntimeError('no link')
        return host.command(text)
    radio.listener.hosts['pactor'] = replace(host, command=command)
    radio.roam.command('/auto off')
    radio.roam.tick(0)
    assert sum('did not take the calls to answer' in line for line in radio.listener.warnings) == 1
    refusing[0] = False
    radio.settle()
    radio.call('pactor')
    assert not radio.answered('pactor')


@pytest.mark.parametrize('mode', sorted(set(EVERY) - set(MODES)))
def test_the_other_modes_are_told_too(radio, mode):
    commands = radio.listener.commands[mode]
    off, on = ('LISTEN OFF', 'LISTEN ON') if mode in VARA_HOSTS else ('LISTEN FALSE', 'LISTEN TRUE')
    if mode == 'ohf2800':
        on = 'LISTEN CQ'
    assert commands[-1] == on
    radio.roam.command('/auto off')
    assert commands[-1] == off
    assert radio.listener.answering()[mode]['state'] == 'off'
    radio.roam.command('/auto on')
    radio.settle()
    assert commands[-1] == on


@pytest.fixture
def beaconing(radio, monkeypatch):
    """Real sessions whose beacons take no time on the air; `run(until)` passes the seconds."""
    now, sent = [1000.], []

    def went(mode):
        def steps(*a, **kw):
            sent.append((radio.roam.channel.id, mode))
            return
            yield
        return steps

    def unfit(text):
        raise ValueError('no room')
    radio.roam.clock = lambda: now[0]
    for mode, bridge in radio.bridges.items():
        client = bridge.session.client
        client.clock = lambda: now[0]
        for name in ('cq_steps', 'beacon_steps'):
            monkeypatch.setattr(client, name, went(mode), raising=False)
        monkeypatch.setattr(client, 'check_broadcast', unfit, raising=False)

    def run(until, seconds=900):
        for _ in range(seconds):
            if until():
                return
            now[0] += 1
            radio.vara.poll()
            radio.roam.tick(0)
        raise AssertionError(f'never happened; sent {sent}, said {radio.said[-5:]}')
    radio.sent, radio.run = sent, run
    return radio


def unanswered(radio):
    radio.settle()
    for mode in MODES:
        radio.call(mode)
        assert not radio.answered(mode), mode


def test_auto_off_holds_through_an_advertising_trip_and_home_again(beaconing):
    radio, roam = beaconing, beaconing.roam
    roam.command('/home 14112000')
    roam.command('/auto off')
    roam.command('/advertise 40 every 30 dwell 5')
    for stop in ('vchat40', 'pchat40'):
        radio.run(lambda: roam.hop.advert.stage == 'dwell' and roam.channel.id == stop)
        assert any(at == stop for at, _ in radio.sent)
        unanswered(radio)
    radio.run(lambda: roam.hop.advert.stage is None)
    assert roam.channel.dial_hz == 14_112_000
    unanswered(radio)


def test_auto_off_holds_over_the_timed_beacons_of_an_automatic_hop(beaconing):
    radio, roam = beaconing, beaconing.roam
    roam.command('/auto off')
    roam.command('/beacon hop auto 80 40 every 5')
    for beacons in (1, 2, 3):
        radio.run(lambda: len({at for at, _ in radio.sent}) >= min(beacons, 2) and len(radio.sent) >= beacons
                  and not roam._busy(pending=True))
        unanswered(radio)


def test_a_call_that_completes_as_auto_answer_goes_off_is_named_and_ended(radio):
    session = radio.bridges['vara'].session
    radio.operator.auto = False
    radio.bridges['vara'].native.modem_connected('K1ABC', CALL, '500')
    radio.roam.tick(0)
    assert 'K1ABC was calling; not answered' in radio.said
    assert session.contact is None
