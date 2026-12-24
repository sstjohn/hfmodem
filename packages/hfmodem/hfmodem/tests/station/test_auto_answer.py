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
from hfmodem.contact.vchat import Flow, Mailbox, Operator, Session, State
from hfmodem.contact.wire_profile import ArdopWireProfile
from hfmodem.kestrel.host.vara_modem import VaraHostModem
from hfmodem.kestrel.vara import vara_arq as A
from hfmodem.shrike import p1rx, rxfront
from hfmodem.shrike.arq import State as PtcState
from hfmodem.station.chat import PrivateSession
from hfmodem.station.listener import Answer, Host, MODES
from hfmodem.station.listener_chat import Bridge, _Sink, chat_record, plan
from hfmodem.tests.contact.test_chat_runtime import Fence
from hfmodem.tests.contact.test_listener_chat import ptc_session
from hfmodem.tests.kestrel.test_compression import IO
from hfmodem.tests.station.test_listener import listener as listener

CALL = 'N0CALL'
CHANNEL = builtin('vchat20')


class Radio:
    """The three stacks on one listener; `call` puts a caller's request to a mode's receiver."""

    def __init__(self, listener, tmp_path, monkeypatch, *, auto=True):
        self.listener, self.said, self.bridges, stacks = listener, [], {}, []
        self.operator = Operator(auto=auto)
        self.keyed = []
        monkeypatch.setattr(A.VaraStationHandshake, '_send_burst',
                            lambda station, *a, **kw: self.keyed.append('vara') or True)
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
                                         mailbox=Mailbox(tmp_path / mode))
                client.event = bridge.session.handle
            bridge.session.say = self.said.append
            bridge.session.operator = self.operator
            bridge.session.flow.state = State.MONITORING
            stacks.append(Stack(mode, bridge.session))
        listener.register(Answer(frozenset({CALL}), frozenset(MODES), speaks_first=False, claims=chat_record),
                          lambda link: self.bridges[link.mode].connected(link),
                          answers=lambda mode: self.bridges[mode].session.takes_calls)
        self.bridges['pactor'].native.answers = lambda: True
        self.roam = Roam(listener, stacks, CHANNEL, say=self.said.append)
        self.settle()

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

    def call(self, mode, called=CALL):
        if mode == 'vara':
            self.vara.station.on_rx_audio(vara_request(called))
            self.vara.poll()
        elif mode == 'ardop':
            payload = callsign.pack_callsign('K1ABC') + callsign.pack_callsign(called)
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
    radio.listener.register(Answer(frozenset({CALL + '-1'}), frozenset(MODES), speaks_first=True,
                                   claims=lambda data: False), lambda link: None)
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
