# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from pathlib import Path
import tomllib

import pytest
from hfhost.config import ConfigError

from hfmodem.core import config
from hfmodem.station.listener import Answer, MODES
from hfmodem.tests.station.test_listener import listener as listener


def answer(*, calls=('W9SSJ',), modes=MODES, speaks_first=False, claims=lambda data: False):
    return Answer(frozenset(calls), frozenset(modes), speaks_first, claims)


def connect(listener, mode, called='W9SSJ'):
    if mode == 'vara':
        return listener.receive(mode, 'line', f'CONNECTED K1ABC {called} 500')
    if mode == 'ardop':
        listener.receive(mode, 'line', f'TARGET {called}')
        return listener.receive(mode, 'line', 'CONNECTED K1ABC 500')
    return listener.receive(mode, 'line', f'(4) CONNECTED to K1ABC via {called}')


def shared(listener):
    now = [0.]
    listener.clock = lambda: now[0]
    chat, mail, written = [], [], []
    for mode in MODES:
        listener.hosts[mode] = replace(listener.hosts[mode], write=written.append)
    listener.register(answer(claims=lambda data: data.startswith(b'1 <AWQ>')), chat.append)
    def greeting(link):
        mail.append(link)
        link.write(b'[B2F]\r>')
    listener.register(answer(speaks_first=True), greeting)
    return now, chat, mail, written


@pytest.mark.parametrize('mode', MODES)
def test_single_client_gets_link_at_once(listener, mode):
    links = []
    registration = listener.register(answer(modes=(mode,)), links.append)
    link = connect(listener, mode)
    assert links == [link]
    assert (link.mode, link.caller, link.called) == (mode, 'K1ABC', 'W9SSJ')
    assert link.answer is registration.answer
    listener.receive(mode, 'data', b'hello')
    assert link.read() == b'hello'
    assert link.read() == b''


@pytest.mark.parametrize('mode', MODES)
def test_shared_chat_first_record_routes_buffered_bytes_without_greeting(listener, mode):
    now, chat, mail, written = shared(listener)
    link = connect(listener, mode)
    assert not chat and not mail and not written
    now[0] = 1.
    listener.receive(mode, 'data', b'1 <A')
    assert not chat and not mail
    now[0] = 2.
    listener.receive(mode, 'data', b'WQ> K1ABC')
    assert chat == [link] and not mail and not written
    assert link.read() == b'1 <AWQ> K1ABC'
    now[0] = 4.
    listener.poll()
    listener.receive(mode, 'data', b' next')
    assert link.read() == b' next'
    assert not mail


@pytest.mark.parametrize('mode', MODES)
def test_shared_silence_hands_link_to_speaks_first_at_configured_W(listener, mode):
    now, chat, mail, written = shared(listener)
    assert listener.config is listener.station.cfg.listener
    assert listener.config.answer_wait_s == 3.
    link = connect(listener, mode)
    now[0] = 2.999
    listener.poll()
    assert not chat and not mail and not written
    now[0] = 3.
    listener.poll()
    assert mail == [link] and not chat
    assert written == [b'[B2F]\r>']
    assert len(listener.warnings) == 1
    assert 'answered by more than one client' in listener.warnings[0]


def test_bytes_at_deadline_belong_to_the_selected_speaks_first_client(listener):
    now, chat, mail, written = shared(listener)
    link = connect(listener, 'vara')
    now[0] = 3.
    listener.receive('vara', 'data', b'1 <AWQ>')
    assert not chat and mail == [link]
    assert link.read() == b'1 <AWQ>'


def test_unclaimed_bytes_do_not_trigger_the_silent_caller_fallback(listener):
    now, chat, mail, written = shared(listener)
    link = connect(listener, 'vara')
    listener.receive('vara', 'data', b'unknown application')
    now[0] = 3.
    listener.poll()
    assert not chat and not mail and not written
    assert link.closed
    assert listener.commands['vara'][-1] == 'DISCONNECT'


def test_silence_without_speaks_first_is_not_given_to_a_random_client(listener):
    now, chat, mail, written = shared(listener)
    for registration in tuple(listener._answers):
        listener.unregister(registration)
    listener.register(answer(), chat.append)
    listener.register(answer(), mail.append)
    link = connect(listener, 'pactor')
    now[0] = 3.
    listener.poll()
    assert link.closed and not chat and not mail
    assert listener.commands['pactor'][-1] == 'D'


@pytest.mark.parametrize('mode', MODES)
def test_no_client_leaves_answering_disabled(listener, mode):
    assert connect(listener, mode) is None
    assert not listener.incoming
    assert listener.commands[mode] == [{'vara': 'LISTEN OFF', 'pactor': 'CONTYPE 0',
                                       'ardop': 'LISTEN FALSE'}[mode]]


def test_called_call_and_mode_select_a_client(listener):
    chat, mail = [], []
    listener.register(answer(modes=('vara',)), chat.append)
    listener.register(answer(calls=('W9SSJ-1',), speaks_first=True), mail.append)
    assert connect(listener, 'pactor', 'W9SSJ') is None
    assert connect(listener, 'vara', 'K2XYZ') is None
    link = connect(listener, 'vara', 'W9SSJ-1')
    assert mail == [link] and not chat


def test_answer_call_sets_are_unions_and_unregistration_clears_auxiliaries(listener):
    one = listener.register(answer(calls=('w9ssj',)), lambda link: None)
    two = listener.register(answer(calls=('W9SSJ-1', 'W9SSJ-2')), lambda link: None)
    assert listener.commands['vara'][-2:] == ['MYCALL W9SSJ W9SSJ-1 W9SSJ-2', 'LISTEN ON']
    for mode in ('pactor', 'ardop'):
        assert listener.commands[mode][-3:-1] == ['MYCALL W9SSJ', 'MYAUX W9SSJ-1,W9SSJ-2']
    listener.unregister(two)
    for mode in ('pactor', 'ardop'):
        assert listener.commands[mode][-3:-1] == ['MYCALL W9SSJ', 'MYAUX ,']
    listener.unregister(one)
    assert listener.commands['vara'][-1] == 'LISTEN OFF'
    assert listener.commands['pactor'][-1] == 'CONTYPE 0'
    assert listener.commands['ardop'][-1] == 'LISTEN FALSE'


def test_vara_five_call_limit_warns_about_calls_that_cannot_be_armed(listener):
    listener.register(answer(calls=tuple(f'W9SSJ-{n}' for n in range(1, 7)), modes=('VARA',)),
                      lambda link: None)
    assert listener.commands['vara'][-2] == 'MYCALL W9SSJ-1 W9SSJ-2 W9SSJ-3 W9SSJ-4 W9SSJ-5'
    assert 'W9SSJ-6 cannot be armed' in listener.warnings[-1]
    assert listener._armed_calls['vara'] == tuple(f'W9SSJ-{n}' for n in range(1, 6))


def test_ardop_arms_one_primary_and_ten_auxiliary_calls_and_names_the_overflow(listener):
    from hfmodem.besra.arq.modem import BesraModem
    from hfmodem.besra.host.server import HostServer
    modem = BesraModem(threaded=False)
    host = HostServer(modem, quiet=True)
    replies, commands = [], []
    host._send_cmd = replies.append

    def command(text):
        commands.append(text)
        host._dispatch(text)
    listener.hosts['ardop'] = replace(listener.hosts['ardop'], command=command)
    calls = ('N0CALL', *(f'W9SS{letter}' for letter in 'ABCDEFGHIJK'))
    modem.start(host)
    try:
        listener.register(answer(calls=calls, modes=('ardop',)), lambda link: None)
        assert commands == ['MYCALL N0CALL', 'MYAUX ' + ','.join(calls[1:11]), 'LISTEN TRUE']
        assert modem._session.mycall == calls[0]
        assert modem._session.myaux == calls[1:11]
        assert not any(reply.startswith('FAULT') for reply in replies)
        assert listener.warnings == ['ardop: at most 10 MYAUX calls; W9SSK cannot be armed']
        assert listener._armed_calls['ardop'] == calls[:11]
        listener._answer_calls()
        assert len(commands) == 3 and len(listener.warnings) == 1
    finally:
        modem.stop()


def test_ptc_without_via_can_route_only_an_unambiguous_called_call(listener):
    links = []
    listener.register(answer(), links.append)
    listener.receive('pactor', 'line', '(4) CONNECTED to K1ABC')
    assert len(links) == 1 and links[0].called == 'W9SSJ'
    listener.register(answer(calls=('W9SSJ-1',)), links.append)
    listener.receive('pactor', 'line', '(4) CONNECTED to K2XYZ')
    assert len(links) == 1
    assert 'PTC via CALL support' in listener.warnings[-1]


def test_ardop_target_is_consumed_and_cleared_on_disconnect(listener):
    links = []
    listener.register(answer(), links.append)
    listener.receive('ardop', 'line', 'TARGET W9SSJ')
    listener.receive('ardop', 'line', 'DISCONNECTED')
    listener.receive('ardop', 'line', 'CONNECTED K1ABC 500')
    assert not links
    link = connect(listener, 'ardop')
    assert links == [link]
    listener.receive('ardop', 'line', 'DISCONNECTED')
    assert link.closed
    listener.receive('ardop', 'line', 'CONNECTED K2XYZ 500')
    assert links == [link]


def test_disconnect_cancels_shared_dispatch_timer(listener):
    now, chat, mail, written = shared(listener)
    link = connect(listener, 'vara')
    listener.receive('vara', 'line', 'DISCONNECTED')
    now[0] = 4.
    listener.poll()
    assert link.closed and not chat and not mail and not written


def test_ptc_disconnect_cancels_shared_dispatch_timer(listener):
    now, chat, mail, written = shared(listener)
    link = connect(listener, 'pactor')
    listener.receive('pactor', 'line', '(4) DISCONNECTED fm K1ABC')
    now[0] = 4.
    listener.poll()
    assert link.closed and not chat and not mail and not written


def test_sharing_an_already_armed_call_does_not_reconfigure_modems(listener):
    listener.register(answer(), lambda link: None)
    commands = {mode: list(items) for mode, items in listener.commands.items()}
    listener.register(answer(speaks_first=True), lambda link: None)
    assert listener.commands == commands


def test_listener_wait_loads_from_station_config():
    example = Path(__file__).resolve().parents[5] / 'examples' / 'station.toml'
    raw = tomllib.loads(example.read_text())
    raw['listener'] = {'answer_wait_s': 7.25}
    assert config.parse(raw, environ={}).listener.answer_wait_s == pytest.approx(7.25)
    raw['listener'] = {'answer_wait_typo': 7.25}
    with pytest.raises(ConfigError):
        config.parse(raw, environ={})


@pytest.mark.parametrize('value', [-1, float('inf'), float('nan'), True, '3'])
def test_listener_wait_requires_finite_nonnegative_seconds(value):
    with pytest.raises(ConfigError, match='answer_wait_s'):
        config.Listener(answer_wait_s=value)
