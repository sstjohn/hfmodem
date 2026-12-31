# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from pathlib import Path
import tomllib

import pytest
from hfhost.config import ConfigError

from hfmodem.core import config
from hfmodem.contact.chat_roam import builtin
from hfmodem.station.listener import ANSWER_WAIT_S, MODES, TYPED, VARA_HOSTS, Service, evidence
from hfmodem.tests.station.test_listener import listener as listener


def table(listener, **services):
    listener.table = {'W9SSJ': 'sense', **{'W9SSJ-' + ssid.lstrip('_'): name for ssid, name in services.items()}}


#: The modes whose callsigns carry an SSID. The others' callers have only the plain call.
WITH_SSID = tuple(mode for mode in MODES if mode not in TYPED)


def connect(listener, mode, called='W9SSJ'):
    if mode in VARA_HOSTS or mode == 'sabir':
        return listener.receive(mode, 'line', f'CONNECTED K1ABC {called} 500')
    if mode in TYPED:
        return listener.receive(mode, 'line', f'CONNECTED K1ABC {called} 50')
    if mode == 'ardop':
        listener.receive(mode, 'line', f'TARGET {called}')
        return listener.receive(mode, 'line', 'CONNECTED K1ABC 500')
    return listener.receive(mode, 'line', f'(4) CONNECTED to K1ABC via {called}')


@pytest.fixture
def desk(listener):
    """A listener with every service running, each recording the links it is given."""
    now = [0.]
    listener.clock = lambda: now[0]
    listener.config = config.Listener()
    listener.now, listener.taken, listener.given_up, listener.sent = now, [], [], []
    for mode in MODES:
        listener.hosts[mode] = replace(listener.hosts[mode], write=listener.sent.append)
    table(listener, _1='bbs', _2='chat', _3='sense', _10='mail')
    for name, introduce in [('chat', lambda link: b''), ('bbs', lambda link: b''),
                            ('mail', lambda link: b'[HFM-1-B2FHM$]\r;FW: W9SSJ\r')]:
        listener.register(Service(name, lambda link, name=name: listener.taken.append((name, link)),
                                  lambda link, name=name: listener.given_up.append((name, link)),
                                  introduce=introduce))
    return listener


GREETING = b'[HFM-1-B2FHM$]\r;FW: W9SSJ\rW9SSJ BBS. Type H for help.\rW9SSJ>\r'


@pytest.mark.parametrize('data, wanted', [
    (b'5 <AWQ>', 'chat'), (b'15 de K1ABC <R+25>3 BBS', 'chat'), (b'8 de K1A~#', 'chat'), (b'5 <AW', None), (b'5 <AW\r', None),
    (b'[Pat-0.16-B2FHM$]\r', 'mail'), (b';FW: K1ABC\r', 'mail'), (b'; hello\r[RMS Express-1.7-B2FHM$]\r', 'mail'),
    (b'[Pat-0.16-B2FHM$]', None), (b'[FBB-7-FHM$]\r', 'text'), (b'hello\r', 'text'), (b'hello', None),
    (b'\r', 'blank'), (b'\r\n', 'blank'), (b' ', None), (b'', None)])
def test_first_bytes_say_what_a_caller_wants(data, wanted):
    assert evidence(data) == wanted


def test_a_typed_line_that_opens_with_a_number_is_text_once_the_wait_is_over():
    assert evidence(b'73 de K1ABC\r') is None
    assert evidence(b'73 de K1ABC\r', late=True) == 'text'
    assert evidence(b'; hello\r') is None
    assert evidence(b'; hello\r', late=True) == 'text'


@pytest.mark.parametrize('mode', WITH_SSID)
@pytest.mark.parametrize('ssid, name', [('1', 'bbs'), ('2', 'chat'), ('10', 'mail')])
def test_a_listed_ssid_goes_straight_to_its_service(desk, mode, ssid, name):
    link = connect(desk, mode, 'W9SSJ-' + ssid)
    assert desk.taken == [(name, link)] and not desk.sent
    assert (link.mode, link.caller, link.called, link.service) == (mode, 'K1ABC', 'W9SSJ-' + ssid, name)
    assert not link.sensed and not link.greeted


@pytest.mark.parametrize('mode', WITH_SSID)
def test_an_unlisted_ssid_is_neither_heard_nor_answered(desk, mode):
    assert desk._armed_calls[mode] == ('W9SSJ', 'W9SSJ-1', 'W9SSJ-2', 'W9SSJ-3', 'W9SSJ-10')
    assert connect(desk, mode, 'W9SSJ-4') is None
    assert not desk.taken and not desk.incoming


@pytest.mark.parametrize('mode', WITH_SSID)
def test_an_ssid_whose_service_is_not_running_is_not_listened_for(desk, mode):
    desk.unregister(desk.services['mail'])
    assert 'W9SSJ-10' not in desk._armed_calls[mode]
    assert connect(desk, mode, 'W9SSJ-10') is None


@pytest.mark.parametrize('mode, called', [*((mode, 'W9SSJ') for mode in MODES),
                                          *((mode, 'W9SSJ-3') for mode in WITH_SSID)])
@pytest.mark.parametrize('first, rest, name', [
    (b'5 <A', b'WQ> K1ABC', 'chat'), (b'; hi\r[Pat-', b'0.16-B2FHM$]\rFF\r', 'mail'), (b'hel', b'lo there\r', 'bbs')])
def test_the_plain_call_is_routed_by_the_first_complete_evidence(desk, mode, called, first, rest, name):
    link = connect(desk, mode, called)
    assert link.sensed and not desk.taken
    desk.receive(mode, 'data', first)
    assert not desk.taken
    desk.receive(mode, 'data', rest)
    assert desk.taken == [(name, link)] and not desk.sent and not desk.given_up
    assert link.read() == first + rest


@pytest.mark.parametrize('mode', MODES)
def test_a_silent_caller_is_greeted_at_the_modes_limit(desk, mode):
    link = connect(desk, mode)
    desk.now[0] = ANSWER_WAIT_S[mode] - .001
    desk.poll()
    assert not desk.sent and not desk.taken
    desk.now[0] = ANSWER_WAIT_S[mode]
    desk.poll()
    desk.poll()
    assert desk.sent == [GREETING] and desk.taken == [('bbs', link)] and link.greeted
    assert desk.commands[mode][-1].startswith(('LISTEN', 'CONTYPE'))


@pytest.mark.parametrize('mode', MODES)
def test_a_caller_seen_idle_or_typing_an_empty_line_is_greeted_at_once(desk, mode):
    for kind, payload in [('idle', None), ('data', b'\r')]:
        connect(desk, mode)
        desk.receive(mode, kind, payload)
        desk.receive(mode, 'idle', None)
        assert desk.sent == [GREETING]
        desk.sent.clear()
        desk.receive(mode, 'line', 'DISCONNECTED' if mode != 'pactor' else '(4) DISCONNECTED fm K1ABC')
    assert not desk.incoming


@pytest.mark.parametrize('mode', WITH_SSID)
def test_each_contact_is_logged_with_its_mode_call_and_service_as_it_goes(desk, mode):
    desk.log = (logged := []).append
    connect(desk, mode)
    desk.receive(mode, 'data', b'hello\r')
    desk.receive(mode, 'data', b'[Pat-0.16-B2FHM$]\r')
    desk.receive(mode, 'line', 'DISCONNECTED' if mode != 'pactor' else '(4) DISCONNECTED fm K1ABC')
    connect(desk, mode, 'W9SSJ-1')
    desk.close()
    assert [(row['n'], row['called'], row['service'], row['ended_utc'] is not None) for row in logged] == [
        (1, 'W9SSJ', None, False), (1, 'W9SSJ', 'bbs', False), (1, 'W9SSJ', 'mail', False),
        (1, 'W9SSJ', 'mail', True), (2, 'W9SSJ-1', None, False), (2, 'W9SSJ-1', 'bbs', False),
        (2, 'W9SSJ-1', 'bbs', True)]
    assert {(row['protocol'], row['peer'], row['how']) for row in logged} == {(mode, 'K1ABC', 'incoming')}
    desk.station.audio.subscribe(desk._capture)


@pytest.mark.parametrize('mode', WITH_SSID)
@pytest.mark.parametrize('ssid', ['1', '2', '10'])
def test_a_link_quiet_both_ways_is_ended_whatever_its_service(desk, mode, ssid):
    link = connect(desk, mode, 'W9SSJ-' + ssid)
    ending = 'D' if mode == 'pactor' else 'DISCONNECT'
    for at, act in [(800., lambda: desk.receive(mode, 'data', b'x')), (1600., lambda: link.write(b'y')),
                    (2400., lambda: desk.receive(mode, 'line', 'BUFFER 9'))]:
        desk.now[0] = at
        act()
        desk.poll()
    desk.now[0] = 3299.
    desk.poll()
    assert ending not in desk.commands[mode]
    desk.now[0] = 3300.
    desk.poll()
    desk.poll()
    assert desk.commands[mode].count(ending) == 1
    assert 'nothing for 15 minutes; ending the link' in desk.warnings[-1]


def test_js8_answers_the_plain_call_alone_and_waits_an_hour_for_a_slow_typist(desk):
    assert desk._armed_calls['js8'] == ('W9SSJ',)
    connect(desk, 'js8')
    desk.receive('js8', 'data', b'BBS\r')
    desk.now[0] = 3599.
    desk.poll()
    assert 'DISCONNECT' not in desk.commands['js8']
    desk.now[0] = 3600.
    desk.poll()
    assert desk.commands['js8'].count('DISCONNECT') == 1
    assert 'nothing for 60 minutes; ending the link' in desk.warnings[-1]


def test_an_idle_limit_of_zero_leaves_a_quiet_link_up(desk):
    desk.config = config.Listener(idle_s=0)
    connect(desk, 'vara', 'W9SSJ-2')
    desk.now[0] = 1e6
    desk.poll()
    assert 'DISCONNECT' not in desk.commands['vara']


def test_answering_stops_and_resumes_in_one_mode_or_all(desk):
    link = connect(desk, 'vara', 'W9SSJ-1')
    desk.answer(False, 'vara')
    assert desk.commands['vara'][-2:] == ['LISTEN OFF', 'MYCALL W9SSJ']
    assert desk.incoming['vara'] is link and desk.answering()['vara']['state'] == 'contact'
    desk.receive('vara', 'line', 'DISCONNECTED')
    assert {mode: row['state'] for mode, row in desk.answering().items()} == {
        mode: 'off' if mode == 'vara' else 'listening' for mode in MODES}
    desk.answer(False)
    assert {mode: next(c for c in reversed(desk.commands[mode]) if not c.startswith('MY')) for mode in MODES} == {
        **dict.fromkeys(MODES, 'LISTEN OFF'), 'pactor': 'CONTYPE 0', 'ardop': 'LISTEN FALSE', 'js8': 'LISTEN FALSE',
        'sitor': 'LISTEN FALSE', 'sabir': 'LISTEN FALSE'}
    desk.answer(True)
    assert {mode: desk.commands[mode][-1] for mode in MODES} == {
        **dict.fromkeys(MODES, 'LISTEN ON'), 'pactor': 'CONTYPE 3', 'ardop': 'LISTEN TRUE', 'js8': 'LISTEN TRUE',
        'sitor': 'LISTEN TRUE', 'sabir': 'LISTEN TRUE', 'ohf2800': 'LISTEN CQ'}
    assert all(row['calls'][0] == 'W9SSJ' for row in desk.answering().values())


@pytest.mark.parametrize('mode', WITH_SSID)
def test_the_display_names_the_contact_and_rests_the_others(desk, mode, monkeypatch):
    connect(desk, mode, 'W9SSJ-1')
    desk.receive(mode, 'data', b'x' * 600 + b'LIST\r')
    monkeypatch.setattr(type(desk.station.arbiter), 'contact_protocol', property(lambda arbiter: mode), raising=False)
    shown = desk.answering()
    assert {key: shown[mode][key] for key in ('state', 'caller', 'called', 'service')} == dict(
        state='contact', caller='K1ABC', called='W9SSJ-1', service='bbs')
    assert shown[mode]['last'].endswith('xLIST\r') and len(shown[mode]['last']) == 512
    assert {shown[other]['state'] for other in MODES if other != mode} == {'resting'}


def test_ten_callers_in_a_row_across_modes_each_get_their_service(desk):
    asked = [('mail', b'[Pat-0.16-B2FHM$]\r'), ('bbs', b'hello\r'), ('chat', b'5 <AWQ>')]
    for n in range(10):
        mode, (name, words) = tuple(MODES)[n % len(MODES)], asked[n % 3]
        link = connect(desk, mode)
        desk.receive(mode, 'data', words)
        assert link.service == name and link.read() == words
        desk.receive(mode, 'line', 'DISCONNECTED')
        assert link.closed and not desk.incoming
    assert len(desk.taken) == 10 and desk.contacts == 10 and not desk.sent


@pytest.mark.parametrize('mode', WITH_SSID)
def test_a_modem_restarted_in_a_contact_answers_the_next_caller(desk, mode):
    link, host = connect(desk, mode, 'W9SSJ-1'), desk.hosts[mode]

    def failing():
        raise OSError('gone')
    desk.hosts[mode] = replace(host, receive=failing)
    desk.poll()
    assert link.closed and desk.answering()[mode]['state'] == 'failed'
    assert desk.answering()[mode]['reason'] == 'gone'
    desk.add(mode, host)
    assert desk.answering()[mode]['state'] == 'listening'
    assert connect(desk, mode, 'W9SSJ-1') is not link and desk.taken[-1][0] == 'bbs'


def test_a_set_wait_overrides_every_modes_limit(desk):
    desk.config = config.Listener(answer_wait_s=1.)
    for mode in MODES:
        connect(desk, mode)
    desk.now[0] = 1.
    desk.poll()
    assert desk.sent == [GREETING] * len(MODES)


@pytest.mark.parametrize('mode', MODES)
def test_a_frame_still_arriving_holds_the_greeting(desk, mode):
    arriving = [True]
    desk.hosts[mode] = replace(desk.hosts[mode], receiving=lambda: arriving[0])
    link = connect(desk, mode)
    desk.now[0] = 9.
    desk.poll()
    assert not desk.sent
    desk.receive(mode, 'data', b'5 <A')
    arriving[0] = False
    desk.receive(mode, 'idle', None)
    desk.poll()
    assert not desk.sent, 'part of a record has come, and the wait starts again from it'
    desk.receive(mode, 'data', b'WQ>')
    assert desk.taken == [('chat', link)] and not desk.sent


@pytest.mark.parametrize('mode', WITH_SSID)
@pytest.mark.parametrize('called, first', [('W9SSJ', 'bbs'), ('W9SSJ-1', 'bbs'), ('W9SSJ-2', 'chat')])
def test_a_mail_programs_opening_takes_the_link_to_mail_from_anywhere(desk, mode, called, first):
    routes = []
    desk.hosts[mode] = replace(desk.hosts[mode], routed=routes.append)
    link = connect(desk, mode, called)
    desk.receive(mode, 'idle', None)
    assert [name for name, _ in desk.taken] == [first]
    desk.receive(mode, 'data', b'[Pat-0.')
    link.read()
    desk.receive(mode, 'data', b'16-B2FHM$]\rFF\r')
    assert desk.given_up == [(first, link)] and desk.taken[-1] == ('mail', link)
    assert link.read() == b'[Pat-0.16-B2FHM$]\rFF\r'
    desk.receive(mode, 'data', b'plain text inside the exchange\r')
    assert link.service == 'mail'
    assert routes == [first, 'mail']


@pytest.mark.parametrize('mode', WITH_SSID)
def test_text_typed_at_mail_goes_to_the_bbs_until_a_sid_has_come(desk, mode):
    routes = []
    desk.hosts[mode] = replace(desk.hosts[mode], routed=routes.append)
    link = connect(desk, mode, 'W9SSJ-10')
    desk.receive(mode, 'data', b'; a comment\r\rhello\r')
    assert desk.given_up == [('mail', link)] and desk.taken[-1] == ('bbs', link)
    assert link.read() == b'hello\r'
    assert routes == ['mail', 'bbs']


def test_chat_goes_first_on_a_chat_calling_frequency(desk):
    desk.enter(builtin('vchat20'))
    link = connect(desk, 'vara')
    assert desk.taken == [('chat', link)] and not desk.sent
    assert connect(desk, 'pactor', 'W9SSJ-1').service == 'bbs'


def test_a_service_that_takes_only_who_asks_leaves_typed_lines_to_chat(desk):
    bbs = desk.services['bbs']
    desk.unregister(bbs)
    desk.register(replace(bbs, sensed=lambda: False))
    connect(desk, 'vara')
    desk.receive('vara', 'data', b'hello\r')
    connect(desk, 'pactor')
    desk.receive('pactor', 'idle', None)
    assert [name for name, _ in desk.taken] == ['chat', 'chat']
    assert desk.sent == [GREETING.replace(b'BBS. Type H for help.', b'chat. Type a line.')]
    assert connect(desk, 'ardop', 'W9SSJ-1').service == 'bbs'


@pytest.mark.parametrize('mode', MODES)
def test_a_lone_service_gets_the_plain_call_at_once(listener, mode):
    links = []
    listener.register(Service('chat', links.append))
    link = connect(listener, mode)
    assert links == [link]
    listener.receive(mode, 'data', b'hello')
    assert link.read() == b'hello' and link.read() == b''


@pytest.mark.parametrize('mode', MODES)
def test_no_service_leaves_answering_disabled(listener, mode):
    assert connect(listener, mode) is None
    assert not listener.incoming
    assert listener.commands[mode] == [{'pactor': 'CONTYPE 0', 'ardop': 'LISTEN FALSE', 'js8': 'LISTEN FALSE',
        'sitor': 'LISTEN FALSE', 'sabir': 'LISTEN FALSE'}.get(mode, 'LISTEN OFF')]


def test_services_arm_their_calls_as_they_start_and_stop(listener):
    chat = listener.register(Service('chat', lambda link: None))
    commands = {mode: list(items) for mode, items in listener.commands.items()}
    assert commands['vara'][-2:] == ['MYCALL W9SSJ', 'LISTEN ON']
    listener.register(Service('bbs', lambda link: None))
    assert listener.commands == commands, 'no call was added'
    mail = listener.register(Service('mail', lambda link: None))
    assert listener.commands['vara'][-2:] == ['MYCALL W9SSJ W9SSJ-10', 'LISTEN ON']
    for mode in ('pactor', 'ardop'):
        assert listener.commands[mode][-3:-1] == ['MYCALL W9SSJ', 'MYAUX W9SSJ-10']
    listener.unregister(mail)
    for mode in ('pactor', 'ardop'):
        assert listener.commands[mode][-3:-1] == ['MYCALL W9SSJ', 'MYAUX ,']
    listener.unregister(chat)
    listener.unregister(listener.services['bbs'])
    assert listener.commands['vara'][-1] == 'LISTEN OFF'
    assert listener.commands['pactor'][-1] == 'CONTYPE 0'
    assert listener.commands['ardop'][-1] == 'LISTEN FALSE'


def test_vara_five_call_limit_warns_about_calls_that_cannot_be_armed(listener):
    table(listener, **{f'_{n}': 'sense' for n in range(1, 6)})
    listener.register(Service('chat', lambda link: None))
    assert listener.commands['vara'][-2] == 'MYCALL W9SSJ W9SSJ-1 W9SSJ-2 W9SSJ-3 W9SSJ-4'
    assert 'W9SSJ-5 cannot be armed' in listener.warnings[-1]


def test_pactor_leaves_out_a_call_longer_than_eight_characters_and_says_so(listener):
    listener.table = {'KD9ABCD': 'sense', 'KD9ABCD-1': 'bbs'}
    listener.register(Service('bbs', lambda link: None))
    assert {mode: listener._armed_calls[mode] for mode in MODES} == {
        **dict.fromkeys(MODES, ('KD9ABCD', 'KD9ABCD-1')), **dict.fromkeys(('pactor', *TYPED), ('KD9ABCD',))}
    assert 'pactor: callsigns are at most 8 characters; KD9ABCD-1 cannot be armed' in listener.warnings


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
    listener.table = {call: 'sense' for call in ('W9SSJ', *(f'W9SSJ-{n}' for n in range(1, 12)))}
    calls = tuple(listener.table)
    modem.start(host)
    try:
        listener.register(Service('chat', lambda link: None))
        assert commands == ['MYCALL W9SSJ', 'MYAUX ' + ','.join(calls[1:11]), 'LISTEN TRUE']
        assert modem._session.mycall == calls[0]
        assert modem._session.myaux == calls[1:11]
        assert not any(reply.startswith('FAULT') for reply in replies)
        assert [w for w in listener.warnings if w.startswith('ardop')] == ['ardop: at most 10 MYAUX calls; W9SSJ-11 cannot be armed']
        assert listener._armed_calls['ardop'] == calls[:11]
        listener._answer_calls()
        assert len(commands) == 3 and sum(w.startswith('ardop') for w in listener.warnings) == 1
    finally:
        modem.stop()


def test_a_ptc_that_does_not_say_which_call_was_called_has_it_worked_out(desk):
    desk.receive('pactor', 'line', '(4) CONNECTED to K1ABC')
    link, = desk.incoming.values()
    assert link.called == 'W9SSJ' and link.sensed


def test_ardop_target_is_consumed_and_cleared_on_disconnect(listener):
    links = []
    listener.register(Service('chat', links.append))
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


@pytest.mark.parametrize('mode', MODES)
def test_a_caller_who_leaves_during_the_wait_is_not_greeted(desk, mode):
    link = connect(desk, mode)
    desk.receive(mode, 'line', 'DISCONNECTED' if mode != 'pactor' else '(4) DISCONNECTED fm K1ABC')
    desk.now[0] = 9.
    desk.poll()
    assert link.closed and not desk.taken and not desk.sent


def test_listener_wait_loads_from_station_config():
    example = Path(__file__).resolve().parents[5] / 'examples' / 'station.toml'
    raw = tomllib.loads(example.read_text())
    raw['listener'] = {'answer_wait_s': 7.25}
    assert config.parse(raw, environ={}).listener.answer_wait_s == pytest.approx(7.25)
    raw['listener'] = {'services': {'1': 'bbs', 'B': 'sense'}}
    assert config.parse(raw, environ={}).listener.services == {'1': 'bbs', 'B': 'sense'}
    raw['listener'] = {'answer_wait_typo': 7.25}
    with pytest.raises(ConfigError):
        config.parse(raw, environ={})


@pytest.mark.parametrize('value', [-1, float('inf'), float('nan'), True, '3'])
def test_listener_wait_requires_finite_nonnegative_seconds(value):
    with pytest.raises(ConfigError, match='answer_wait_s'):
        config.Listener(answer_wait_s=value)


@pytest.mark.parametrize('services', [{'16': 'bbs'}, {'': 'chat'}, {'1': 'zork'}, {'b': 'bbs'}, ['bbs']])
def test_the_service_table_names_an_ssid_and_a_service(services):
    with pytest.raises(ConfigError, match='listener.services'):
        config.Listener(services=services)
