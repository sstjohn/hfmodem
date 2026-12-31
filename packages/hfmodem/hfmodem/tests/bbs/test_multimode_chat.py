# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
import re
import time

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.store import Store
from hfmodem.contact.vchat import Flow, Operator, Session, QSY_COUNTDOWN_S
from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact.chat_roam import builtin
from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile, SitorWireProfile, VaraWireProfile
from hfmodem.station.listener import ANSWER_WAIT_S, MODES, Service
from hfmodem.station.listener_chat import Bridge, PROFILES, plan, retire_client
from hfmodem.tests.station.test_listener import listener as listener
from hfmodem.tests.station.test_listener_dispatch import connect
from hfmodem.tests.bbs.test_core import Game, settle
from hfmodem.tests.bbs.test_vchat_entrance import drive, drive_writer
from hfmodem.tests.contact.test_vchat import Desk, Host


class Chat(Desk):
    def __init__(self, host, profile, core, root):
        self.host = host
        self.said, self.events, self.tunes = [], [], []
        channel = builtin('pchat20' if profile.protocol == 'pactor' else 'vchat20')
        self.flow = Flow(host.client, self.tunes.append, channel=plan(channel, profile.protocol),
                         wire_profile=profile)
        self.flow.dial = self.flow.calling_hz
        def retune(target, generation):
            assert generation == host.client.link_generation
            self.tunes.append(target)
            yield from ()
        self.flow.received_retune_steps = retune
        self.session = Session(host.client, self.flow, say=self.said.append, mailbox=ChatRows(root / 'mail'),
            bbs_core=core, line_state=lambda: False, id_interval_s=0, closing_cwid=False,
            emit=lambda kind, **fields: self.events.append(dict(kind=kind, **fields)))
        host.client.event = self.session.handle
        host.data.respond = lambda data: host.lines('BUFFER 0')
        self.session.monitor()

    def receive(self, text):
        wire = self.flow.wire_profile.frame(text)
        self.host.data.incoming.append(wire[:2])
        self.tick()
        self.host.data.incoming.append(wire[2:])
        self.tick()

    def records(self):
        parser = self.flow.wire_profile.parser()
        return [record.decode() for record in parser.feed(b''.join(self.host.data.sent))]


@pytest.fixture(params=[PchatWireProfile(), ArdopWireProfile(), VaraWireProfile()], ids=['pactor', 'ardop', 'vara'])
def board(tmp_path, request):
    host = Host(replies={'VERSION': ['VERSION fake'], 'DISCONNECT': ['OK', 'DISCONNECTED']})
    host.client.initialize('W9SSJ')
    store = Store(tmp_path / 'state')
    games = []
    def game():
        made = Game()
        games.append(made)
        return made
    core = BBSCore(BBSConfig(state_root=tmp_path / 'state', title='Mode Board'), store,
                   games={'zork': game}, clock=host.client.clock)
    chat = Chat(host, request.param, core, tmp_path)
    try:
        yield chat, core, games
    finally:
        chat.session.quit()
        retire_client(host.client, deadline=time.monotonic() + 2)
        chat.session.parking.store.close()
        core.shutdown()
        settle(core)
        core.shutdown()
        store.close()


@pytest.mark.parametrize('working_channel', [False, True], ids=['slot', 'agreed-dial'])
def test_bbs_menu_game_and_turn_round_trip_off_calling_frequency(board, working_channel):
    chat, core, games = board
    chat.flow.dial += 2500
    if working_channel:
        chat.flow._channel = replace(chat.flow.channel_plan, id='working20', dial_hz=chat.flow.dial,
                                     calling_hz=None, slots=())
    chat.hear('CONNECTED W9SSJ K1ABC 500')
    drive_writer(chat)
    chat.receive('BBS')
    assert chat.session.bbs.active
    drive(chat, core)
    assert any('Mode Board' in text for text in chat.records())
    chat.receive('PLAY zork')
    drive(chat, core, until=('playing',))
    assert len(games) == 1
    assert any('A room.' in text for text in chat.records())
    before = len(chat.host.data.sent)
    chat.receive('look')
    drive(chat, core, until=('playing',))
    assert games[0].submissions == [('look', 'default')]
    assert any(b'You moved.' in frame for frame in chat.host.data.sent[before:])
    for frame in chat.host.data.sent:
        size, payload = frame.split(b' ', 1)
        assert int(size) == len(payload)
        assert payload.endswith(b'~#') == (chat.flow.wire_profile.protocol == 'pactor')
    if chat.flow.wire_profile.protocol == 'pactor':
        assert chat.flow.wire_profile.frame('look') == b'6 look~#'
        assert chat.flow.wire_profile.frame('PLAY zork') == b'11 PLAY zork~#'
    else:
        assert chat.flow.wire_profile.frame('look') == b'4 look'


@pytest.mark.parametrize('board', [SitorWireProfile()], indirect=True, ids=['sitor'])
def test_sitor_board_composes_mail_with_figures_and_letters(board, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('HFMODEM_STATION', str(tmp_path / 'station.toml'))
    chat, core, games = board
    chat.host.client.introduce = lambda call: SitorWireProfile().peer(call, False)
    chat.flow.dial += 2500
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    for line in ('BBS', 'MAIL', 'SEND', '5', 'W2XYZ', 'WX', 'CLEAR', '/EX', 'Y', 'STATUS'):
        terminal(chat, line + '\r')
        drive(chat, core)
    assert 'FILED 1' in plain_output(chat) and 'BBS:W2XYZ WAITING' in plain_output(chat)


@pytest.mark.parametrize('board', [SitorWireProfile()], indirect=True, ids=['sitor'])
def test_the_board_cuts_its_lines_once_to_the_length_the_caller_has(board):
    chat, core, games = board
    core.config = replace(core.config, news=' '.join(f'word{n:02}' for n in range(24)))
    chat.host.client.introduce = lambda call: SitorWireProfile().peer(call, False)
    chat.flow.dial += 2500
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    terminal(chat, 'BBS\r')
    drive(chat, core)
    assert core.session.presentation.width == 69
    before = len(chat.host.data.sent)
    terminal(chat, 'N\r')
    drive(chat, core)
    lines = [len(line) for line in b''.join(chat.host.data.sent[before:]).decode().split('\r\n') if 'word' in line]
    assert len(lines) > 2 and all(60 < n <= 69 for n in lines[:-1]) and lines[-1] <= 69


def test_bbs_grammar_entry_requests_qsy_before_game_on_calling_frequency(board):
    chat, core, games = board
    chat.hear('CONNECTED W9SSJ K1ABC 500')
    drive_writer(chat)
    chat.receive('BBS')
    drive_writer(chat)
    assert any('<QSY' in text or '<Q:' in text for text in chat.records())
    chat.receive('PLAY zork')
    assert core.session is None and not games
    assert not chat.session.bbs.active


def terminal(chat, text):
    chat.host.data.incoming.append(text.encode())
    chat.tick()


def plain_output(chat):
    return b''.join(chat.host.data.sent).decode()


def countdown(chat):
    drive_writer(chat)
    chat.host.now += QSY_COUNTDOWN_S
    chat.tick()
    chat.tick()


@pytest.mark.parametrize('trigger', ['BBS', '/qsy 1'])
def test_plain_caller_accepts_countdown_keeps_link_and_arrives_on_data(board, trigger):
    chat, core, games = board
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    terminal(chat, 'hello\r')
    generation, origin = chat.host.client.link_generation, chat.flow.dial
    before = len(chat.host.data.sent)
    if trigger == 'BBS':
        terminal(chat, 'BBS\r')
    else:
        chat.session.command(trigger)
    drive_writer(chat)
    invitation = b''.join(chat.host.data.sent[before:]).decode()
    assert 'kHz USB dial' in invitation and 'Type OK' in invitation
    assert 'Then type anything, or I go back.' in ' '.join(invitation.split())
    assert '<' not in invitation and not invitation[:1].isdigit()
    terminal(chat, 'yes please\r')
    countdown(chat)
    assert len(chat.tunes) == 1 and chat.flow.dial != origin
    assert chat.host.client.link_generation == generation
    assert 'QSY in 10 s' in plain_output(chat)
    terminal(chat, 'here')
    drive_writer(chat)
    assert 'Arrived on' in plain_output(chat)
    if trigger == '/qsy 1':
        terminal(chat, '\rBBS\r')
    drive(chat, core)
    assert chat.session.bbs.active and 'Mode Board' in plain_output(chat)
    terminal(chat, '\rPLAY zork\r')
    drive(chat, core, until=('playing',))
    assert games and 'A room.' in plain_output(chat)
    assert not any(command in chat.host.sent for command in ('DISCONNECT', 'ABORT'))


@pytest.mark.parametrize('outcome', ['no-ok', 'arrival-timeout', 'unconfirmed-move'])
def test_plain_qsy_failure_stays_or_recovers_and_explains_once(board, outcome):
    chat, core, games = board
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    origin = chat.flow.dial
    terminal(chat, 'BBS\r')
    drive_writer(chat)
    if outcome != 'no-ok':
        if outcome == 'unconfirmed-move':
            def retune(target, generation):
                chat.tunes.append(target)
                if target != origin:
                    raise ValueError('slot readback failed')
                yield from ()
            chat.flow.received_retune_steps = retune
        terminal(chat, 'OK\r')
        countdown(chat)
        chat.host.now += chat.flow.wire_profile.qsy_recovery_s + 1
    else:
        terminal(chat, 'NO QSY, wait\r')
        chat.host.now += 61
    chat.tick()
    drive_writer(chat)
    assert chat.flow.dial == origin and chat.host.client.connected
    assert len(chat.tunes) == (0 if outcome == 'no-ok' else 2)
    explanation = 'Staying on' if outcome == 'no-ok' else 'returned to calling dial'
    assert plain_output(chat).count(explanation) == 1
    assert not chat.session.bbs.active and core.session is None and not games


@pytest.mark.parametrize('evidence', ['count', 'tag'])
def test_peer_classification_upgrades_once_and_resets_per_link(board, evidence):
    chat, core, games = board
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    terminal(chat, 'hello\r')
    assert not chat.host.client.peer_grammar
    if evidence == 'count':
        chat.receive('hello')
    else:
        terminal(chat, '<LO')
        terminal(chat, 'C:EN51>')
    assert chat.host.client.peer_grammar
    terminal(chat, 'hello again\r')
    assert chat.host.client.peer_grammar
    assert chat.said.count('K1ABC: plain terminal') == 1
    assert chat.said.count('K1ABC: CHAT station') == 1
    chat.hear('DISCONNECTED')
    chat.hear('CONNECTED K2ABC W9SSJ 500')
    terminal(chat, 'hello\r')
    assert not chat.host.client.peer_grammar
    assert chat.said.count('K2ABC: plain terminal') == 1


@pytest.mark.parametrize('plain', [False, True], ids=['grammar', 'terminal'])
def test_parked_dial_answers_and_admits_without_qsy_and_advertises_bbs(board, plain):
    chat, core, games = board
    chat.flow._channel = replace(chat.flow.channel_plan, dial_hz=14_110_000, calling_hz=None, slots=())
    chat.flow.dial = 14_110_000
    chat.session.flow.profile['LOC'] = 'EN51AA'
    chat.host.client.beacon_submit = lambda text: None
    chat.session.monitor()
    assert chat.host.client.listening and chat.flow.dial == 14_110_000
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    assert not chat.host.data.sent, 'no QSY readiness is sent on a non-calling dial'
    if plain:
        terminal(chat, 'BBS\r')
    else:
        chat.receive('BBS')
    drive(chat, core)
    assert chat.session.bbs.active and not chat.tunes
    chat.session.bbs_host.advertise()
    assert 'B' in chat.flow.services
    assert chat.session.service_ready('bbs', advertisement=True)
    from hfmodem.contact.vchat import services
    assert 'B' in services(chat.session.beacon_text()[2])


def test_grammar_bbs_trigger_moves_then_enters_automatically(board):
    chat, core, games = board
    chat.hear('CONNECTED K1ABC W9SSJ 500', 'SN 5')
    drive_writer(chat)
    generation, origin = chat.host.client.link_generation, chat.flow.dial
    chat.receive('BBS')
    for _ in range(5):
        drive_writer(chat)
    chat.receive('<QSYR>')
    if chat.flow.wire_profile.accept_before_move:
        countdown(chat)
        chat.receive('<TL>')
    for _ in range(5):
        drive_writer(chat)
    drive(chat, core)
    assert chat.session.bbs.active and chat.flow.dial != origin
    assert chat.host.client.link_generation == generation
    assert not any('Type OK' in text for text in chat.records())


def test_plain_countdown_waits_for_delivery_before_its_ten_seconds(board):
    chat, core, games = board
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    terminal(chat, 'BBS\r')
    drive_writer(chat)
    chat.host.data.respond = lambda data: None
    terminal(chat, 'OK\r')
    for _ in range(5):
        chat.tick()
        time.sleep(.001)
    chat.host.now += 11
    chat.tick()
    assert not chat.tunes
    chat.hear('BUFFER 0')
    chat.tick()
    chat.host.now += 9
    chat.tick()
    assert not chat.tunes
    chat.host.now += 1
    chat.tick()
    chat.tick()
    assert chat.tunes


def test_operator_can_invite_a_silent_plain_peer_without_counted_framing(board):
    chat, core, games = board
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    before = len(chat.host.data.sent)
    chat.session.command('/qsy 1')
    drive_writer(chat)
    assert b''.join(chat.host.data.sent[before:]).startswith(b"Let's QSY to ")
    assert chat.said.count('K1ABC: plain terminal') == 1


def test_parked_multimode_board_admits_plain_pactor_vara_client_and_ardop(tmp_path):
    store = Store(tmp_path / 'state')
    core = BBSCore(BBSConfig(state_root=tmp_path / 'state', title='Shared Board'), store)
    chats = []
    try:
        for profile, plain in ((PchatWireProfile(), True), (VaraWireProfile(), False), (ArdopWireProfile(), True)):
            host = Host(replies={'VERSION': ['VERSION fake']})
            host.client.initialize('W9SSJ')
            chat = Chat(host, profile, core, tmp_path / profile.name)
            chats.append(chat)
            chat.flow._channel = replace(chat.flow.channel_plan, id='parked', dial_hz=14_110_000,
                                         calling_hz=None, slots=())
            chat.flow.dial = 14_110_000
            chat.session.monitor()
        for chat, plain in zip(chats, (True, False, True)):
            chat.hear('CONNECTED K1ABC W9SSJ 500')
            if plain:
                terminal(chat, 'BBS\r')
            else:
                chat.receive('BBS')
            drive(chat, core)
            assert chat.session.bbs.active and 'Shared Board' in plain_output(chat)
            assert not chat.tunes and chat.flow.qsy_phase is None
            assert not any('QSY' in text for text in chat.texts)
            chat.session.bbs.ended()
            settle(core)
    finally:
        for chat in chats:
            retire_client(chat.host.client, deadline=time.monotonic() + 2)
            chat.session.parking.store.close()
        core.shutdown()
        settle(core)
        core.shutdown()
        store.close()


@pytest.mark.parametrize('grammar', [False, True])
def test_any_mode_uses_the_channels_calling_dial_and_spacing(board, grammar):
    chat, core, games = board
    chat.flow._channel = plan(builtin('pchat20'), chat.flow.wire_profile.protocol)
    chat.flow.dial = 14_120_000
    chat.hear('CONNECTED K1ABC W9SSJ 500', 'SN 5')
    drive_writer(chat)
    assert chat.session.on_calling_channel()
    if grammar:
        chat.receive('BBS')
    else:
        terminal(chat, 'BBS\r')
    for _ in range(5):
        drive_writer(chat)
    assert chat.flow.qsy_step_hz == 2500
    if grammar:
        if chat.flow.wire_profile.accept_before_move:
            chat.receive('<QSYR>')
            countdown(chat)
        assert chat.flow.dial == 14_117_500
    else:
        assert '14117.500 kHz USB dial' in plain_output(chat)


def parked(chat):
    chat.flow._channel = replace(chat.flow.channel_plan, id='parked', dial_hz=14_110_000, calling_hz=None, slots=())
    chat.flow.dial = 14_110_000
    chat.session.monitor()


def test_bbs_answer_takes_each_mode_into_one_board_with_shared_messages(tmp_path):
    store = Store(tmp_path / 'state')
    core = BBSCore(BBSConfig(state_root=tmp_path / 'state', title='Shared Board'), store)
    operator, chats = Operator(), {}
    try:
        for profile in (VaraWireProfile(), ArdopWireProfile(), PchatWireProfile()):
            host = Host(replies={'VERSION': ['VERSION fake']})
            host.client.initialize('W9SSJ')
            chat = chats[profile.protocol] = Chat(host, profile, core, tmp_path / profile.name)
            chat.session.operator = operator
            parked(chat)
        chats['vara'].session.command('/bbs answer on')
        assert chats['ardop'].session.bbs_answer and chats['pactor'].session.bbs_answer
        assert 'auto-answer on into the BBS' in chats['pactor'].session._answering()

        vara = chats['vara']
        vara.hear('CONNECTED K1ABC W9SSJ 500')
        drive(vara, core)
        assert vara.session.bbs.active and any('Shared Board' in text for text in vara.records())
        for line in ('M', 'AREA general', 'POST Hello all', 'Board seen from VARA', '.send'):
            vara.receive(line)
            drive(vara, core)
        posted, = (int(match[1]) for text in vara.records() if (match := re.search(r'Posted #([0-9]+)', text)))
        vara.hear('DISCONNECTED')
        settle(core)
        assert not vara.session.bbs.active and core.session.state == 'closed'

        ardop = chats['ardop']
        ardop.hear('CONNECTED K2ABC W9SSJ 500')
        drive(ardop, core)
        assert ardop.session.bbs.active and 'Shared Board' in plain_output(ardop)
        terminal(ardop, 'M\r')
        drive(ardop, core)
        assert 'general General: 1 unread' in plain_output(ardop)
        terminal(ardop, 'AREA general\r')
        drive(ardop, core)
        assert 'Hello all' in plain_output(ardop) and 'Board seen from VARA' not in plain_output(ardop)
        ardop.hear('DISCONNECTED')
        settle(core)

        pactor = chats['pactor']
        pactor.hear('CONNECTED K3ABC W9SSJ 500')
        drive(pactor, core)
        assert pactor.session.bbs.active and 'Shared Board' in plain_output(pactor)
        for line in ('M', 'AREA general', f'READ {posted}'):
            terminal(pactor, line + '\r')
            drive(pactor, core)
        assert 'Board seen from VARA' in plain_output(pactor)
        reader = store.player('K3ABC').id
        messages = core.message_ui.store
        message = messages.get(reader, posted)
        assert message.read and message.author_id == store.player('K1ABC').id
        assert messages.get(store.player('K2ABC').id, posted).read is False
        for chat in chats.values():
            assert not chat.tunes and not any('QSY' in text for text in chat.texts)
            assert not any(command in chat.host.sent for command in ('DISCONNECT', 'ABORT'))
        pactor.hear('DISCONNECTED')
        settle(core)
    finally:
        for chat in chats.values():
            retire_client(chat.host.client, deadline=time.monotonic() + 2)
            chat.session.parking.store.close()
        core.shutdown()
        settle(core)
        core.shutdown()
        store.close()


def test_a_greeted_callers_first_line_opens_the_board_and_is_its_first_command(board):
    chat, core, games = board
    parked(chat)
    chat.session.board_entry = lambda: 'line'
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    drive_writer(chat)
    assert not chat.session.bbs.active and not chat.host.data.sent
    terminal(chat, 'M\r')
    drive(chat, core)
    assert chat.session.bbs.active and not chat.session.bbs.typed
    assert 'Please wait' not in plain_output(chat)
    assert 'Mode Board' in plain_output(chat) and 'General' in plain_output(chat)
    terminal(chat, 'CHAT\r')
    drive_writer(chat)
    assert not chat.session.bbs.active and chat.session.client.connected
    terminal(chat, 'BBS\r')
    drive(chat, core)
    assert chat.session.bbs.active, 'and BBS brings them back'


@pytest.mark.parametrize('first', ['CHAT', 'record', 'operator'])
def test_a_greeted_caller_who_wants_chat_gets_no_board(board, first):
    chat, core, games = board
    parked(chat)
    chat.session.board_entry = lambda: 'line'
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    if first == 'record':
        chat.receive('<AWQ>')
    elif first == 'operator':
        chat.session.command('hello, this is the operator')
    else:
        terminal(chat, 'CHAT\r')
    for _ in range(5):
        drive_writer(chat)
    if first == 'record':
        chat.receive('hello there')
    else:
        terminal(chat, 'hello there\r')
    for _ in range(5):
        drive_writer(chat)
    assert not chat.session.bbs.active and core.session is None


def test_a_caller_for_the_board_on_a_calling_frequency_is_moved_off_it_first(board):
    chat, core, games = board
    chat.session.board_entry = lambda: 'settled'
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    for _ in range(5):
        drive_writer(chat)
    assert core.session is None and not chat.session.bbs.active
    assert any(mark in plain_output(chat) for mark in ('Type OK', '<QSY', '<Q:'))


@pytest.mark.parametrize('grammar', [False, True], ids=['terminal', 'grammar'])
def test_bbs_answer_on_a_calling_channel_moves_only_a_caller_who_asks(board, grammar):
    chat, core, games = board
    chat.session.command('/bbs answer on')
    assert 'is a calling frequency, so callers type BBS' in chat.said[-1]
    chat.hear('CONNECTED K1ABC W9SSJ 500')
    for _ in range(5):
        drive_writer(chat)
    assert core.session is None and not chat.session.bbs.active
    def asked():
        return any(mark in plain_output(chat) for mark in ('Type OK', '<QSY', '<Q:'))
    assert not asked()
    if grammar:
        chat.receive('BBS')
    else:
        terminal(chat, 'BBS\r')
    drive_writer(chat)
    assert asked()


def test_bbs_answer_needs_a_board_and_leaves_an_operator_call_with_the_operator(board, tmp_path):
    chat, core, games = board
    parked(chat)
    chat.session.command('/bbs answer on')
    chat.session.intent = 'call'
    chat.hear('CONNECTED W9SSJ K1ABC 500')
    for _ in range(5):
        drive_writer(chat)
    assert core.session is None and not chat.session.bbs.active
    host = Host(replies={'VERSION': ['VERSION fake']})
    host.client.initialize('W9SSJ')
    bare = Chat(host, chat.flow.wire_profile, None, tmp_path / 'bare')
    try:
        bare.session.command('/bbs answer on')
        assert bare.said[-1].startswith('no BBS here') and not bare.session.bbs_answer
    finally:
        bare.session.quit()
        retire_client(host.client, deadline=time.monotonic() + 2)
        bare.session.parking.store.close()


@pytest.mark.parametrize('grammar', [False, True], ids=['terminal', 'grammar'])
def test_take_home_moves_a_caller_from_the_calling_frequency_to_the_home_dial_into_the_board(board, grammar):
    chat, core, games = board
    home = 14_112_000
    chat.session.command('/bbs answer on')
    chat.hear('CONNECTED K1ABC W9SSJ 500', 'SN 5')
    if grammar:
        chat.receive('hello')
    else:
        terminal(chat, 'hello\r')
    drive_writer(chat)
    generation, calling = chat.host.client.link_generation, chat.flow.dial
    chat.session.take_home(home)
    for _ in range(5):
        drive_writer(chat)
    if grammar:
        offset = (home - calling) // 10
        expected = {'vara': f'<QSYF>{home:012d}</QSYF>', 'pactor': f'<Q:{offset}>', 'ardop': f'<Q:{offset}>'}
        assert any(expected[chat.flow.wire_profile.protocol] in text for text in chat.records())
        chat.receive('<QSYR>')
        if chat.flow.wire_profile.accept_before_move:
            countdown(chat)
            chat.receive('<TL>')
    else:
        assert "The BBS runs off the calling frequency. Let's QSY to 14112.000 kHz USB dial." in plain_output(chat)
        terminal(chat, 'OK\r')
        countdown(chat)
        terminal(chat, 'here')
    for _ in range(5):
        drive_writer(chat)
    drive(chat, core)
    assert chat.flow.dial == home and chat.tunes == [home]
    assert chat.host.client.link_generation == generation
    assert chat.session.bbs.active and not chat.session.on_calling_channel()


WIRE = dict(PROFILES, vara=VaraWireProfile, pactor=PchatWireProfile)
COUNTED = [mode for mode in MODES if WIRE[mode]().peer('K1ABC', True) is None]


@pytest.fixture
def answering(listener, mode, tmp_path):
    now, sent = 0., []
    listener.clock = lambda: now
    listener.config = replace(listener.config, answer_wait_s=None)
    listener.hosts[mode] = replace(listener.hosts[mode], write=sent.append)
    bridge = Bridge(mode, listener.mycall)
    bridge.listener = listener
    client = bridge.factory()
    client.clock = listener.clock
    client.enable_writer = lambda: None
    client.initialize(listener.mycall)
    channel = plan(builtin('vchat20'), mode)
    flow = Flow(client, lambda hz: None, channel=channel, wire_profile=WIRE[mode]())
    flow.dial = 14_110_000
    store = Store(tmp_path / 'state')
    core = BBSCore(BBSConfig(state_root=tmp_path / 'state'), store, clock=client.clock)
    session = bridge.session = Session(client, flow, say=lambda line: None, mailbox=ChatRows(tmp_path / 'mail'),
                                       bbs_core=core, line_state=lambda: False, id_interval_s=0)
    session.board_entry = lambda: bridge.board
    client.event = session.handle
    listener.register(Service('chat', bridge.connected))
    listener.register(Service('bbs', lambda link: bridge.connected(link, 'line')))
    link = connect(listener, mode)

    def deliver(at, data=b''):
        nonlocal now
        now = at
        if data:
            listener.receive(mode, 'data', data)
        client.poll(0)

    try:
        yield session, link, sent, deliver
    finally:
        client.close()
        session.parking.store.close()
        core.shutdown()
        core._executor.shutdown()
        core.tick()
        store.close()


@pytest.mark.parametrize('mode', ['mercury'])
def test_mail_waits_for_chat_after_a_shared_greeting(answering, mode):
    session, link, sent, deliver = answering
    session.mailbox.accept(owner='W9SSJ', sender='W9SSJ', recipient='K1ABC',
                           via='W9SSJ', subject='Private', body='hello', origin='local')
    wait = ANSWER_WAIT_S[mode]
    deliver(wait)
    assert link.greeted and b'<SM>' not in b''.join(sent)
    deliver(wait + 1, session.client.wire_profile.frame('de K1ABC <R+27>'))
    assert b''.join(sent).count(b'<SM>') == 1


@pytest.mark.parametrize('mode', COUNTED)
@pytest.mark.parametrize('arrival', ['late', 'split', 'early', 'together'])
def test_board_entry_across_plain_greeting(answering, mode, arrival):
    session, link, sent, deliver = answering
    client = session.client
    frame = client.wire_profile.frame
    opening = frame('de K1ABC <R+27>')
    wait = ANSWER_WAIT_S[mode]
    if arrival == 'split':
        deliver(0, opening[:7])
        opening = opening[7:]
    deliver(wait - .01, opening if arrival == 'early' else b'')
    assert not sent
    deliver(wait)
    if arrival == 'early':
        assert not sent and not link.greeted
        deliver(wait + 1, b'BBS\r\n')
        assert client.peer_counted and not session.bbs.active
        deliver(wait + 2, frame('BBS'))
    else:
        assert link.greeted and b'Type H for help' in sent[0]
        if arrival == 'together':
            deliver(wait + 1, opening + b'BBS\r\n')
        else:
            deliver(wait + 1, opening)
            assert client.peer_counted and not session.bbs.active
            deliver(wait + 2, b'BBS\r\n')
    assert [text for _, text in client.messages] == ['de K1ABC <R+27>', 'BBS']
    assert session.bbs.active
    client.send_text('Welcome')
    assert sent[-1] == (frame('Welcome') if arrival == 'early' else b'Welcome\r\n')


@pytest.mark.parametrize('mode', ['vara', 'data2g'])
def test_greeting_allows_a_split_line_only_at_a_record_boundary(answering, mode):
    session, link, sent, deliver = answering
    client = session.client
    wait = ANSWER_WAIT_S[mode]
    deliver(wait)
    assert link.greeted
    deliver(wait + 1, b'3 one8 abc')
    deliver(wait + 2, b'BBS\r\n')
    assert [text for _, text in client.messages] == ['one', 'abcBBS\r\n']
    assert client.peer_counted and not session.bbs.active
    deliver(wait + 3, b'3 two')
    deliver(wait + 4, b'B')
    assert client.peer_counted and not session.bbs.active
    deliver(wait + 5, b'BS\r\n')
    assert session.bbs.active and not client.peer_counted


@pytest.mark.parametrize('mode', ['vara', 'data2g'])
@pytest.mark.parametrize('broken', [(b'1', b'bad'), (b'OPS <R-05', b'> <S:VEAB>'), (b'\xff', b'')])
def test_greeting_does_not_resync_a_damaged_record_on_a_typed_line(answering, mode, broken):
    session, link, sent, deliver = answering
    client = session.client
    wait = ANSWER_WAIT_S[mode]
    deliver(wait)
    deliver(wait + 1, b'3 one')
    deliver(wait + 2, broken[0])
    deliver(wait + 3, broken[1])
    deliver(wait + 4, b'BBS\r\n')
    assert not session.bbs.active and client.peer_counted
    assert [text for _, text in client.messages] == ['one']
    deliver(wait + 5, b'3 two')
    deliver(wait + 6, b'BBS\r\n')
    assert session.bbs.active


@pytest.mark.parametrize('mode', ['vara', 'data2g'])
def test_a_greeted_typist_is_read_again_after_a_line_that_was_refused(answering, mode):
    session, link, sent, deliver = answering
    wait = ANSWER_WAIT_S[mode]
    deliver(wait)
    deliver(wait + 1, b'hello\r\n')
    deliver(wait + 2, b'BB\x08BS\r\n')
    deliver(wait + 3, b'BBS\r\n')
    assert [text for _, text in session.client.messages] == ['hello', 'BBS']


@pytest.mark.parametrize('outgoing', [False, True])
def test_new_carrier_runs_chat_and_a_board(tmp_path, monkeypatch, outgoing, listener):
    from collections import deque
    import numpy as np
    from hfmodem.contact.chat_channels import MODES, Mode
    from hfmodem.contact.chat_geometry import TransmitForm
    from hfmodem.contact.chat_link import CallingRecord
    from hfmodem.contact.mail_carriers import Announcement, Transmission
    from hfmodem.contact.mailgate import Notice
    from contextlib import ExitStack
    from hfmodem.core.config import Rig, StationConfig
    from hfmodem.station.listener import Host as Port
    from hfmodem.station.process import Station

    class Radio:
        active = False

        @staticmethod
        def validate_options(options):
            assert not options

        def __init__(self, station):
            self.lane = self
            self.commands = []
            self.events, self.calls, self.sent = deque(), [], []

        def ready(self, timeout):
            return bool(self.events)

        def read(self):
            while self.events:
                yield self.events.popleft()

        def call(self, peer):
            self.events.append(('peer', ('W9SSJ', peer)))

        def write(self, data):
            self.sent.append(data)
            self.events.append(('progress', 0))

        def cq(self, call):
            self.calls.append(call)
            self.events.extend([('pending', True), ('keyed', 0), ('pending', False)])

        def beacon(self, text):
            self.cq(text.rstrip())

        def clear(self):
            self.events.append(('progress', 0))

        def close(self, *, abort=False):
            self.events.append(('down', None))

    def render(form, call, data):
        return Transmission(form, data, 8000, (np.zeros(800),))

    report = Announcement(TransmitForm('test', 'test', 500, (-200, 200)), 64, Notice.binary, render)
    def mount(bridge, radio, authority, fence, own):
        bridge.host = Port(radio.commands.append, bridge.receive, write=radio.write)
        return radio

    carrier = Mode('Test', lambda: VaraWireProfile(protocol='test'), 500, 750, report.form, ((report.form, 'BW500'),),
                   mount=mount, lane=Radio,
                   announcements=(report,), broadcasts=False)
    monkeypatch.setitem(MODES, 'test', carrier)
    station = listener.station
    cfg = replace(station.cfg.station, control='local', regulatory='part97', regulatory_settings={'licence': 'extra'})
    station.cfg = StationConfig(cfg, Rig(), station.audio, {})
    station._build_lane = Station._build_lane.__get__(station)
    listener.enter(builtin('vchat20'))
    existing = dict(station.lanes)
    Station.add_lane(station, 'test')
    assert all(station.lanes[m] is lane for m, lane in existing.items())
    bridge = Bridge('test', 'W9SSJ')
    own = ExitStack()
    bridge.mount(station, None, lambda: True, own)
    bridge.listener = listener
    listener.add('test', bridge.host)
    radio = station.lanes['test']
    own.callback(station.audio.unsubscribe, radio.lane)
    own.callback(listener.drop, 'test')
    assert 'BW500' in radio.commands
    client = bridge.factory(direct=radio)
    client.initialize('W9SSJ')
    store = Store(tmp_path / 'state')
    core = BBSCore(BBSConfig(state_root=tmp_path / 'state', title='Test Board'), store, games={'zork': Game})
    flow = Flow(client, lambda dial: None, channel=plan(builtin('vchat20'), 'test'), wire_profile=carrier.records())
    flow.dial = flow.calling_hz
    session = Session(client, flow, say=lambda text: None, mailbox=ChatRows(tmp_path / 'mail'),
                      bbs_core=core, line_state=lambda: False, id_interval_s=0, closing_cwid=False)
    bridge.session = session
    listener.register(Service('chat', bridge.connected))
    client.event = session.handle
    link = session.link

    def wait(condition):
        for _ in range(500):
            session.tick(0)
            if condition():
                return
            time.sleep(.002)
        pytest.fail('missing carrier event')

    def received(text):
        messages = link.profile.parser().feed(b''.join(radio.sent))
        return any(text in message for message in messages)

    try:
        session.monitor()
        assert link.carrier is carrier and client.listening
        assert link.capabilities.gateway and link.capabilities.unconnected_kinds == ('cq', 'beacon')
        for kind, text in [('beacon', '20AEN51AAW9SSJ'), ('cq', 'W9SSJ-1')]:
            op = link.send_unconnected(link.scope, CallingRecord(kind, text))
            wait(lambda: link.operation(op))
            assert link.operation(op).outcome == 'complete', link.operation(op).detail
        assert radio.calls == ['20AEN51AAW9SSJ', 'W9SSJ-1']
        notice = Notice('W9SSJ', ('WL',), (14105000,), ('VARA/500',), '24')
        tx = link.carrier.announcements[0].prepare(notice)
        assert tx.payload == bytes.fromhex('3212001000d739a89127d4') and tx.seconds == .1
        flow.dial -= 750
        if outgoing:
            op = link.connect(link.scope, 'K1ABC')
            wait(lambda: link.operation(op))
            assert link.operation(op).outcome == 'complete'
        else:
            radio.events.append(('peer', ('K1ABC', 'W9SSJ')))
            wait(lambda: client.connected)
        assert link.capabilities.connected and link.capabilities.width_hz == 500
        session.command('Hello')
        wait(lambda: received(b'Hello\n'))
        for command, response in [('BBS', b'Test Board'), ('PLAY zork', b'A room.')]:
            radio.events.append(('data', link.profile.frame(command)))
            wait(lambda: received(response))
        assert core.session.state == 'playing'
    finally:
        session.quit()
        retire_client(client, deadline=time.monotonic() + 2)
        session.parking.store.close()
        core.shutdown()
        settle(core)
        core.shutdown()
        store.close()
        own.close()
