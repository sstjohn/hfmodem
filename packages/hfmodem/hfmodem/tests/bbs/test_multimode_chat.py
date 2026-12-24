# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
import re
import time

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.store import Store
from hfmodem.contact.vchat import Flow, Mailbox, Operator, Session, QSY_COUNTDOWN_S
from hfmodem.contact.chat_roam import builtin
from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile, VaraWireProfile
from hfmodem.station.listener_chat import plan, retire_client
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
        self.session = Session(host.client, self.flow, say=self.said.append, mailbox=Mailbox(root / 'mail'),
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
    assert chat.said.count('K1ABC: chat client') == 1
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
