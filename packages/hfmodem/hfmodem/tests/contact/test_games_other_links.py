# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One game of each between two chats in the PACTOR and ARDOP records, with a letter or the board between the moves."""
import pytest

from hfmodem.contact import chess_service
from hfmodem.contact.battleship_play import battle
from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile
from hfmodem.contact.vchat import frame_message
from hfmodem.tests.bbs.test_multimode_chat import board as board
from hfmodem.tests.bbs.test_vchat_entrance import drive, drive_writer
from hfmodem.tests.contact.test_chess_play import Station, texts
from hfmodem.tests.contact.test_pchat_qsy import linked, move, receive

CALLS = 'W9SSJ', 'NC3Z'


def chats(tmp_path, profile):
    found = []
    for call, caller in zip(CALLS, (True, False)):
        d = linked(tmp_path / call, caller=caller)
        client = d.host.client
        client.mycall = call
        client.wire_profile = d.flow.wire_profile = d.session.link.profile = profile
        client._messages = profile.parser()
        d.hear(f'CONNECTED {CALLS[0]} {CALLS[1]} 500')
        # Off the calling frequency, where the letters go.
        receive(d, profile.frame('<QSYD>'))
        move(d)
        receive(d, profile.frame('<TL>'))
        d.drive()
        d.host.data.sent.clear()
        found.append(d)
    return found


def cross(*pair):
    """Carry every byte both ways, eight at a time, until nothing is sent."""
    for _ in range(60):
        moving = False
        for here, there in (pair, pair[::-1]):
            data = b''.join(here.host.data.sent)
            here.host.data.sent.clear()
            for start in range(0, len(data), 8):
                there.host.data.incoming.append(data[start:start + 8])
                there.tick()
            if data:
                here.hear('BUFFER 0')
                moving = True
        if not moving:
            return
    raise AssertionError('the two chats keep answering each other')


@pytest.mark.parametrize('profile', [PchatWireProfile, ArdopWireProfile])
def test_both_games_between_two_chats(tmp_path, profile):
    a, b = chats(tmp_path, profile())
    cross(a, b)

    def do(d, line):
        d.do(line)
        cross(a, b)

    def of(d, game):
        return next(m for m in d.session.games.store.all() if m.game == game)

    def moves(d):
        return [m['san'] for m in chess_service.Table(d.mailbox.root / 'chess').games.load(
            of(d, 'chess').data['record']).moves]

    do(a, '/game invite chess')
    do(b, '/game accept')
    do(a, '/chess move f3')
    do(b, '/chess move e5')
    for line in ('/vmail send Between moves', 'A letter during the game.', '.'):
        do(a, line)
    letter, = [e for e in b.mailbox.entries() if e['direction'] == 'in']
    assert letter['subject'] == 'Between moves'
    do(b, '/game invite battleship')
    do(a, '/game accept')
    do(a, '/battleship place random')
    do(b, '/battleship place random')
    targets = [square for ship in battle(of(a, 'battleship')).fleet for square in ship]
    others = iter(f'{column}{row}' for row in range(1, 11) for column in 'abcdefghij')
    for index, target in enumerate(targets):
        do(b, f'/battleship {target}')
        if index < len(targets) - 1:
            do(a, f'/battleship {next(others)}')
        if index == 3:
            do(a, '/chess move g4')
    do(b, '/chess move Qh4')
    assert moves(a) == moves(b) == ['f3', 'e5', 'g4', 'Qh4#']
    assert [battle(of(d, 'battleship')).winner for d in (a, b)] == ['them', 'us']
    assert {m.status for d in (a, b) for m in d.session.games.store.all()} == {'ended'}
    assert {m.mycall for m in b.session.games.store.all()} == {'NC3Z'}


def test_both_games_go_on_around_a_visit_to_the_board(board, tmp_path):
    chat, core, played = board
    chat.flow.dial += 2500
    chat.hear('CONNECTED W9SSJ K1ABC 500')
    caller = Station(tmp_path / 'caller', 'K1ABC', 'W9SSJ')

    def do(line='', *, here=''):
        """A line at the caller's chat or at this one, and all that comes of it."""
        before = len(chat.records())
        if here:
            chat.do(here)
        elif line.startswith('/game '):
            caller.games.command(line.split()[1:])
        else:
            caller.games.play('battleship', line.split()[1:]) if line.startswith('/battleship') else caller.do(line[7:])
        for _ in range(4):
            for raw in ('\r\n'.join(texts(part)) for part in [caller.sent()] if part):
                chat.receive(raw)
            drive_writer(chat)
            found, before = chat.records()[before:], len(chat.records())
            for record in found:
                if '<P' in record:
                    caller.hear(frame_message(record.removesuffix('~#')))

    def ours(game):
        return next(m for m in chat.session.games.store.all() if m.game == game)

    do('/game invite chess')
    do(here='/game accept')
    do('/chess move f3')
    do(here='/chess move e5')
    do('/game invite battleship')
    do(here='/game accept')
    do('/battleship place random')
    do(here='/battleship place random')
    fleet = [square for ship in battle(ours('battleship')).fleet for square in ship]
    others = iter(f'{column}{row}' for row in range(1, 11) for column in 'abcdefghij')
    for index, target in enumerate(fleet):
        do(f'/battleship {target}')
        if index == 3:
            chat.receive('BBS')
            drive(chat, core)
            assert chat.session.bbs.active and any('Mode Board' in text for text in chat.records())
            chat.receive('BBS EXIT')
            for _ in range(20):
                drive_writer(chat)
            assert not chat.session.bbs.active
        if index < len(fleet) - 1:
            do(here=f'/battleship {next(others)}')
    do('/chess move g4')
    do(here='/chess move Qh4')
    assert battle(ours('battleship')).winner == 'them'
    assert caller.moves_of('chess') == ['f3', 'e5', 'g4', 'Qh4#']
    assert ours('chess').status == ours('battleship').status == 'ended'
