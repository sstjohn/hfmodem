# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Battleship between two stations: what is said, what is saved, and what waits for the operator."""
from types import SimpleNamespace

import pytest

from hfmodem.contact import chess_service  # noqa: F401 -- a game a wrong number can get
from hfmodem.contact.battleship_play import battle
from hfmodem.contact.game_desk import KINDS, GameDesk
from hfmodem.contact.vchat import HostError, MessageParser, frame_message
from hfmodem.tests.contact.test_games import off_channel

FLEET = [('a1', 5, 'across'), ('a3', 4, 'across'), ('a5', 3, 'across'), ('a7', 3, 'across'), ('j9', 2, 'down')]


class Station:
    """A chat session as far as games see one. What it sends waits in `out` as bytes."""

    def __init__(self, root, peer='N1TEST'):
        self.peer, self.root, self.said, self.out, self.shown = peer, root, [], bytearray(), []
        self.client = SimpleNamespace(connected=True, unmarked=False, link_generation=1, mycall='N2TEST',
                                      send_exact=self._send)
        self.flow = SimpleNamespace(dial=7_103_250)
        self.link = SimpleNamespace(profile=SimpleNamespace(protocol='vara'))
        self.refuses = ''
        self.games = GameDesk(self, root)

    def _send(self, text):
        if self.refuses:
            raise HostError(self.refuses)
        self.out += frame_message(text)

    def on_calling_channel(self):
        return False

    def say(self, text):
        self.said.append(str(text))

    def emit(self, kind, **record):
        if kind == 'game':
            self.shown.append(record)

    def hear(self, data):
        for message in MessageParser().feed(bytes(data)):
            self.games.heard(message.decode())

    def do(self, line):
        KINDS['battleship'].command(self.games, line.split())

    def place(self):
        for start, length, way in FLEET:
            self.do(f'place {start} {length} {way}')

    def sent(self):
        sent, self.out = bytes(self.out), bytearray()
        return sent

    @property
    def game(self):
        return self.games.store.all()[0]


@pytest.fixture
def pair(tmp_path):
    here, there = Station(tmp_path / 'here', 'N1TEST'), Station(tmp_path / 'there', 'N2TEST')
    here.games.invite('battleship')
    assert bytes(here.out) == b'5 <P:3>'
    there.hear(here.sent())
    there.games.accept()
    here.hear(there.sent())
    here.place()
    there.place()
    return here, there


def cross(a, b):
    """Carry what waits both ways until nothing does."""
    while a.out or b.out:
        b.hear(a.sent())
        a.hear(b.sent())


def test_the_overheard_texts_play_as_a_game(tmp_path):
    """The records heard on 40 m from g8 on, the first with chat between an answer and a shot. The
    receiver was not told who sent which; the order of play is, by the count that joins an answer to a shot."""
    us = Station(tmp_path)
    us.hear(b'5 <P:3>')
    us.games.accept()
    us.place()
    us.sent()
    us.do('b2')
    assert us.sent() == b'7 <PM:b2>'
    us.hear(b'47 <PM:H>\r\nI chat a lot, a lot of DX also\r\n<PM:g8>')
    assert us.sent() == b'6 <PM:M>'
    us.do('f10')
    assert us.sent() == b'8 <PM:f10>'
    us.hear(b'6 <PM:M>')
    us.hear(b'7 <PM:d2>')
    assert us.sent() == b'6 <PM:M>'
    us.do('c3')
    assert us.sent() == b'7 <PM:c3>'
    assert battle(us.game).moves == ['b2', 'H', 'g8', 'M', 'f10', 'M', 'd2', 'M', 'c3']


def test_two_stations_send_what_was_heard_byte_for_byte(pair):
    """Every game record of the 40 m recording, in its order, from two boards on which those shots were made."""
    here, there = pair
    for station, ships in ((here, ('j2 5 down', 'a1 4 across', 'a3 3 across', 'e5 3 across', 'h9 2 across')),
                           (there, ('a5 5 down', 'c5 4 across', 'c7 3 across', 'h1 3 across', 'i9 2 across'))):
        station.do('place clear')
        for ship in ships:
            station.do(f'place {ship}')
    for square, reply in zip(('a5', 'a6', 'a7', 'a8'), ('b9', 'c9', 'd9', 'e9')):
        here.do(square)
        cross(here, there)
        there.do(reply)
        if reply != 'e9':
            cross(here, there)
    here.hear(there.sent())
    air = [here.sent()]
    there.hear(air[0])
    for shooter, target, square in ((here, there, 'a9'), (there, here, 'j2'), (here, there, 'g8'), (there, here, 'f10'),
                                    (here, there, 'd2'), (there, here, 'c3')):
        shooter.do(square)
        air.append(shooter.sent())
        target.hear(air[-1])
        if square != 'c3':
            air.append(target.sent())
            shooter.hear(air[-1])
    assert air == [b'6 <PM:M>', b'7 <PM:a9>', b'7 <PM:S5>', b'7 <PM:j2>', b'6 <PM:H>', b'7 <PM:g8>', b'6 <PM:M>',
                   b'8 <PM:f10>', b'6 <PM:M>', b'7 <PM:d2>', b'6 <PM:M>', b'7 <PM:c3>']


def test_a_whole_game_between_two_stations(pair):
    here, there = pair
    wanted = [square for ship in battle(here.game).fleet for square in ship]
    wasted = [f'{column}{row}' for row in (2, 4, 6) for column in 'abcdef']
    for hit, miss in zip(wanted, wasted):
        here.do(hit)
        cross(here, there)
        if here.game.status == 'ended':
            break
        there.do(miss)
        cross(here, there)
    assert (battle(here.game).winner, battle(there.game).winner) == ('us', 'them')
    assert (here.game.status, there.game.status) == ('ended', 'ended')
    view = here.shown[-1]['view']
    assert view['step'] == 'over' and view['sunk']['us'] == [5, 4, 3, 3, 2]


def test_a_shot_waits_for_the_fleet_and_is_answered_once_it_stands(tmp_path):
    us = Station(tmp_path)
    us.hear(b'5 <P:3>')
    us.games.accept()
    us.sent()
    us.hear(b'7 <PM:a1>')
    assert not us.out
    us.place()
    assert us.sent() == b'6 <PM:H>'


def test_a_break_loses_a_shot_and_the_operator_sends_it_again(pair):
    here, there = pair
    here.do('b2')
    cross(here, there)
    there.do('a1')
    here.hear(there.sent())
    here.do('c2')
    assert here.sent() == b'6 <PM:H>7 <PM:c2>'  # Lost with the link.
    here, there = Station(here.root, 'N1TEST'), Station(there.root, 'N2TEST')
    here.games.resume()
    there.hear(resume := here.sent())
    there.games.resume()
    resumes = resume, there.sent()
    assert resumes == (b'11 <PU:3,5,c2>', b'11 <PU:3,3,a1>')
    here.hear(resumes[1])
    assert not here.out and not there.out and here.shown[-1]['view']['step'] == 'again'
    here.do('again')
    assert bytes(here.out) == b'15 <PM:H>\r\n<PM:c2>'
    cross(here, there)
    assert battle(here.game).moves == battle(there.game).moves == ['b2', 'M', 'a1', 'H', 'c2', 'M']


def test_an_answer_the_modem_refused_is_sent_when_asked(pair):
    here, there = pair
    there.refuses = 'the link is closing'
    here.do('a1')
    there.hear(here.sent())
    assert 'was not sent: the link is closing' in ' '.join(there.said) and there.shown[-1]['view']['step'] == 'again'
    there.refuses = ''
    there.do('again')
    assert there.sent() == b'6 <PM:H>'


def test_a_shot_chosen_early_goes_out_with_the_answer(pair):
    here, _ = pair
    here.do('a1')
    here.do('b4')
    here.do('b1')
    assert here.sent() == b'7 <PM:a1>' and here.shown[-1]['view']['aim'] == 'b1'
    here.hear(b'6 <PM:H>')
    assert not here.out
    here.hear(b'7 <PM:g8>')
    assert here.sent() == b'15 <PM:M>\r\n<PM:b1>'
    assert here.said[-2:] == ['You a1: hit.', 'N1TEST g8: miss. You shoot at b1.']
    assert here.shown[-1]['view']['aim'] is None and battle(here.game).open == ('us', 'b1')


def test_a_refused_shot_leaves_the_board_as_it_was(pair):
    here, _ = pair
    here.refuses = 'the link is closing'
    with pytest.raises(ValueError, match='closing'):
        here.do('a1')
    assert battle(here.game).moves == []


@pytest.mark.parametrize('text', ['S4', 'z9', 'a11', '', 'H H', pytest.param('x' * 3000, id='long'), '٣', 'S5,a1'])
def test_what_does_not_fit_stops_the_game_and_sends_nothing(pair, text):
    here, there = pair
    here.do('a1')
    cross(here, there)
    there.do('b2')
    cross(here, there)
    here.do('b1')
    here.sent()
    before = battle(here.game).moves
    here.hear(frame_message(f'<PM:{text}>') + b'6 <PM:H>')
    game = here.game
    assert game.question and battle(game).moves == before and not here.out
    assert any(row['raw'] == f'<PM:{text}>' for row in game.log)
    with pytest.raises(ValueError, match='no shot now'):
        here.do('c1')
    here.do('ignore')
    assert battle(here.game).moves == [*before, 'H'] and not here.game.question


def test_a_repeated_shot_is_answered_again_only_when_asked(pair):
    here, there = pair
    here.do('a1')
    there.hear(here.sent())
    assert there.sent() == b'6 <PM:H>'
    there.hear(b'7 <PM:a1>')
    assert not there.out and 'already shot at a1' in there.game.question
    there.do('again')
    assert there.sent() == b'6 <PM:H>' and not there.game.question


def test_an_answer_that_was_misread_is_put_right(pair):
    here, _ = pair
    here.do('a1')
    here.hear(b'7 <PM:S5>')
    assert here.game.question
    here.do('read H')
    assert battle(here.game).moves == ['a1', 'H']


def test_both_stations_shoot_first_and_the_one_that_invited_comes_first(pair):
    here, there = pair
    here.do('a1')
    there.do('b2')
    a, b = here.sent(), there.sent()
    here.hear(b)
    there.hear(a)
    cross(here, there)
    assert battle(here.game).moves == battle(there.game).moves == ['a1', 'H', 'b2', 'M']


@pytest.mark.parametrize('ready', [b'', b'10 <PM:READY>', b'6 <PM:1>'])
def test_a_peer_that_waits_after_accepting(tmp_path, ready):
    us = Station(tmp_path)
    us.games.invite('battleship')
    us.sent()
    us.hear(b'4 <PR>' + ready)
    us.place()
    assert not us.out and us.shown[-1]['view']['step'] == 'fire' and not us.game.question
    us.do('a9')
    us.hear(b'6 <PM:m>8 <PM:A10>')
    assert us.sent() == b'7 <PM:a9>6 <PM:M>'
    assert battle(us.game).moves == ['a9', 'M', 'a10', 'M']


def test_a_peer_that_shoots_first_after_accepting(tmp_path):
    us = Station(tmp_path)
    us.games.invite('battleship')
    us.place()
    us.sent()
    us.hear(b'4 <PR>7 <PM:a1>')
    assert us.sent() == b'6 <PM:H>' and us.shown[-1]['view']['step'] == 'fire'


def test_a_declined_invitation_offers_the_next_number(tmp_path):
    us = Station(tmp_path)
    us.games.invite('battleship')
    us.sent()
    us.hear(b'4 <PJ>')
    assert us.shown[-1]['next'] == '/game invite battleship 4'
    us.games.command(us.shown[-1]['next'].split()[1:])
    us.place()
    assert us.sent() == b'5 <P:4>'
    us.hear(b'4 <PR>7 <PM:a2>')
    assert us.games.store.number('battleship') == '4'


@pytest.mark.parametrize('move, game', [('Nf3', 'chess'), ('5', 'battleship')])
def test_a_first_move_of_another_game_offers_the_next_number(tmp_path, move, game):
    us = Station(tmp_path)
    us.games.invite('battleship')
    us.sent()
    us.hear(b'4 <PR>' + frame_message(f'<PM:{move}>'))
    assert us.game.game == game and us.shown[-1]['next'] == '/game invite battleship 4'
    us.games.command(['invite', 'battleship', '4'])
    assert us.sent() == b'11 <PA>\r\n<P:4>'


def test_a_peers_own_number_replaces_ours(tmp_path):
    us = Station(tmp_path)
    us.hear(b'5 <P:5>')
    us.games.accept()
    us.hear(b'7 <PM:a1>')
    us.games.end()
    us.sent()
    us.games.invite('battleship')
    assert us.sent() == b'5 <P:5>'


def test_records_that_differ_wait_for_the_operator(pair):
    here, there = pair
    here.do('a1')
    cross(here, there)
    here.hear(frame_message('<PU:3,9,c3>'))
    assert 'the records differ' in here.game.question and not here.out
    here.hear(b'7 <PM:b2>')
    here.do('ignore')
    assert here.sent() == b'6 <PM:M>'


def test_the_terminal_commands_reach_the_link(tmp_path):
    d = off_channel(tmp_path)
    d.receive('<P:3>')
    d.do('/game accept')
    d.do('/battleship place random')
    d.host.data.sent.clear()
    d.receive('<PM:a1>')
    answer, = d.host.data.sent
    assert answer in (b'6 <PM:M>', b'6 <PM:H>')
    d.do('/battleship c4')
    d.receive('<PM:M>')
    d.do('/battleship')
    assert d.host.data.sent[1:] == [b'7 <PM:c4>']
    assert any('your fleet' in str(line) for line in d.said)
    d.receive('<PM:b1>')
    d.do('/exact <PM:d4>')
    match, = d.session.games.store.all()
    assert battle(match).moves[-1] == 'd4' and battle(match).open == ('us', 'd4')
