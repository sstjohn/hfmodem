# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Chess between two stations: whole games, every spelling of a move, and games that outlive a link."""
from types import SimpleNamespace

import pytest

from hfmodem.contact import chess_service, chess_wire as wire, games, vchat as v
from hfmodem.contact.bbs import HostCatalog
from hfmodem.contact.chess_game import Position
from hfmodem.contact.game_store import Match, Store
from hfmodem.contact.vchat import frame_message
from hfmodem.kestrel.vara import vara_arq as arq
from hfmodem.tests.contact import test_battleship_play as battleship
from hfmodem.tests.contact.test_kestrel_pair import Channel, Peer

#: En passant, both castlings, a knight told from its twin, a capture that promotes to a knight, and
#: checks by Black before and after White's first.
WHOLE = ('e4 Nc6 e5 d5 exd6 Qxd6 Nf3 Bg4 Be2 O-O-O O-O Nf6 d3 Kb8 Nbd2 a6 h4 a5 h5 a4 h6 e6 hxg7 Be7 '
         'gxh8=N Qh2+ Nxh2 Bxe2 Qxe2 Nd4 Qe5 b6 Qxc7+ Kxc7 a3 Ne2+').split()


class Station(battleship.Station):
    def __init__(self, root, call, peer):
        super().__init__(root / 'games', peer)
        self.client.mycall = call

    def do(self, line):
        chess_service.chat(self.games, line)

    @property
    def board(self):
        return chess_service.Table(self.root.parent / 'chess').games.load(self.game.data['record'])

    @property
    def moves(self):
        return [m['san'] for m in self.board.moves]

    def moves_of(self, game, status=None):
        match = next(m for m in self.games.store.all() if m.game == game and status in (None, m.status))
        board = chess_service.Table(self.root.parent / 'chess').games.load(match.data['record'])
        return [m['san'] for m in board.moves]

    def relink(self):
        self.out.clear()
        self.client.link_generation += 1
        self.games.linked()


def texts(data):
    return [m.raw for m in games.read(data.decode())]


def cross(a, b):
    while a.out or b.out:
        b.hear(a.sent())
        a.hear(b.sent())


@pytest.fixture
def pair(tmp_path):
    here, there = Station(tmp_path / 'here', 'N1TEST', 'N2TEST'), Station(tmp_path / 'there', 'N2TEST', 'N1TEST')
    here.games.invite('chess')
    assert bytes(here.out) == b'5 <P:4>'
    cross(here, there)
    there.games.accept()
    cross(here, there)
    return here, there


def test_a_whole_game_with_a_lost_move_and_a_lost_link(pair):
    here, there = pair
    assert (here.game.data['side'], there.game.data['side']) == ('white', 'black')
    assert (here.board.white, there.board.black) == ('N1TEST', 'N2TEST')
    sent = {}
    for ply, san in enumerate(WHOLE):
        mover = here if ply % 2 == 0 else there
        mover.do(f'move {san}')
        sent[san] = texts(bytes(mover.out))
        if san == 'Nf6':
            # Black's move is lost with the link. Each side's resume says where it is, and Black's
            # brings the move.
            for station in pair:
                station.relink()
            assert len(here.moves) == 11 and len(there.moves) == 12
            here.games.command(['resume'])
            assert texts(bytes(here.out)) == ['<PU:4,11,e1g1>']
            cross(here, there)
            there.games.command(['resume'])
            assert texts(bytes(there.out)) == ['<PU:4,12,g8f6>']
        cross(here, there)
        if san == 'Nbd2':
            for station in pair:
                station.relink()
        assert here.moves == there.moves == WHOLE[:ply + 1]
    # The first move on a new link says where the game is by itself.
    assert sent['a6'] == ['<PU:4,15,b1d2>', '<PM:a7a6>']
    assert (sent['O-O-O'], sent['O-O'], sent['gxh8=N']) == (['<PM:e8c8>'], ['<PM:e1g1>'], ['<PM:g7h8n>'])
    assert here.board.position.fen() == there.board.position.fen() and not here.game.question


def test_mate_ends_the_game_and_a_rematch_starts_one(pair):
    here, there = pair
    for ply, san in enumerate(('f3', 'e5', 'g4', 'Qh4')):
        (here if ply % 2 == 0 else there).do(f'move {san}')
        cross(here, there)
    assert here.game.status == there.game.status == 'ended' and here.board.result == '0-1'
    there.games.rematch()
    assert texts(bytes(there.out)) == ['<PE>']
    cross(here, there)
    here.games.accept()
    cross(here, there)
    assert (there.game.data['side'], here.game.data['side']) == ('white', 'black') and here.moves == []
    here.do('resign')
    cross(here, there)
    assert here.board.result == '1-0' and there.game.status == 'ended'


FORMS = {'squares': {}, 'dash': dict(separator='-', promotion='=Q'), 'upper': dict(upper=True, promotion='Q'),
         'letters': dict(castling='O'), 'king takes rook': dict(castling='rook'), 'san': dict(san=True, promotion='=Q'),
         'san, zeros, no checks': dict(san=True, castling='0', checks=False, promotion='Q')}


@pytest.mark.parametrize('form', FORMS.values(), ids=FORMS)
def test_a_station_is_answered_in_the_form_it_writes(tmp_path, form):
    us = Station(tmp_path / 'us', 'N1TEST', 'N2TEST')
    us.hear(frame_message('<P:4>'))
    us.games.accept()
    us.sent()
    position, checked = Position.from_fen(), False
    for ply, san in enumerate(WHOLE):
        move = wire.read(position, san)
        text = wire.write(position, move, form)
        if ply % 2 == 0:
            us.hear(frame_message(f'<PM:{text}>'))
            if text == 'e4':
                # It could be a shot too.
                us.games.command(['is', 'chess'])
            checked |= san[-1] == '+'
        else:
            us.do(f'move {san}')
            sent, = texts(us.sent())
            if ply > 1 and san != 'O-O-O':
                # Whether a station marks a check shows with the first one it gives.
                assert sent == f'<PM:{text if checked else wire.write(position, move, form | dict(checks=True))}>'
            assert wire.read(position, games.read(sent)[0].value) == move
        position = position._push(move)
    assert us.moves == WHOLE


def test_every_spelling_reads_as_its_move():
    start = Position.from_fen()
    assert {wire.read(start, t) for t in ('e2e4', 'e2-e4', 'E2E4', 'E2-E4', 'e4', 'e4!?', 'Pe2e4')} == {'e2e4'}
    assert {wire.read(start, t) for t in ('Nf3', 'nf3', 'Ngf3', 'Ng1-f3', 'g1f3', 'G1F3')} == {'g1f3'}
    castling = Position.from_fen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
    assert {wire.read(castling, t) for t in ('O-O', '0-0', 'o-o', 'OO', 'e1g1', 'e1h1', 'Ke1-g1')} == {'e1g1'}
    assert {wire.read(castling, t) for t in ('O-O-O', '0-0-0', 'e1c1', 'e1a1', 'E1-C1')} == {'e1c1'}
    queening = Position.from_fen('3r3k/4P3/8/8/8/8/8/7K w - - 0 1')
    assert {wire.read(queening, t) for t in ('e7e8q', 'e7-e8=Q', 'E7E8Q', 'e8=Q', 'e8Q', 'e7e8', 'e8(Q)')} == {'e7e8q'}
    assert {wire.read(queening, t) for t in ('e7d8n', 'exd8=N', 'exd8N', 'e7xd8n', 'ed8n')} == {'e7d8n'}
    assert [wire.read(start, t) for t in ('e5', 'e2e5', 'O-O', 'M', 'a10', '', 'hello')] == [None] * 7


def test_the_first_move_says_who_has_white(tmp_path):
    # We invited, and the other program gives White to the station that accepts.
    here = Station(tmp_path / 'here', 'N1TEST', 'N2TEST')
    here.games.invite('chess')
    here.hear(frame_message('<PR>') + frame_message('<PM:d2d4>'))
    assert here.game.data['side'] == 'black' and here.moves == ['d4'] and here.board.white == 'N2TEST'
    here.do('move d5')
    assert texts(here.sent())[-1] == '<PM:d7d5>'
    # Both began at once: theirs stands.
    both = Station(tmp_path / 'both', 'N1TEST', 'N2TEST')
    both.games.invite('chess')
    both.hear(frame_message('<PR>'))
    both.do('move e4')
    both.hear(frame_message('<PM:d2d4>'))
    assert both.moves == ['d4'] and both.game.data['side'] == 'black'
    # We were invited and move first: White is ours, on both boards.
    guest = Station(tmp_path / 'guest', 'N1TEST', 'N2TEST')
    guest.hear(frame_message('<P:4>'))
    guest.games.accept()
    guest.do('move e4')
    assert guest.game.data['side'] == 'white' and texts(guest.sent())[-1] == '<PM:e2e4>'


def test_a_move_the_board_cannot_read_is_shown_and_played_by_hand(pair):
    here, there = pair
    here.do('move e4')
    here.sent()
    here.hear(frame_message('<PM:52-36>'))
    assert here.game.data['unread'] == '52-36' and here.moves == ['e4'] and 'sent 52-36' in here.said[-1]
    here.do('move e5')
    assert here.moves == ['e4', 'e5'] and not here.out and 'unread' not in here.game.data
    here.do('move Nf3')
    assert texts(here.sent()) == ['<PM:g1f3>']


def test_boards_that_differ_wait_for_the_operator(pair):
    here, there = pair
    here.do('move e4')
    cross(here, there)
    here.hear(frame_message('<PU:4,9,Nf3>'))
    assert 'N2TEST has 9 half-moves' in here.game.question
    there.sent()
    here.hear(frame_message('<PM:e7e5>'))
    with pytest.raises(ValueError, match='Agree in chat'):
        here.do('move Nf3')
    here.do('settle')
    here.do('move Nf3')
    assert here.moves == ['e4', 'e5', 'Nf3']


def test_a_resume_that_counts_whole_moves_is_understood_and_answered_alike(pair):
    here, there = pair
    for ply, san in enumerate(('e4', 'e5', 'Nf3', 'Nc6')):
        (here if ply % 2 == 0 else there).do(f'move {san}')
        cross(here, there)
    here.relink()
    here.hear(frame_message('<PU:4,2,b8c6>'))
    here.games.command(['resume'])
    assert texts(here.sent()) == ['<PU:4,2,b8c6>'] and not here.game.question


def test_a_repeated_move_changes_nothing_and_a_refused_send_leaves_the_board(pair):
    here, there = pair
    here.do('move e4')
    first = here.sent()
    there.hear(first)
    there.hear(first)
    assert there.moves == ['e4'] and 'unread' not in there.game.data
    there.refuses = 'link ended'
    with pytest.raises(ValueError, match='link ended'):
        there.do('move e5')
    assert there.moves == ['e4']


def test_two_chats_play_over_the_modem_and_go_on_after_a_lost_link(tmp_path, monkeypatch):
    def connect():
        channel = Channel(None, 65536)
        monkeypatch.setattr(arq, 'time', SimpleNamespace(monotonic=channel.clock))
        a, b = (Peer(channel, call, 500, tmp_path / call, HostCatalog()) for call in ('N0CALL', 'N1CALL'))
        b.command('/cq 11')
        channel.until(lambda: b.flow.state == v.State.WAITING and not channel.air, 'CQ slot wait')
        a.command('/call N1CALL 11')
        channel.until(lambda: all(p.client.connected and p.session.steps is None for p in (a, b)), 'connect')
        return channel, a, b

    def moves(peer):
        store = peer.session.games.store
        return [m['san'] for m in chess_service.Table(store.root.parent / 'chess').games.load(
            store.all()[0].data['record']).moves]

    def play(mover, san, count):
        mover.command(f'/chess move {san}')
        channel.until(lambda: len(moves(a)) == len(moves(b)) == count, san)

    channel, a, b = connect()
    a.command('/game invite chess')
    channel.until(lambda: any('invites you to chess' in str(line) for line in b.said), 'invitation')
    b.command('/game accept')
    channel.until(lambda: a.session.games.store.all()[0].status == 'playing', 'acceptance')
    play(a, 'e4', 1)
    play(b, 'e5', 2)
    a.command('/chess move Nf3')
    # Neither chat steps again: the move is lost with the link, and both programs start afresh.
    channel, a, b = connect()
    b.command('/game resume')
    channel.until(lambda: any('/game resume chess answers' in str(line) for line in a.said), 'resume')
    a.command('/game resume')
    channel.until(lambda: len(moves(b)) == 3, 'the lost move')
    play(b, 'Nc6', 4)
    assert moves(a) == moves(b) == ['e4', 'e5', 'Nf3', 'Nc6']
    assert not [detail for p in (a, b) for kind, detail in p.notices if kind == 'error']


def test_a_pawns_move_does_not_turn_chess_into_battleship(tmp_path):
    Store(tmp_path / 'games').learn(Match('N2TEST', game='chess', number='4'))
    here = Station(tmp_path, 'N1TEST', 'N2TEST')
    here.hear(frame_message('<P:4>'))
    here.games.accept()
    here.hear(frame_message('<PM:e4>'))
    assert here.game.game == 'chess' and here.moves == ['e4'] and not here.game.next
