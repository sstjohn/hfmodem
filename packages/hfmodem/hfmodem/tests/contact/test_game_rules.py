# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What a station's game messages may and may not do: send, file, choose a game, or lose a shot."""
import pytest

from hfmodem.contact import battleship_play, chess_service  # noqa: F401 -- both games known
from hfmodem.contact.battleship_play import battle
from hfmodem.contact.game_desk import KINDS
from hfmodem.contact.vchat import frame_message
from hfmodem.tests.contact.test_battleship_play import FLEET
from hfmodem.tests.contact.test_chess_play import Station, texts


@pytest.fixture
def us(tmp_path):
    return Station(tmp_path, 'N1TEST', 'N2TEST')


def ship(station, line):
    station.games.play('battleship', line.split())


def fleet(station):
    for start, length, way in FLEET:
        ship(station, f'place {start} {length} {way}')


def hear(station, *raws):
    for raw in raws:
        station.hear(frame_message(raw))


def match(station, game):
    return next(m for m in station.games.store.all() if m.game == game)


def both(station):
    """Chess where Black's move is awaited, and Battleship where their shot is."""
    station.games.invite('chess')
    hear(station, '<PR>')
    station.do('move e2e4')
    station.games.invite('battleship')
    hear(station, '<PR>')
    fleet(station)
    ship(station, 'a1')
    hear(station, '<PM:M>')
    station.sent()


def files(station):
    return [path for path in station.root.glob('*.json')]


# -- what is answered ------------------------------------------------------------

def test_a_shot_is_answered_only_in_a_game_that_is_on(us):
    hear(us, '<PM:a1>')
    assert not us.out and not files(us)
    hear(us, '<P:3>', '<PM:a1>')
    assert not us.out
    us.games.decline()
    us.sent()
    hear(us, '<PM:a1>')
    assert not us.out
    hear(us, '<P:3>')
    us.games.accept()
    fleet(us)
    us.sent()
    hear(us, '<PM:a1>')
    assert texts(us.sent()) == ['<PM:H>']
    us.games.end()
    us.sent()
    hear(us, '<PM:b1>')
    assert not us.out and battle(match(us, 'battleship')).moves == ['a1', 'H']


def test_a_shot_sent_with_the_invitation_is_answered_once_accepted(us):
    hear(us, '<P:3><PM:a1>')
    us.games.accept()
    assert texts(us.sent()) == ['<PR>']
    fleet(us)
    assert texts(us.sent()) == ['<PM:H>']


def test_a_resume_is_answered_by_one_press(us):
    us.games.invite('chess')
    hear(us, '<PR>')
    us.do('move e2e4')
    us.relink()
    hear(us, '<PU:4,1,e2e4>')
    assert not us.out and us.shown[-1]['resumes']
    us.games.command(['resume', 'chess'])
    assert texts(us.sent()) == ['<PU:4,1,e2e4>'] and not us.shown[-1]['resumes']


def test_one_press_is_one_message(us):
    us.games.invite('chess')
    hear(us, '<PR>', '<PM:e2e4>')
    us.relink()
    us.do('move e7e5')
    assert us.sent() == frame_message('<PU:4,1,e2e4>\r\n<PM:e7e5>')
    us.do('resign')
    assert us.sent() == frame_message('I resign\r\n<PA>')
    us.games.invite('battleship')
    hear(us, '<PR>', '<PM:5>')
    us.sent()
    us.games.command(us.shown[-1]['next'].split()[1:])
    assert us.sent() == frame_message('<PA>\r\n<P:4>')


# -- which game a message belongs to ---------------------------------------------

@pytest.mark.parametrize('game', ['battleship', 'chess'])
@pytest.mark.parametrize('text', ['e5', 'E5'])
def test_a_text_both_games_wait_for_is_the_operators_to_place(us, game, text):
    both(us)
    hear(us, f'<PM:{text}>')
    assert not us.out and us.moves_of('chess') == ['e4'] and battle(match(us, 'battleship')).moves == ['a1', 'M']
    assert us.shown[-1]['choice'] == dict(text=f'<PM:{text}>', games=['battleship', 'chess'])
    us.games.command(['is', game])
    assert us.moves_of('chess') == (['e4', 'e5'] if game == 'chess' else ['e4'])
    assert texts(us.sent()) == (['<PM:M>'] if game == 'battleship' else [])
    assert us.shown[-1]['choice'] is None


def test_a_text_only_one_game_waits_for_goes_there(us):
    both(us)
    hear(us, '<PM:a1>')
    assert texts(us.sent()) == ['<PM:H>'] and us.moves_of('chess') == ['e4']
    hear(us, '<PM:e5>')
    assert us.moves_of('chess') == ['e4', 'e5'] and not us.out


def test_a_chess_station_known_to_write_from_to_is_not_asked_about(us):
    both(us)
    hear(us, '<PM:e7e5>')
    us.do('move g1f3')
    us.sent()
    hear(us, '<PM:d5>')
    assert texts(us.sent()) == ['<PM:M>'] and us.moves_of('chess') == ['e4', 'e5', 'Nf3']


@pytest.mark.parametrize('number', ['3', '4'])
@pytest.mark.parametrize('text', ['e4', 'E4'])
@pytest.mark.parametrize('game', ['battleship', 'chess'])
def test_a_first_move_of_either_game_is_the_operators_to_place(us, number, text, game):
    hear(us, f'<P:{number}>')
    us.games.accept()
    us.sent()
    hear(us, f'<PM:{text}>')
    assert not us.out and us.shown[-1]['choice'] == dict(text=f'<PM:{text}>', games=['battleship', 'chess'])
    us.games.command(['is', game])
    found = match(us, game)
    if game == 'chess':
        assert us.moves_of('chess') == ['e4']
    else:
        fleet(us)
        assert texts(us.sent()) == ['<PM:M>']
    assert found.number == number and us.games.store.number(game) == number
    us.games.end()
    us.sent()
    hear(us, f'<P:{number}>')
    us.games.accept()
    us.sent()
    hear(us, f'<PM:{text}>')
    assert us.shown[-1]['choice'] is None


def test_what_follows_an_unplaced_text_waits_behind_it(us):
    both(us)
    hear(us, '<PM:e5>', '<PM:Nf6>')
    assert us.moves_of('chess') == ['e4'] and not us.out
    us.games.command(['is', 'battleship'])
    assert us.moves_of('chess') == ['e4', 'Nf6'] and texts(us.sent()) == ['<PM:M>']


def test_an_end_with_two_games_open_is_the_operators_to_place(us):
    both(us)
    hear(us, '<PA>')
    assert match(us, 'chess').open and match(us, 'battleship').open
    us.games.command(['is', 'chess'])
    assert not match(us, 'chess').open and match(us, 'battleship').open


# -- shots out of turn ---------------------------------------------------------------

def playing(us):
    us.games.invite('battleship')
    hear(us, '<PR>')
    fleet(us)
    us.sent()


def test_a_shot_before_the_answer_is_answered_in_turn(us):
    playing(us)
    ship(us, 'b2')
    us.sent()
    hear(us, '<PM:a1>')
    assert not us.out and not match(us, 'battleship').question
    hear(us, '<PM:M>')
    assert texts(us.sent()) == ['<PM:H>'] and battle(match(us, 'battleship')).moves == ['b2', 'M', 'a1', 'H']


def test_two_shots_running_are_both_answered(us):
    playing(us)
    ship(us, 'b2')
    hear(us, '<PM:M>')
    us.sent()
    hear(us, '<PM:a1>', '<PM:b1>')
    assert texts(us.sent()) == ['<PM:H>'] and not match(us, 'battleship').question
    ship(us, 'c2')
    us.sent()
    hear(us, '<PM:b1>', '<PM:M>')
    assert texts(us.sent()) == ['<PM:H>'] and not match(us, 'battleship').question
    assert battle(match(us, 'battleship')).moves == ['b2', 'M', 'a1', 'H', 'c2', 'M', 'b1', 'H']


# -- what is kept ----------------------------------------------------------------------

def test_a_flood_of_invitations_leaves_one_and_no_file(us):
    hear(us, ''.join(f'<P:{n}>' for n in range(600)))
    assert len(us.games.store.all()) <= 3 and not files(us) and len(us.said) < 30
    hear(us, *['<P:4>'] * 5)
    assert len([m for m in us.games.store.all() if m.game == 'chess']) == 1 and not files(us)
    us.games.accept()
    assert len(files(us)) == 1


def test_an_invitation_beside_an_open_game_replaces_it_only_when_accepted(us):
    us.games.invite('chess')
    hear(us, '<PR>', '<PM:e2e4>')
    hear(us, '<P:4>')
    assert us.moves_of('chess', 'playing') == ['e4']
    us.sent()
    us.games.accept()
    assert texts(us.sent()) == ['<PR>']
    assert [m.status for m in us.games.store.all()] == ['playing', 'ended']


@pytest.mark.parametrize('damage', ['{', '[]', '{"version": 1}', 'moves', 'log', 'board'])
def test_a_damaged_game_is_set_aside_and_the_others_open(us, tmp_path, damage):
    both(us)
    bad = us.root / f'{match(us, "battleship").id}.json'
    if damage == 'moves':
        bad.write_text(bad.read_text().replace('"a1"', '"zz"'))
    elif damage == 'log':
        import json
        bad.write_text(json.dumps(json.loads(bad.read_text()) | dict(log='x')))
    elif damage == 'board':
        bad = us.root / f'{match(us, "chess").id}.json'
        (us.root.parent / 'chess' / f'{match(us, "chess").data["record"]}.json').write_text('{')
    else:
        bad.write_text(damage)
    again = Station(tmp_path, 'N1TEST', 'N2TEST')
    again.games.linked()
    assert [m.game for m in again.games.store.all()] == ['battleship' if damage == 'board' else 'chess']
    assert not bad.exists() and bad.with_suffix('.damaged').exists()
    assert sum(bad.stem in line for line in again.said) == 1


def test_a_game_belongs_to_the_call_it_was_played_under(us, tmp_path):
    both(us)
    assert {m.mycall for m in us.games.store.all()} == {'N1TEST'}
    club = Station(tmp_path, 'N9CLUB', 'N2TEST')
    club.games.linked()
    assert not club.said
    club.games.invite('chess')
    hear(club, '<PR>')
    assert len([m for m in club.games.store.all() if m.game == 'chess' and m.open]) == 2




# -- a lost answer, a closed question, and another way to resume -------------------------

@pytest.mark.parametrize('answer, kept', [('M', 'M'), ('h', 'H')])
def test_a_missing_answer_is_entered_by_hand_and_play_goes_on(us, answer, kept):
    playing(us)
    ship(us, 'b2')
    hear(us, '<PM:M>', '<PM:c3>')
    ship(us, 'b3')
    us.sent()
    hear(us, '<PM:c4>')
    assert us.shown[-1]['view']['kept'] == ['c4'] and not us.out
    with pytest.raises(ValueError, match='read'):
        ship(us, 'read c5')
    ship(us, f'read {answer}')
    assert texts(us.sent()) == ['<PM:M>']
    assert battle(match(us, 'battleship')).moves == ['b2', 'M', 'c3', 'H', 'b3', kept, 'c4', 'M']
    assert us.shown[-1]['view']['kept'] == []


def test_ending_a_game_settles_what_was_held_for_it(us):
    both(us)
    hear(us, '<PM:e5>')
    us.shown.clear()
    us.games.command(['end', 'chess'])
    assert texts(us.sent()) == ['<PA>', '<PM:M>']
    last = {record['game']: record for record in us.shown}
    assert last['chess']['choice'] is last['battleship']['choice'] is None


@pytest.mark.parametrize('value', ['chess', '1', '4'])
def test_a_resume_that_fits_the_one_game_on_is_taken(us, value):
    us.games.invite('chess')
    hear(us, '<PR>')
    us.do('move e2e4')
    hear(us, '<PM:e7e5>')
    us.relink()
    hear(us, f'<PU:{value},2,e7e5>')
    assert us.shown[-1]['asked'] and not match(us, 'chess').question


def test_a_resume_of_another_game_goes_to_the_one_it_fits_or_nowhere(us):
    both(us)
    us.relink()
    hear(us, '<PU:9,2,M>')
    assert us.shown[-1]['game'] == 'battleship' and us.shown[-1]['asked']
    hear(us, '<PU:9,17,Qxd6>')
    assert 'not saved here' in us.said[-1] and not match(us, 'chess').question


def test_a_file_that_cannot_be_read_for_a_moment_stays(us, tmp_path):
    both(us)
    path = us.root / f'{match(us, "battleship").id}.json'
    path.chmod(0)
    again = Station(tmp_path, 'N1TEST', 'N2TEST')
    assert [m.game for m in again.games.store.all()] == ['chess']
    path.chmod(0o600)
    assert len(again.games.store.all()) == 2 and not list(us.root.glob('*.damaged'))


def test_our_invitation_outlives_a_restart(us, tmp_path):
    us.games.invite('chess')
    hear(us, '<P:3>')
    again = Station(tmp_path, 'N1TEST', 'N2TEST')
    assert [m.status for m in again.games.store.all()] == ['invited'] and not files(us)
    hear(again, '<PR>')
    assert match(again, 'chess').status == 'playing'
    third = Station(tmp_path, 'N1TEST', 'N2TEST')
    assert [m.status for m in third.games.store.all()] == ['playing']
    hear(third, '<PR>')
    assert 'accepted, and no invitation' in third.said[-1]


def test_a_game_known_by_another_number_is_not_asked_about(us):
    both(us)
    hear(us, '<PM:e5>')
    us.shown.clear()
    us.games.command(['end', 'battleship'])
    assert us.shown[-1]['game'] == 'chess' and us.shown[-1]['choice'] is None
    assert us.shown[-1]['turn'] == 'us'


def test_no_answer_drops_a_game_with_our_moves(us):
    us.games.invite('chess')
    hear(us, '<PR>')
    us.do('move e2e4')
    hear(us, '<PM:e5>')
    assert us.shown[-1]['choice']['games'] == ['battleship', 'chess']
    us.games.command(['is', 'battleship'])
    board = match(us, 'chess')
    assert board.status == match(us, 'battleship').status == 'playing'
    assert KINDS['chess']._board(us.games, board)[1].moves[0]['uci'] == 'e2e4'
    assert {r['game']: r for r in us.shown}['chess']['choice'] is None
