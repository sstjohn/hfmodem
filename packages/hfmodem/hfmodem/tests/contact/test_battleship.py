# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The rules of Battleship and what a doubtful message does to a game."""
import random

import pytest

from hfmodem.contact.battleship import FLEET, Battle, Doubt, missing, place, scatter, text_board

FLEET_AT = [['a1', 'b1', 'c1', 'd1', 'e1'], ['a3', 'b3', 'c3', 'd3'], ['a5', 'b5', 'c5'], ['a7', 'b7', 'c7'], ['j9', 'j10']]


def test_a_fleet_is_placed_inside_the_board_and_apart():
    fleet = place([], 'j9', 2, True)
    assert fleet == [['j9', 'j10']] and missing(fleet) == [5, 4, 3, 3]
    for start, length, down, why in (('j10', 3, True, 'leaves'), ('h10', 3, False, 'already'), ('a1', 2, True, 'no ship'),
                                     ('k1', 3, True, 'not a square')):
        with pytest.raises(ValueError, match=why):
            place(fleet, start, length, down)
    assert sorted(map(len, scatter(random.Random(3))), reverse=True) == list(FLEET)


@pytest.mark.parametrize('seed', range(5))
def test_two_boards_agree_through_a_whole_game(seed):
    rng = random.Random(seed)
    ours, theirs = Battle(scatter(rng)), Battle(scatter(rng))
    board = [column + str(row) for column in 'abcdefghij' for row in range(1, 11)]
    aims = {id(b): rng.sample(board, 100) for b in (ours, theirs)}
    shooter, target = ours, theirs
    while not ours.winner:
        square = aims[id(shooter)].pop()
        shooter.add('us', square)
        target.add('them', square)
        answer = target.answer(square)
        target.add('us', answer)
        shooter.add('them', answer)
        shooter, target = target, shooter
    assert {ours.winner, theirs.winner} == {'us', 'them'}
    assert ours.moves == theirs.moves and ours.resume == theirs.resume
    again = Battle(ours.fleet, ours.first, ours.moves)
    assert (again.shots, again.winner, again.grids()) == (ours.shots, ours.winner, ours.grids())


def test_the_answering_station_shoots_next_after_a_hit():
    battle = Battle(FLEET_AT, 'us', ['j2', 'H', 'g8', 'M', 'f10'])
    assert battle.open == ('us', 'f10') and battle.turn is None
    battle.add('them', 'M')
    assert battle.turn == 'them'


@pytest.mark.parametrize('moves, text, why', [
    (['a1'], 'c1', 'before a1 was answered'),
    (['a1', 'M'], 'M', 'answers no shot'),
    (['a1'], 'S4', 'do not make a ship of 4'),
    (['a1'], 'S6', 'not a Battleship message'),
    (['a1'], 'a١', 'not a Battleship message'),
    (['a1', 'M', 'c1', 'H'], 'd1', 'it is your turn'),
    (['a1', 'M', 'c1', 'H', 'b2', 'M'], 'c1', 'already shot at c1; the answer was H'),
    (['a1', 'H', 'c1', 'H', 'a2', 'S2', 'c2', 'M', 'b2'], 'S2', 'no ship of 2 is left'),
])
def test_what_does_not_fit_is_a_doubt_and_changes_nothing(moves, text, why):
    battle = Battle(FLEET_AT, 'us', moves)
    with pytest.raises(Doubt, match=why):
        battle.add('them', text)
    assert battle.moves == moves


def test_a_resume_tells_whose_messages_were_lost():
    battle = Battle(FLEET_AT, 'them', ['c1', 'H', 'g8'])
    assert battle.resume == (3, 'g8')
    assert [battle.behind(3, 'g8'), battle.behind(1, 'c1'), battle.behind(5, 'd4')] == [0, 2, -2]
    for count, last in ((3, 'g7'), (0, ''), (6, 'd4'), (-1, ''), (10**9, 'a1')):
        with pytest.raises(Doubt):
            battle.behind(count, last)
    assert Battle().behind(1, 'a1') == -1


def test_the_text_board_shows_ships_and_shots_apart():
    battle = Battle(FLEET_AT, 'them', ['c1', 'H', 'g8', 'H', 'j9', 'H', 'g9', 'S2', 'j10', 'S2', 'a1'])
    rows = text_board(battle).splitlines()
    assert rows[2] == '  1 = = x = = . . . . .  1 ? . . . . . . . . .'
    assert rows[11].split()[10] == '#' and rows[9].split()[-4] == '#'
    assert max(map(len, rows)) < 50
