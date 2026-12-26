# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Battleship: the rules, and the short texts its moves are sent as.

A shot is a square, `a1` to `j10`. Its answer is `M`, `H`, or `S` and the length of
the ship it sank. The station that answers shoots next, after a hit as after a miss.
A game is therefore one list of texts and who sent the first; the rest is replayed.
"""
from collections import Counter
import re

COLUMNS = 'abcdefghij'
SIZE = 10
FLEET = (5, 4, 3, 3, 2)
SHOT = re.compile(r'[a-j](?:10|[1-9])')
ANSWER = re.compile(r'M|H|S[2-5]')

#: The conventions between two programs, in one place.
ASSUMED = {
    'number': ('3', 'the number that invites to Battleship: its place in the other program\'s list'),
    'ready': ('', 'nothing is sent when a fleet is placed; a shot waits for the fleet'),
    'first': ('inviter', 'the station that invited shoots first; if the other one does, that counts'),
    'count': ('messages', 'a resume counts every shot and answer of both stations, and ends with the latest one'),
    'end': ('', 'nothing is sent after the answer that sinks the last ship'),
}


def read(text):
    """A shot or an answer in the form it is sent, whatever its case, or the text as it is."""
    plain = text.strip()
    return next((form for form in (plain.lower(), plain.upper())
                 if SHOT.fullmatch(form) or ANSWER.fullmatch(form)), text)


class Doubt(ValueError):
    """A message that does not fit the game. The operator decides what it was."""


def other(side):
    return 'them' if side == 'us' else 'us'


def cells(start, length, down):
    """The squares of a ship laid from `start`, to the right or down."""
    if not SHOT.fullmatch(start):
        raise ValueError(f'{start} is not a square; use a1 to j10')
    column, row = COLUMNS.index(start[0]), int(start[1:])
    if (row + length - 1 if down else column + length) > SIZE:
        raise ValueError(f'a ship of {length} from {start} leaves the board')
    return [start[0] + str(row + i) if down else COLUMNS[column + i] + start[1:] for i in range(length)]


def lines(square, length):
    """Every way a ship of `length` can lie over `square`."""
    column, row = COLUMNS.index(square[0]), int(square[1:])
    for back in range(length):
        if 0 <= column - back <= SIZE - length:
            yield cells(COLUMNS[column - back] + square[1:], length, False)
        if 1 <= row - back <= SIZE - length + 1:
            yield cells(square[0] + str(row - back), length, True)


def missing(fleet):
    """The lengths still to be placed, longest first."""
    return sorted((Counter(FLEET) - Counter(map(len, fleet))).elements(), reverse=True)


def place(fleet, start, length, down):
    """`fleet` with one more ship."""
    if length not in missing(fleet):
        raise ValueError(f'no ship of {length} is left to place')
    ship = cells(start, length, down)
    if taken := {square for placed in fleet for square in placed}.intersection(ship):
        raise ValueError(f'{min(taken)} already holds a ship')
    return [*fleet, ship]


def scatter(rng):
    """A whole fleet at random."""
    fleet = []
    while left := missing(fleet):
        try:
            fleet = place(fleet, rng.choice(COLUMNS) + str(rng.randint(1, SIZE)), left[0], rng.random() < .5)
        except ValueError:
            pass
    return fleet


class Battle:
    """One game as this station knows it. `first` is who sent moves[0], 'us' or 'them'."""

    def __init__(self, fleet=(), first=None, moves=()):
        self.fleet = [list(ship) for ship in fleet]
        self.first, self.moves = None, []
        #: What each side shot at, in order, and the answer it got.
        self.shots = {'us': {}, 'them': {}}
        #: The side and square of a shot that has no answer yet.
        self.open = None
        #: Who shoots next; None before the first shot.
        self.turn = None
        self.winner = None
        for index, text in enumerate(moves):
            self.add(self.sender(index) if index else first, text, sure=True)

    @property
    def ready(self):
        return not missing(self.fleet)

    def sunk(self, side):
        """The lengths `side` has sunk."""
        return [int(answer[1]) for answer in self.shots[side].values() if answer and answer[0] == 'S']

    def answer(self, square):
        """What our own board says to their shot."""
        ship = next((ship for ship in self.fleet if square in ship), None)
        if ship is None:
            return 'M'
        hit = self.shots['them'].keys() | {square}
        return f'S{len(ship)}' if hit.issuperset(ship) else 'H'

    def wrecks(self, side):
        """The squares of ships `side` has sunk, as far as the answers tell where they lie."""
        hits, found = set(), set()
        for square, answer in self.shots[side].items():
            if answer == 'H':
                hits.add(square)
            elif answer and answer[0] == 'S':
                fits = [line for line in lines(square, int(answer[1])) if hits.issuperset(set(line) - {square})]
                ship = fits[0] if len(fits) == 1 else [square]
                found.update(ship)
                hits.difference_update(ship)
        return found

    def _doubt_answer(self, square, answer):
        shots, wrecks = self.shots['us'], self.wrecks('us')
        left = Counter(FLEET) - Counter(self.sunk('us'))
        if answer == 'M':
            return None
        if answer[0] == 'S':
            length = int(answer[1])
            if not left[length]:
                return f'no ship of {length} is left to sink'
            if not any(all(cell == square or shots.get(cell) == 'H' for cell in line)
                       for line in lines(square, length)):
                return f'the hits around {square} do not make a ship of {length}'
        elif not any(all(cell == square or shots.get(cell, 'H') == 'H' and cell not in wrecks for cell in line)
                     for length in left for line in lines(square, length)):
            return f'no ship that is left fits over {square}'

    def add(self, side, text, *, sure=False):
        """One text sent by `side`. `sure` takes an answer that looks impossible."""
        who, whose = ('They', 'your') if side == 'them' else ('You', 'their')
        if self.winner:
            raise Doubt('the game is over')
        if ANSWER.fullmatch(text):
            if self.open is None or self.open[0] == side:
                raise Doubt(f'{text} answers no shot')
            shooter, square = self.open
            if side == 'them' and not sure and (why := self._doubt_answer(square, text)):
                raise Doubt(f'{text} cannot be right: {why}')
            self.shots[shooter][square] = text
            self.open, self.turn = None, side
            if len(self.sunk(shooter)) == len(FLEET):
                self.winner, self.turn = shooter, None
        elif SHOT.fullmatch(text):
            if self.open == (side, text):
                raise Doubt(f'{text} was already sent and has no answer yet')
            if self.open:
                raise Doubt(f'{who} shot at {text} before {self.open[1]} was answered')
            if text in self.shots[side]:
                raise Doubt(f'{who} already shot at {text}; the answer was {self.shots[side][text]}')
            if self.turn not in (None, side):
                raise Doubt(f'{who} shot at {text}, and it is {whose} turn')
            if not self.moves:
                self.first = side
            self.shots[side][text] = None
            self.open, self.turn = (side, text), None
        else:
            raise Doubt(f'{text!r} is not a Battleship message known here')
        self.moves.append(text)

    @property
    def resume(self):
        return len(self.moves), self.moves[-1] if self.moves else ''

    def sender(self, index):
        return self.first if index % 4 in (0, 3) else other(self.first)

    def behind(self, count, last):
        """After a break: how many of our latest texts the peer lacks, or, below zero, we lack of its."""
        ours, first = len(self.moves), self.first or 'them'
        if count < 0 or count <= ours and last != (self.moves[count - 1] if count else ''):
            raise Doubt(f'they end at message {count} with {last or "nothing"}, and our record differs')
        least = min(count, ours)
        senders = {first if i % 4 in (0, 3) else other(first) for i in range(least, min(max(count, ours), least + 4))}
        if senders - {'us' if count < ours else 'them'}:
            raise Doubt(f'they count {count} messages and we count {ours}; a lost one cannot explain that')
        return ours - count

    def grids(self):
        """Both boards, a square to a state: miss, hit, sunk, ship or open (shot, not answered)."""
        def marks(side):
            wrecks = self.wrecks(side)
            return {square: 'sunk' if square in wrecks else
                    {None: 'open', 'M': 'miss'}.get(answer, 'hit') for square, answer in self.shots[side].items()}
        ours = {square: 'ship' for ship in self.fleet for square in ship}
        return {**ours, **marks('them')}, marks('us')


MARKS = {'miss': 'o', 'hit': 'x', 'sunk': '#', 'ship': '=', 'open': '?'}


def text_board(battle):
    fleet, shots = battle.grids()
    rows = [f'    {"your fleet":<23}your shots', '    ' + ' '.join(COLUMNS) + '    ' + ' '.join(COLUMNS)]
    for row in range(1, SIZE + 1):
        left, right = (' '.join(MARKS.get(grid.get(f'{column}{row}'), '.') for column in COLUMNS)
                       for grid in (fleet, shots))
        rows.append(f' {row:>2} {left} {row:>2} {right}')
    return '\n'.join([*rows, '  = ship  o miss  x hit  # sunk  ? no answer yet'])
