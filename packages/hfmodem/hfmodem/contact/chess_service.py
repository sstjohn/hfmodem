# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Chess for the chat commands and the station page: games on this station, and games over the air."""
from pathlib import Path

from . import chess_wire as wire
from .chess_game import Game, Games, Position
from .game_desk import KINDS, Kind
from .game_store import Store
from .games import CHESS_MOVE

HELP = ('/chess new WHITE BLACK | list | board [GAME] | pgn [GAME] | move [GAME] MOVE | undo [GAME] | settle [GAME] | '
        'draw [GAME] | resign [GAME] [white|black]. Without GAME: the one with the connected station')
SIDES = {'white': 'w', 'black': 'b'}
OTHER = {'white': 'black', 'black': 'white'}


class Table:
    """The chess games under `root`, and the stations some of them are played with."""

    def __init__(self, root):
        self.games, self.matches = Games(root), Store(Path(root).parent / 'games')

    def match(self, ident):
        return next((m for m in self.matches.all() if m.data.get('record') == ident), None)

    def new(self, white, black):
        game = Game(white, black)
        self.games.save(game)
        return game

    def _going(self, ident):
        game, match = self.games.load(ident), self.match(ident)
        if match is not None and not match.open:
            raise ValueError('the game has ended')
        return game, match

    def _keep(self, game, match):
        self.games.save(game)
        if match is not None:
            _mark(game, match)
            self.matches.save(match)
        return game

    def move(self, ident, text, ply=None):
        """Play a move here: either side's on this station, the other station's in a game on the air."""
        game, match = self._going(ident)
        if match is not None and not theirs(game, match):
            raise ValueError(f'connect to {match.peer} to send your move')
        game.move(_read(game, text), expected_ply=len(game.moves) if ply is None else ply)
        return self._keep(game, match)

    def undo(self, ident, ply=None):
        game, match = self.games.load(ident), self.match(ident)
        if ply is not None and ply != len(game.moves):
            raise ValueError('the game has changed since it was shown')
        if not _may_undo(game, match):
            raise ValueError(f'{match.peer} has this move on the board too')
        game.undo()
        return self._keep(game, match)

    def draw(self, ident):
        game, match = self.games.load(ident), self.match(ident)
        game.claim_draw()
        return self._keep(game, match)

    def agree(self, ident):
        """A draw the players agreed on between themselves."""
        game, match = self.games.load(ident), self.match(ident)
        if game.result != '*':
            raise ValueError('the game has ended')
        game.result = '1/2-1/2'
        return self._keep(game, match)

    def resign(self, ident, side):
        game, match = self.games.load(ident), self.match(ident)
        game.resign(side)
        return self._keep(game, match)

    def load(self, pgn):
        game = Game.from_pgn(pgn)
        self.games.save(game)
        return game

    def settle(self, ident):
        """The players agree on the board as it is here."""
        game, match = self._going(ident)
        if match is None or not match.question:
            raise ValueError('there is nothing to settle in this game')
        match.question = ''
        self.matches.save(match)
        return game

    def view(self, ident):
        """Everything a board shows."""
        game, match = self.games.load(ident), self.match(ident)
        position = game.position
        legal = () if game.result != '*' or match is not None and not match.open else position.legal_moves()
        return dict(id=game.id, white=game.white, black=game.black, cells=''.join(position.cells), turn=position.turn,
                    check=position.in_check(), result=game.result, moves=[m['san'] for m in game.moves],
                    last=game.moves[-1]['uci'] if game.moves else None, start=game.initial.split()[1],
                    number=int(game.initial.split()[5]), legal={m: position.san(m, legal) for m in legal},
                    claim=game.can_claim_draw(), undo=_may_undo(game, match), station=match and dict(
                        call=match.peer, side=match.data['side'], status=match.status, question=match.question,
                        unread=match.data.get('unread', '')))

    def rows(self):
        """One line for each game, the latest played first."""
        stations = {m.data['record']: m.peer for m in self.matches.all() if m.data.get('record')}
        found = []
        for path in sorted(self.games.root.glob('*.json'), key=lambda path: path.stat().st_mtime, reverse=True):
            try:
                game = self.games.load(path.stem)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            found.append(dict(id=game.id, white=game.white, black=game.black, result=game.result,
                              moves=len(game.moves), call=stations.get(game.id)))
        return found


def _may_undo(game, match):
    """In a game on the air, only a move the operator played for the other station, or any while the boards differ."""
    return bool(game.moves) and (match is None or bool(match.question) or not theirs(game, match)
                                 and game.moves[-1]['delivery'] != 'received')


def _read(game, text):
    if game.result != '*':
        raise ValueError('the game has ended')
    if (move := wire.read(game.position, text)) is None:
        raise ValueError(f'{text} is not a legal move here')
    return move


def _mark(game, match):
    """Bring `match` up to its board: whose turn it is, and what a resume would say."""
    count = len(game.moves)
    last = wire.write(game.before(count), game.moves[-1]['uci'], match.data.get('form', {})) if count else ''
    match.data.pop('unread', None)
    match.data.update(over=game.result != '*', at=f'{wire.COUNTS[match.data.get("count", 0)](count)},{last}',
                      turn='them' if theirs(game, match) else 'us')
    if game.result != '*':
        match.status = 'ended'


def theirs(game, match):
    """Whether it is the other station's turn."""
    return game.position.turn != SIDES[match.data['side']]


class Chess(Kind):
    name, title, number = 'chess', 'chess', wire.NUMBER

    def claims(self, value):
        return CHESS_MOVE.fullmatch(value) is not None

    def fits(self, value):
        # `e4` alone is a pawn's move, and a shot at Battleship.
        return self.claims(value) or any(form.fullmatch(value) for form in (wire.PAWN, wire.PAWN_UPPER))

    def opens(self, value):
        return self.claims(value) or wire.read(Position.from_fen(), value) is not None

    def expects(self, desk, match, value):
        if match.question:
            return False
        if match.data.get('form', {}).get('san') is False and not self.claims(value):
            return False
        if 'record' not in match.data:
            return self.opens(value)
        return self._reads(self._board(desk, match)[1], match, value)[0] is not None

    def check(self, desk, match):
        if 'record' in match.data:
            try:
                game = self._table(desk).games.load(match.data['record'])
            except FileNotFoundError:
                raise ValueError('its board is gone') from None
            SIDES[match.data['side']], theirs(game, match)

    # -- the board ----------------------------------------------------------------

    @staticmethod
    def _table(desk):
        return Table(desk.store.root.parent / 'chess')

    def _board(self, desk, match):
        """The match's board, set up if there is none yet."""
        table = self._table(desk)
        if 'record' in match.data:
            return table, table.games.load(match.data['record'])
        side = 'white' if (match.inviter == 'us') == (wire.WHITE == 'inviter') else 'black'
        mine = match.mycall or desk.mycall
        game = Game(*((mine, match.peer) if side == 'white' else (match.peer, mine)))
        match.data.update(record=game.id, side=side)
        self._played(table, game, match)
        return table, game

    @staticmethod
    def _change_sides(game, match):
        game.white, game.black = game.black, game.white
        match.data['side'] = OTHER[match.data['side']]

    def _played(self, table, game, match):
        table.games.save(game)
        _mark(game, match)

    def began(self, desk, match):
        self._board(desk, match)
        desk.session.say(f'you have {match.data["side"].capitalize()}. /chess board shows the board'
                         + (', and /chess move e4 plays' if match.data['side'] == 'white' else ''))

    # -- what the other station sends -------------------------------------------------

    def heard(self, desk, match, message, chat):
        if message.tag != 'PM' or not message.value:
            return
        text = message.value
        table, game = self._board(desk, match)
        if self._take(game, match, text):
            self._played(table, game, match)
            over = '' if game.result == '*' else f' {OUTCOME[game.result]}.'
            desk.session.say(f'{match.peer} played {game.moves[-1]["san"]}.{over or " Your move"}')
        elif game.moves and not theirs(game, match) and wire.read(game.before(len(game.moves)), text) == \
                game.moves[-1]['uci']:
            desk.session.say(f'{match.peer} sent {game.moves[-1]["san"]} again; it is on the board')
        elif match.open:
            match.data['unread'] = text
            desk.session.say(f'{match.peer} sent {text}. /chess move MOVE plays it on the board')

    @staticmethod
    def _reads(game, match, text):
        """The move of theirs that `text` is now, or None, and whether it is White's first and so gives them White."""
        if game.result != '*' or not match.open:
            return None, False
        if theirs(game, match) and (move := wire.read(game.position, text)):
            return move, False
        if match.data['side'] == 'white' and len(game.moves) <= 1:
            return wire.read(Position.from_fen(game.initial), text), True
        return None, False

    def _take(self, game, match, text):
        """Play the other station's move if the board can read it."""
        move, white = self._reads(game, match, text)
        if move is None:
            return False
        if white:
            if game.moves:
                game.undo()
            self._change_sides(game, match)
        match.data['form'] = wire.learn(game.position, move, text, match.data.get('form', {}))
        game.move(move, expected_ply=len(game.moves), delivery='received')
        return True

    # -- what we send -----------------------------------------------------------------

    def play(self, desk, match, text):
        """Our move, sent and put on the board; or theirs, when the operator plays it for them."""
        table, game = self._board(desk, match)
        if match.question:
            raise ValueError(match.question)
        if match.status in ('invited', 'offered'):
            raise ValueError(f'waiting for {match.peer} to accept' if match.status == 'invited' else
                             'accept the invitation first: /game accept')
        if not game.moves and theirs(game, match):
            self._change_sides(game, match)
        move, ours, where = _read(game, text), not theirs(game, match), ''
        if ours:
            # The first move on a new link says where the game stood, in the same message.
            where = '' if desk.under_way(match) else desk.where(match) or ''
            told = f'<PM:{wire.write(game.position, move, match.data.get("form", {}))}>'
            desk.tell(f'{where}\r\n{told}' if where else told, match)
        san = game.move(move, expected_ply=len(game.moves))
        self._played(table, game, match)
        desk.keep(match)
        over = '' if game.result == '*' else f' {OUTCOME[game.result]}.'
        desk.session.say((f'sent {san} to {match.peer}{", with where the board stood" if where else ""}.' if ours else f'{match.peer} played {san}.') + over)

    def typed(self, desk, match, message):
        """A move sent by hand goes on the board too."""
        if message.tag == 'PM' and message.value and 'record' in match.data:
            table, game = self._board(desk, match)
            if game.result == '*' and not theirs(game, match) and (move := wire.read(game.position, message.value)):
                game.move(move, expected_ply=len(game.moves))
                self._played(table, game, match)

    def resign(self, desk, match):
        table, game = self._board(desk, match)
        game.resign(match.data['side'])
        desk.tell('I resign\r\n<PA>', match)
        self._played(table, game, match)
        desk.keep(match)
        desk.session.say(f'you resigned to {match.peer}. {OUTCOME[game.result]}.')

    # -- after a lost link --------------------------------------------------------------

    def resume(self, match):
        """How far the board here is: the count and the last move."""
        # Of a finished game the other station may still lack the last move.
        return match.data.get('at') if match.status == 'playing' or match.data.get('over') else None

    @staticmethod
    def _stands(game, half, way, count, last):
        """Whether `count` and `last` say that a board is where this one was after `half` half-moves."""
        return count.strip() == str(wire.COUNTS[way](half)) and (
            not half or wire.read(game.before(half), last) == game.moves[half - 1]['uci'])

    def follows(self, desk, match, count, last):
        game = self._board(desk, match)[1]
        ours = len(game.moves)
        return any(self._stands(game, ours, way, count, last)
                   or ours and theirs(game, match) and self._stands(game, ours - 1, way, count, last)
                   or count.strip() == str(wire.COUNTS[way](ours + 1)) and self._reads(game, match, last)[0]
                   for way in range(len(wire.COUNTS)))

    def resumed(self, desk, match, count, last):
        table, game = self._board(desk, match)
        ours, say, match.question = len(game.moves), desk.session.say, ''
        for way in range(len(wire.COUNTS)):
            if self._stands(game, ours, way, count, last):
                match.data['count'] = way
                _mark(game, match)
                return say(f'both boards agree after {ours} half-moves. ' + (
                    f'{OUTCOME[game.result]}.' if game.result != '*' else f'It is {match.peer}\'s move' if theirs(game, match) else 'It is your move'))
            if ours and theirs(game, match) and self._stands(game, ours - 1, way, count, last):
                match.data['count'] = way
                return say(f'{match.peer} is one move behind, before your {game.moves[-1]["san"]}')
            if count.strip() == str(wire.COUNTS[way](ours + 1)) and self._take(game, match, last):
                match.data['count'] = way
                self._played(table, game, match)
                return say(f'{match.peer} played {game.moves[-1]["san"]} before the link was lost. Your move')
        if not match.open:
            return None
        here = f'{ours} half-moves, the last {game.moves[-1]["san"]}' if ours else 'no moves'
        match.question = (f'{match.peer} has {count or "?"} half-moves, the last {last or "none"}; here there are {here}. '
                          'Agree in chat, make this board match, then /chess settle')
        say(match.question)

    # -- what is shown --------------------------------------------------------------------

    def status(self, match):
        return f'{match.status}, you have {match.data["side"].capitalize()}' if 'side' in match.data else match.status

    def turn(self, match):
        return match.data.get('turn', '') if match.open else ''

    def view(self, match):
        return {'record': match.data.get('record')}


OUTCOME = {'1-0': 'White won', '0-1': 'Black won', '1/2-1/2': 'The game is drawn'}
KINDS['chess'] = Chess()


def chat(desk, text):
    """A `/chess` command in a chat, where a game with the connected station is played over the air."""
    words = text.split()
    table = Table(desk.store.root.parent / 'chess')
    match = desk.current('chess') if desk.session.client.connected else None
    record = match and match.data.get('record')
    verb, rest = (words[0], words[1:]) if words else ('', [])
    named = rest and (table.games.root / f'{rest[0]}.json').exists()
    if verb in ('board', 'pgn', 'move', 'undo', 'settle', 'draw', 'resign') and not named:
        if not record:
            raise ValueError('name a game from /chess list, or invite the connected station: /game invite chess')
        rest = [record, *rest]
    if record and rest[:1] == [record] and (verb, len(rest)) in (('move', 2), ('resign', 1)):
        KINDS['chess'].play(desk, match, rest[1]) if verb == 'move' else KINDS['chess'].resign(desk, match)
        return None
    answer = command(table.games.root, ' '.join([verb, *rest]))
    if record and rest[:1] == [record] and verb in ('undo', 'settle', 'draw', 'resign'):
        desk.show(desk.store.load(match.id))
    return answer


def command(root, text):
    words = text.split()
    table = Table(root)
    verb, rest = (words[0], words[1:]) if words else ('', [])
    if words == ['list']:
        return '\n'.join(f'{r["id"]}: {r["white"]} - {r["black"]}, {r["moves"]} half-moves, {r["result"]}'
                         + (f', with {r["call"]}' if r['call'] else '')
                         for r in table.rows()) or 'No saved chess games'
    if verb == 'new' and len(rest) == 2:
        game = table.new(*rest)
        return f'Chess game {game.id} on this station: White {game.white}, Black {game.black}'
    if verb == 'board' and len(rest) == 1:
        return table.games.load(rest[0]).position.board()
    if verb == 'pgn' and len(rest) == 1:
        return table.games.load(rest[0]).pgn()
    acts = {('move', 2): table.move, ('undo', 1): table.undo, ('draw', 1): table.draw,
            ('resign', 2): table.resign, ('settle', 1): table.settle}
    if (verb, len(rest)) not in acts:
        raise ValueError(HELP)
    game = acts[verb, len(rest)](*rest)
    last = f'{game.moves[-1]["san"]}; ' if verb in ('move', 'undo') and game.moves else ''
    return f'{game.id}: {last}{game.result} (saved locally)'
