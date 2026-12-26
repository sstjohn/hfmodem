# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Correspondence chess: the rules, a game's record, and its files. Nothing here reaches the air."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
from uuid import uuid4

from .chat_channels import atomic_json

START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
RESULTS = ('*', '1-0', '0-1', '1/2-1/2')


def square(text):
    if not re.fullmatch('[a-h][1-8]', text):
        raise ValueError('invalid square')
    return ord(text[0]) - 97 + 8 * (int(text[1]) - 1)


def name(sq):
    return chr(97 + sq % 8) + str(sq // 8 + 1)


def colour(piece):
    return 'w' if piece.isupper() else 'b'


@dataclass(frozen=True)
class Position:
    cells: tuple[str, ...]
    turn: str
    castling: str
    ep: int | None
    halfmove: int
    fullmove: int

    @classmethod
    def from_fen(cls, fen=START):
        board, turn, castling, ep, half, full = fen.split()
        rows = board.split('/')
        if len(rows) != 8:
            raise ValueError('FEN requires eight ranks')
        cells = []
        for row in reversed(rows):
            rank = []
            for c in row:
                if c in '12345678':
                    rank.extend('.' * int(c))
                elif c in 'PNBRQKpnbrqk':
                    rank.append(c)
                else:
                    raise ValueError('invalid FEN piece')
            if len(rank) != 8:
                raise ValueError('FEN rank requires eight squares')
            cells.extend(rank)
        if (turn not in ('w', 'b') or cells.count('K') != 1 or cells.count('k') != 1
                or any(c in 'Pp' for c in cells[:8] + cells[56:])
                or not re.fullmatch(r'K?Q?k?q?|-', castling)
                or int(half) < 0 or int(full) < 1):
            raise ValueError('invalid FEN position')
        position = cls(tuple(cells), turn, castling.replace('-', ''),
                       None if ep == '-' else square(ep), int(half), int(full))
        if position.ep is not None and (position.ep // 8 != (5 if turn == 'w' else 2)
                                       or cells[position.ep] != '.'):
            raise ValueError('invalid en passant square')
        if position.in_check('b' if turn == 'w' else 'w'):
            raise ValueError('side that just moved remains in check')
        return position

    def fen(self):
        ranks = []
        for r in range(7, -1, -1):
            row, empty = '', 0
            for p in self.cells[r*8:r*8+8]:
                if p == '.':
                    empty += 1
                else:
                    row += (str(empty) if empty else '') + p
                    empty = 0
            ranks.append(row + (str(empty) if empty else ''))
        return f'{"/".join(ranks)} {self.turn} {self.castling or "-"} {name(self.ep) if self.ep is not None else "-"} {self.halfmove} {self.fullmove}'

    def attacked(self, target, by):
        tx, ty = target % 8, target // 8
        for src, p in enumerate(self.cells):
            if p == '.' or colour(p) != by:
                continue
            dx, dy = tx - src % 8, ty - src // 8
            kind = p.upper()
            if kind == 'P' and abs(dx) == 1 and dy == (1 if by == 'w' else -1):
                return True
            if kind == 'N' and (abs(dx), abs(dy)) in ((1, 2), (2, 1)):
                return True
            if kind == 'K' and max(abs(dx), abs(dy)) == 1:
                return True
            straight, diagonal = (dx == 0) != (dy == 0), abs(dx) == abs(dy) and dx != 0
            if (kind in 'RQ' and straight) or (kind in 'BQ' and diagonal):
                sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
                x, y = src % 8 + sx, src // 8 + sy
                while (x, y) != (tx, ty) and self.cells[x + 8*y] == '.':
                    x, y = x + sx, y + sy
                if (x, y) == (tx, ty):
                    return True
        return False

    def in_check(self, side=None):
        side = side or self.turn
        return self.attacked(self.cells.index('K' if side == 'w' else 'k'), 'b' if side == 'w' else 'w')

    def _pseudo(self):
        for src, piece in enumerate(self.cells):
            if piece == '.' or colour(piece) != self.turn:
                continue
            x, y, kind = src % 8, src // 8, piece.upper()
            targets = []
            if kind == 'P':
                step = 1 if self.turn == 'w' else -1
                if self.cells[src + 8*step] == '.':
                    targets.append(src + 8*step)
                    if y == (1 if step == 1 else 6) and self.cells[src + 16*step] == '.':
                        targets.append(src + 16*step)
                for dx in (-1, 1):
                    if 0 <= x+dx < 8:
                        dest = src + 8*step + dx
                        p = self.cells[dest]
                        if (p != '.' and colour(p) != self.turn and p.upper() != 'K'
                                or dest == self.ep and self.cells[dest - 8*step] == ('p' if step == 1 else 'P')):
                            targets.append(dest)
            else:
                directions = {'N': ((1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)),
                              'B': ((1,1),(-1,1),(1,-1),(-1,-1)),
                              'R': ((1,0),(-1,0),(0,1),(0,-1))}
                directions['Q'] = directions['K'] = directions['B'] + directions['R']
                for dx, dy in directions[kind]:
                    nx, ny = x + dx, y + dy
                    while 0 <= nx < 8 and 0 <= ny < 8:
                        dest = nx + 8*ny
                        p = self.cells[dest]
                        if p != '.' and (colour(p) == self.turn or p.upper() == 'K'):
                            break
                        targets.append(dest)
                        if p != '.' or kind in 'NK':
                            break
                        nx, ny = nx + dx, ny + dy
                home = 4 if self.turn == 'w' else 60
                if kind == 'K' and src == home and not self.in_check():
                    for right, rook, path, dest in (('K', home+3, (home+1, home+2), home+2),
                                                    ('Q', home-4, (home-1, home-2, home-3), home-2)):
                        right = right if self.turn == 'w' else right.lower()
                        enemy = 'b' if self.turn == 'w' else 'w'
                        if (right in self.castling and self.cells[rook] == ('R' if self.turn == 'w' else 'r')
                                and all(self.cells[p] == '.' for p in path)
                                and not any(self.attacked(p, enemy) for p in path[:2])):
                            targets.append(dest)
            for dest in targets:
                for promotion in ('qrbn' if kind == 'P' and dest // 8 in (0, 7) else ('',)):
                    yield name(src) + name(dest) + promotion

    def _push(self, move):
        src, dest = square(move[:2]), square(move[2:4])
        cells = list(self.cells)
        piece, captured = cells[src], cells[dest]
        cells[src], cells[dest] = '.', piece
        if piece.upper() == 'P' and dest == self.ep and captured == '.':
            cells[dest - (8 if self.turn == 'w' else -8)] = '.'
        if len(move) == 5:
            cells[dest] = move[4].upper() if self.turn == 'w' else move[4]
        rights = self.castling
        if piece.upper() == 'K':
            for c in ('KQ' if self.turn == 'w' else 'kq'):
                rights = rights.replace(c, '')
            if abs(dest - src) == 2:
                rook = src + 3 if dest > src else src - 4
                cells[(src+dest)//2], cells[rook] = cells[rook], '.'
        for sq, c in ((0, 'Q'), (7, 'K'), (56, 'q'), (63, 'k')):
            if sq in (src, dest):
                rights = rights.replace(c, '')
        return Position(tuple(cells), 'b' if self.turn == 'w' else 'w', rights,
                        (src+dest)//2 if piece.upper() == 'P' and abs(dest-src) == 16 else None,
                        0 if piece.upper() == 'P' or captured != '.' else self.halfmove+1,
                        self.fullmove + (self.turn == 'b'))

    def legal_moves(self):
        return tuple(m for m in self._pseudo() if not self._push(m).in_check(self.turn))

    def san(self, move, legal=None):
        legal = legal if legal is not None else self.legal_moves()
        if move not in legal:
            raise ValueError('illegal chess move')
        src, dest = square(move[:2]), square(move[2:4])
        kind = self.cells[src].upper()
        if kind == 'K' and abs(dest-src) == 2:
            text = 'O-O' if dest > src else 'O-O-O'
        else:
            capture = self.cells[dest] != '.' or kind == 'P' and src % 8 != dest % 8
            prefix = '' if kind == 'P' else kind
            others = [square(m[:2]) for m in legal if m != move and m[2:4] == move[2:4]
                      and self.cells[square(m[:2])].upper() == kind and m[:2] != move[:2]]
            if kind == 'P' and capture:
                prefix = move[0]
            elif others:
                prefix += (move[0] if all(p % 8 != src % 8 for p in others) else
                           move[1] if all(p // 8 != src // 8 for p in others) else move[:2])
            text = prefix + ('x' if capture else '') + move[2:4]
            if len(move) == 5:
                text += '=' + move[4].upper()
        after = self._push(move)
        if after.in_check():
            text += '+' if after.legal_moves() else '#'
        return text

    def parse(self, text):
        legal = self.legal_moves()
        if text in legal:
            return text
        moves = [m for m in legal if self.san(m, legal).rstrip('+#') == text.replace('0', 'O').rstrip('+#')]
        if len(moves) != 1:
            raise ValueError('illegal or ambiguous chess move')
        return moves[0]

    def push(self, text):
        return self._push(self.parse(text))

    def result(self):
        if not self.legal_moves():
            return ('0-1' if self.turn == 'w' else '1-0') if self.in_check() else '1/2-1/2'
        material = [(i, p.upper()) for i, p in enumerate(self.cells) if p not in '.Kk']
        if not material or len(material) == 1 and material[0][1] in 'BN':
            return '1/2-1/2'
        if material and all(p == 'B' for _, p in material) and len({(i % 8 + i // 8) % 2 for i, _ in material}) == 1:
            return '1/2-1/2'
        if self.halfmove >= 150:
            return '1/2-1/2'
        return '*'

    def board(self):
        return '\n'.join(f'{r+1} ' + ' '.join(self.cells[r*8:r*8+8]) for r in range(7, -1, -1)) + '\n  a b c d e f g h'

    def repetition_key(self):
        ep = self.ep if any(self.cells[square(m[:2])].upper() == 'P'
                           and square(m[2:4]) == self.ep for m in self.legal_moves()) else None
        return self.cells, self.turn, self.castling, ep


class Game:
    def __init__(self, white, black, *, ident=None, initial=START):
        if any(not p or any(c in p for c in '\r\n') for p in (white, black)):
            raise ValueError('players require single-line names')
        self.id = ident or str(uuid4())
        if not re.fullmatch('[A-Za-z0-9_-]+', self.id):
            raise ValueError('invalid game ID')
        self.white, self.black, self.initial = white, black, initial
        self.position = Position.from_fen(initial)
        self.moves = []
        self.result = self.position.result()
        self._positions = [self.position.repetition_key()]

    def move(self, text, *, expected_ply, delivery='local'):
        if delivery not in ('local', 'received', 'pending'):
            raise ValueError('invalid move admission state')
        if expected_ply != len(self.moves) or any(m['delivery'] == 'unknown' for m in self.moves):
            raise ValueError('game requires reconciliation; move not replayed')
        if self.result != '*':
            raise ValueError('game has ended')
        move = self.position.parse(text)
        san = self.position.san(move)
        self.position = self.position._push(move)
        self.moves.append(dict(uci=move, san=san, delivery=delivery))
        self.result = self.position.result()
        self._positions.append(self.position.repetition_key())
        if self.result == '*' and self._positions.count(self._positions[-1]) >= 5:
            self.result = '1/2-1/2'
        return san

    def can_claim_draw(self):
        return self.result == '*' and (self.position.halfmove >= 100
                                       or self._positions.count(self._positions[-1]) >= 3)

    def claim_draw(self):
        if not self.can_claim_draw():
            raise ValueError('position does not permit a draw claim')
        self.result = '1/2-1/2'

    def resign(self, side):
        if self.result != '*' or side not in ('white', 'black'):
            raise ValueError('resignation requires an ongoing game and a colour')
        self.result = '0-1' if side == 'white' else '1-0'

    def delivery(self, ply, state):
        if state not in ('unknown', 'acknowledged') or not 1 <= ply <= len(self.moves):
            raise ValueError('invalid delivery outcome')
        record = self.moves[ply-1]
        if record['delivery'] not in ('pending', 'unknown'):
            raise ValueError('move has no pending delivery')
        if record['delivery'] == 'unknown':
            raise ValueError('uncertain delivery requires history reconciliation')
        record['delivery'] = state

    def reconcile(self, moves):
        if list(moves) != [m['uci'] for m in self.moves]:
            raise ValueError('peer history differs; reconciliation unresolved')
        for m in self.moves:
            if m['delivery'] in ('unknown', 'pending'):
                m['delivery'] = 'acknowledged'

    def undo(self):
        """Take back the last half-move, and a result with it."""
        if not self.moves:
            raise ValueError('there is no move to take back')
        kept = self.moves[:-1]
        self.__init__(self.white, self.black, ident=self.id, initial=self.initial)
        for move in kept:
            self.move(move['uci'], expected_ply=len(self.moves))
        self.moves = kept

    def before(self, ply):
        """The position before half-move `ply`, counted from 1."""
        position = Position.from_fen(self.initial)
        for move in self.moves[:ply - 1]:
            position = position._push(move['uci'])
        return position

    def pgn(self):
        escape = lambda text: text.replace('\\', '\\\\').replace('"', '\\"')
        headers = [('Event', 'Correspondence'), ('Site', '?'), ('Date', '????.??.??'), ('Round', '?'),
                   ('White', self.white), ('Black', self.black), ('Result', self.result)]
        if self.initial != START:
            headers += [('SetUp', '1'), ('FEN', self.initial)]
        words, pos = [], Position.from_fen(self.initial)
        for n, move in enumerate(self.moves):
            if pos.turn == 'w' or n == 0:
                words.append(f'{pos.fullmove}.' + ('..' if pos.turn == 'b' else ''))
            words.append(move['san'])
            pos = pos._push(move['uci'])
        return '\n'.join(f'[{key} "{escape(value)}"]' for key, value in headers) + '\n\n' + ' '.join(words + [self.result]) + '\n'

    @classmethod
    def from_pgn(cls, text):
        headers = {}
        for key, value in re.findall(r'^\[(\w+) "((?:\\.|[^"\\])*)"\]$', text, re.M):
            headers[key] = re.sub(r'\\(.)', r'\1', value)
        game = cls(headers.get('White', '?'), headers.get('Black', '?'), initial=headers.get('FEN', START))
        body = re.sub(r'^\[.*\]$', '', text, flags=re.M)
        body = re.sub(r'\{[^}]*\}|;[^\n]*', '', body)
        body = re.sub(r'\d+\.(?:\.\.)?', '', body)
        result = None
        for token in body.split():
            if token.startswith('$'):
                continue
            if result is not None:
                raise ValueError('PGN continues after its result')
            if token in RESULTS:
                result = token
                continue
            game.move(token.rstrip('!?'), expected_ply=len(game.moves))
        if result is None:
            raise ValueError('PGN requires a result')
        if headers.get('Result', result) != result:
            raise ValueError('PGN result mismatch')
        if game.result != '*' and game.result != result:
            raise ValueError('PGN result contradicts board')
        game.result = result
        return game


class Games:
    def __init__(self, root):
        self.root = Path(root)

    def save(self, game):
        data = dict(version=1, id=game.id, white=game.white, black=game.black, initial=game.initial,
                    moves=game.moves, result=game.result, fen=game.position.fen(), pgn=game.pgn())
        atomic_json(self.root / (game.id + '.json'), data)
        self.export(game)

    def export(self, game):
        import os
        import tempfile
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.root, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(game.pgn())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.root / (game.id + '.pgn'))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(self, ident):
        if not re.fullmatch('[A-Za-z0-9_-]+', ident):
            raise ValueError('invalid game ID')
        data = json.loads((self.root / (ident + '.json')).read_text())
        if data['version'] != 1 or data['id'] != ident or data['result'] not in RESULTS:
            raise ValueError('invalid saved game')
        game = Game(data['white'], data['black'], ident=ident, initial=data['initial'])
        for row in data['moves']:
            san = game.move(row['uci'], expected_ply=len(game.moves))
            if san != row['san'] or row['delivery'] not in ('local', 'received', 'pending', 'unknown', 'acknowledged'):
                raise ValueError('invalid saved move')
        for move, saved in zip(game.moves, data['moves']):
            move['delivery'] = saved['delivery']
        if game.result != '*' and game.result != data['result']:
            raise ValueError('saved result contradicts board')
        game.result = data['result']
        if game.position.fen() != data['fen'] or game.pgn() != data['pgn']:
            raise ValueError('saved position/history mismatch')
        return game
