# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local chess commands shared by line and structured chat presentations."""
from .chess_game import Game, Games


HELP = '/chess new WHITE BLACK | list | board GAME | pgn GAME | move GAME SAN-or-UCI | draw GAME | resign GAME white-or-black'


def command(root, text):
    words = text.split()
    games = Games(root)
    if words == ['list']:
        return '\n'.join(path.stem for path in sorted(games.root.glob('*.json'))) or 'No saved chess games'
    if len(words) == 3 and words[0] == 'new':
        game = Game(words[1], words[2])
        games.save(game)
        return f'Offline chess game {game.id}: White {game.white}, Black {game.black}'
    if len(words) in (2, 3) and words[0] in ('board', 'pgn', 'move', 'draw', 'resign'):
        game = games.load(words[1])
        if words[0] == 'board' and len(words) == 2:
            return game.position.board()
        if words[0] == 'pgn' and len(words) == 2:
            return game.pgn()
        if words[0] == 'move' and len(words) == 3:
            san = game.move(words[2], expected_ply=len(game.moves))
            games.save(game)
            return f'{game.id}: {san}; {game.result} (saved locally)'
        if words[0] == 'draw' and len(words) == 2:
            game.claim_draw()
        elif words[0] == 'resign' and len(words) == 3:
            game.resign(words[2])
        else:
            raise ValueError(HELP)
        games.save(game)
        return f'{game.id}: {game.result} (saved locally)'
    raise ValueError(HELP)
