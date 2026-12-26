# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Chess on the station page: the games `/chess` keeps, on a board. A move in a game with a station goes
through the chat, as a `/chess move` line; everything else is done here."""
from __future__ import annotations

import threading
from urllib.parse import parse_qs, urlsplit

from consolelib import operator
from hfmodem.contact import chess_service
from hfmodem.contact.game_store import Changed

PREFIX = '/chess'
#: A PGN file of one long game, with comments.
MOST = 200_000


class WebChess:
    def __init__(self, service):
        self.service = service
        self._lock = threading.Lock()

    @staticmethod
    def table():
        return chess_service.Table(operator.mode_root('vara-chat') / 'vmail' / 'chess')

    def handle(self, request):
        url = urlsplit(request.path)
        path, asked = url.path.removeprefix(PREFIX), parse_qs(url.query)
        if not self.service.web.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        try:
            if request.command == 'GET':
                return self._get(request, path, asked.get('id', [''])[0])
            if request.command != 'POST' or path not in self.POSTS:
                return request.reply(404, {'error': 'not found'})
            if (sent := self.service.web.body(request, MOST)) is None:
                return
            with self._lock:
                table = self.table()
                answer = table.view(self.POSTS[path](self, table, sent).id)
            request.reply(200, answer)
        except Changed as error:
            request.reply(409, {'error': str(error)})
        except FileNotFoundError:
            request.reply(404, {'error': 'There is no such game now.'})
        except (KeyError, TypeError):
            request.reply(400, {'error': 'the request does not fit'})

    def _get(self, request, path, ident):
        with self._lock:
            table = self.table()
            if path == '/games':
                answer = {'games': table.rows()}
            elif path == '/game':
                answer = table.view(ident)
            elif path == '/pgn':
                answer = {'pgn': table.games.load(ident).pgn()}
            else:
                return request.reply(404, {'error': 'not found'})
        request.reply(200, answer)

    POSTS = {
        '/new': lambda self, table, sent: table.new(_text(sent['white']).strip() or 'White',
                                                    _text(sent['black']).strip() or 'Black'),
        '/load': lambda self, table, sent: table.load(_text(sent['pgn'])),
        '/move': lambda self, table, sent: table.move(sent['id'], _text(sent['move']), sent['ply']),
        '/undo': lambda self, table, sent: table.undo(sent['id'], sent['ply']),
        '/claim': lambda self, table, sent: table.draw(sent['id']),
        '/agree': lambda self, table, sent: table.agree(sent['id']),
        '/resign': lambda self, table, sent: table.resign(sent['id'], sent['side']),
        '/settle': lambda self, table, sent: table.settle(sent['id']),
    }


def _text(value):
    if not isinstance(value, str):
        raise ValueError('expected text')
    return value
