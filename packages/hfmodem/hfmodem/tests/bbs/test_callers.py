# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.games.base import GameEvent
from hfmodem.bbs.messages import OperatorMessages
from hfmodem.bbs.service import Service
from hfmodem.tests.bbs.test_core import Game, drain, settle


class Checkpoint(Game):
    capabilities = Game.capabilities | {'checkpoint'}

    def checkpoint(self):
        self.events.append(GameEvent('saved'))
        self.saved = True
        return True


def test_one_ledger_separate_saves_and_a_single_lord_world(tmp_path):
    with Service(BBSConfig(state_root=tmp_path), games={'zork': Checkpoint, 'lord': Game}) as board:
        def visit(entrance, peer):
            core = board.caller(entrance)
            sid = core.open(peer)
            drain(core, sid)

            def send(text):
                core.input(sid, str(len(core.session.input_ids)), text)
                return drain(core, sid)

            return core, send

        a, radio = visit('40m', 'W1ABC-1')
        b, ssh = visit('SSH', 'W1ABC')
        c, second = visit('80m', 'K2XYZ')
        assert a.session.player.id == b.session.player.id
        assert a.quota is b.quota is c.quota
        assert 'room' in radio('play zork')
        game = a.session.adapter
        assert 'already' in ssh('play lord')
        assert 'room' in second('play zork')
        assert game.directory != c.session.adapter.directory
        board.drop(a)
        board.reap()
        assert game.saved and game.closed
        settle(a)
        board.reap()
        assert 'room' in ssh('play lord')
        second('bbs menu')
        assert 'W1ABC is playing LORD' in second('play lord')
        assert 'Doors today' in second('time')
        board.drop(b)
        board.reap()
        assert 'room' in second('play lord')
    assert not board.callers
    assert not a.quota._active


def test_shared_messages_keep_the_entrance(tmp_path):
    with Service(BBSConfig(state_root=tmp_path), games={}) as board:
        for entrance, call in [('SSH', 'W1ABC'), ('20m', 'K2XYZ')]:
            core = board.caller(entrance)
            sid = core.open(call)
            drain(core, sid)
            for i, text in enumerate(('area general', 'post Hi', 'From here', '.send')):
                core.input(sid, str(i), text)
                output = drain(core, sid)
                if not i and entrance == '20m':
                    assert 'W1ABC [SSH]' in output
            assert 'Posted' in output
        messages = OperatorMessages(board.store)
        assert messages.get(1).entrance == 'SSH'
        assert messages.get(2).byline == 'K2XYZ [20m]'
