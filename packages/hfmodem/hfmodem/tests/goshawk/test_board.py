# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Take each chat frame across a two-way fading path to the board's game fixture."""
import pytest

from hfmodem.contact.wire_profile import Data2gWireProfile
from hfmodem.tests.bbs.test_multimode_chat import board as board
from hfmodem.tests.bbs.test_vchat_entrance import drive, drive_writer
from .test_session import pair, send


@pytest.mark.parametrize('board', [Data2gWireProfile()], indirect=True)
def test_game_over_data2g(board):
    chat, core, games = board
    chat.flow.dial += 2500
    a,b,events = pair(0)
    send(a,b)
    send(b,a)
    chat.hear('CONNECTED W9SSJ K1ABC 500')
    drive_writer(chat)
    profile = chat.flow.wire_profile

    def move(sender, receiver, payload, log):
        log.clear()
        sender.write(payload, max(a.last_rx,b.last_rx))
        for _ in range(20):
            send(a,b)
            send(b,a)
            if not sender.waiting:
                break
        assert not sender.waiting
        return b''.join(e[1] for e in log if e[0] == 'data_received')

    for command, expected in [('BBS',b'Mode Board'), ('PLAY zork',b'A room.'), ('look',b'You moved.')]:
        incoming = move(a,b,profile.frame(command),events[1])
        before = len(chat.host.data.sent)
        chat.host.data.incoming.append(incoming)
        chat.tick()
        drive(chat,core,until=('lobby',) if command == 'BBS' else ('playing',))
        text = move(b,a,b''.join(chat.host.data.sent[before:]),events[0])
        assert any(expected in line for line in profile.parser().feed(text))
    assert games[0].submissions == [('look','default')]
