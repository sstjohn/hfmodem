# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.contact.wire_profile import MercuryWireProfile
from hfmodem.tests.bbs import test_multimode_chat as shared

board = shared.board


@pytest.mark.parametrize("board", [MercuryWireProfile()], indirect=True)
def test_mercury_bbs(board):
    shared.test_bbs_menu_game_and_turn_round_trip_off_calling_frequency(board, False)



@pytest.mark.parametrize("board", [MercuryWireProfile()], indirect=True)
def test_board_through_two_stations(board):
    from .test_station import Station

    chat, core, games = board
    caller, answer = Station("W9SSJ"), Station("K1ABC")
    caller.modem.connect("W9SSJ", "K1ABC")
    caller.send_to(answer)
    answer.send_to(caller)
    chat.flow.dial += 2500
    chat.hear("CONNECTED W9SSJ K1ABC 500")
    shared.drive_writer(chat)

    def exchange(src, dst, payload):
        src.modem.transmit(payload)
        for _ in range(16):
            if caller.runtime.state.when < answer.runtime.state.when:
                caller.send_to(answer)
            else:
                answer.send_to(caller)
            if not src.runtime.state.pending:
                assert dst.host.data == payload
                dst.host.data.clear()
                return
        pytest.fail("Mercury delivery timed out")

    profile = chat.flow.wire_profile
    for command, expected in (("BBS", b"Mode Board"), ("PLAY zork", b"A room."), ("look", b"You moved.")):
        raw = profile.frame(command)
        exchange(caller, answer, raw)
        start = len(chat.host.data.sent)
        chat.host.data.incoming.append(raw)
        chat.tick()
        shared.drive(chat, core, until=("lobby",) if command == "BBS" else ("playing",))
        reply = b"".join(chat.host.data.sent[start:])
        exchange(answer, caller, reply)
        assert expected in reply
    assert games[0].submissions == [("look", "default")]
    caller.modem.stop()
    answer.modem.stop()
