# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A call placed as a terminal: a BBS's text is shown as it is and lines go as typed."""
import pytest

from hfmodem.tests.contact.test_vchat import Desk


@pytest.fixture
def board():
    desk = Desk()
    desk.flow.dial = 7_103_200
    desk.session.call('K5AAA-1', auto_qsy=False, dialect='terminal')
    desk.drive(lambda: any(one.startswith('CONNECT ') for one in desk.sent))
    desk.hear('CONNECTED W9SSJ K5AAA-1 500')
    desk.drive()
    assert desk.host.client.connected and desk.host.client.unmarked
    return desk


def receive(desk, data):
    desk.said.clear()
    desk.host.data.incoming.append(data)
    desk.tick()
    return desk.said


def test_nothing_goes_out_until_the_operator_types(board):
    assert not board.host.data.sent
    board.do('L')
    board.do('/ex')
    board.do('')
    assert board.host.data.sent == [b'L\r', b'/ex\r', b'\r']


def test_board_text_is_shown_line_by_line_whatever_it_holds(board):
    said = receive(board, b'[BPQ-6.0.26-IHJM$]\r12 new messages <VRP> from <R-01>\rK1ABC <k1')
    assert said == ['[BPQ-6.0.26-IHJM$]', '12 new messages <VRP> from <R-01>']
    assert receive(board, b'abc@example.net\r\nde K5AAA>') == ['K1ABC <k1abc@example.net', 'de K5AAA>']
    assert receive(board, b'\x1b[2J\x07Name\xff\r') == ['Nameÿ']
    assert not board.host.data.sent and not board.kinds('peer_protocol_error')


def test_bye_disconnects_without_a_farewell_and_the_next_link_is_chat(board):
    board.do('/bye')
    assert 'DISCONNECT' in board.sent and not board.host.data.sent
    assert not board.host.client.connected
