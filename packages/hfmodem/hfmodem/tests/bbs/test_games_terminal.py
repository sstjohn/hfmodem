# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import unittest

import pytest

from hfmodem.bbs.games.terminal import Screen, Projection
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.presentation import pages


def test_split_utf8_and_csi():
    screen = Screen()
    for byte in 'é界\x1b[2;3HZ'.encode():
        screen.feed(bytes([byte]))
    assert screen.flush().splitlines() == ['é界', '  Z']
    assert screen.flush() == ''


@pytest.mark.parametrize('count', [80, 81, 87])
def test_wrap_and_crlf(count):
    screen = Screen()
    screen.feed('x' * count + '\r\nend')
    assert screen.flush().splitlines() == ['x' * 80, *(['x' * (count - 80)] if count > 80 else []), 'end']


def test_cursor_erase_home_and_backspace():
    screen = Screen()
    screen.feed('abcdef\x1b[255DX\x1b[2C!\x1b[K')
    assert screen.flush() == 'Xbc!\n'
    screen.feed('\x1b[Hfirst\x1b[2;1Hsecond')
    assert screen.flush() == 'first\nsecond\n'
    screen.feed('\x1b[1;3H\x1b[1K')
    assert screen.flush() == '   st\n'
    screen.feed('\x1b[2J')
    assert screen.row == 0 and screen.column == 2
    screen.feed('\x1b[HAB\b \bC')
    assert screen.flush() == 'AC\n\n'
    screen.feed('\x1b[999;999fZ')
    assert screen.row == 23 and screen.column == 79
    assert 'Z' in screen.flush()


def test_clear_flushes_undelivered_rows_and_scroll_order():
    screen = Screen()
    screen.feed('before\x1b[2J\x1b[Hafter')
    assert screen.flush() == 'before\nafter\n'
    screen = Screen()
    screen.feed(''.join(f'{n}\r\n' for n in range(30)))
    assert screen.flush().splitlines() == list(map(str, range(30)))


def test_wide_combining_and_pending_wrap():
    screen = Screen()
    screen.feed('x' * 78 + '界\u0301Z')
    assert screen.flush().splitlines() == ['x' * 78 + '界\u0301', 'Z']
    screen.feed('\x1b[H' + 'y' * 80 + '\r!')
    assert screen.flush().splitlines()[0] == '!' + 'y' * 79


@pytest.mark.parametrize('bad', ['\x1b]secret\x07', '\x1b[6n', '\x1b[?25l', '\x01', '\x1b[' + '9' * 100])
def test_unsupported_controls_fail_closed(bad):
    with pytest.raises(ValueError):
        Screen().feed(bad)


def test_retention_cap_includes_scroll_and_cells():
    with pytest.raises(ValueError):
        Screen().feed(('x' * 80 + '\r\n') * 500)


@pytest.mark.parametrize('utf8', [False, True])
def test_box_projection_keeps_blackjack_ranks_and_hidden_card(utf8):
    projection = Projection(utf8=utf8)
    projection.feed('┌─────┐\r\n│A♠   │\r\n│K♥ 10│\r\n└─────┘\r\nDealer: ?')
    text = projection.flush()
    assert 'A' in text and 'K' in text and '10' in text and 'Dealer: ?' in text
    assert '┌' not in text and '\x1b' not in text
    if not utf8:
        text.encode('ascii', 'strict')


def test_only_tracked_echo_is_removed_and_menu_redraw():
    projection = Projection()
    projection.feed('Name: ')
    assert 'Name:' in projection.flush()
    projection.submitted('abc')
    projection.feed('abx\b \bc\r\nabc won')
    assert projection.flush() == 'abc won\n'
    menu = '[A] Choice\r\n[B] Test\r\nInput token: '
    projection.feed('\x1b[2J\x1b[H' + menu)
    assert 'Choice' in projection.flush()
    projection.feed('\x1b[2J\x1b[H' + menu)
    assert 'Choice' not in projection.flush()
    projection.submitted('?')
    projection.feed('\x1b[2J\x1b[H' + menu)
    assert 'Choice' in projection.flush()


@pytest.mark.parametrize('ceiling,width,height', [(256,20,8),(512,72,12),(1024,80,20)])
@pytest.mark.parametrize('utf8', [False, True])
def test_final_wire_budget_through_paginator(ceiling,width,height,utf8):
    projection = Projection(utf8=utf8)
    projection.feed(('é界 card A K 10\r\n' * 30))
    text = projection.flush()
    presentation = Presentation(width=width,height=height,page_bytes=(ceiling-2)//2)
    chunks = pages(text, presentation, continuation='\n[BBS MORE | R | Q]')
    assert len(chunks) > 1
    for chunk in chunks:
        wire = (chunk + '\n').replace('\n','\r\n').encode('utf-8' if utf8 else 'ascii')
        assert len(wire) <= ceiling


def test_tracked_echo_across_wrap_and_short_editor_limit():
    projection = Projection()
    projection.feed('Name: ')
    projection.flush()
    projection.submitted('x'*100)
    projection.feed('x'*100+'\r\nresult')
    assert projection.flush()=='result\n'
    projection.feed('\r\nAmount: ')
    projection.flush()
    projection.submitted('123456')
    projection.feed('123\r\nnext')
    assert projection.flush()=='next\n'


class ScreenEraseTests(unittest.TestCase):
    def test_ed_and_ed1_emit_erased_rows_on_next_flush(self):
        for sequence, expected in (('\x1b[J', 'abc'), ('\x1b[1J', '    ef')):
            with self.subTest(sequence=sequence):
                screen = Screen()
                screen.feed('abcdef')
                self.assertEqual(screen.flush(), 'abcdef\n')
                screen.feed('\x1b[1;4H'+sequence)
                self.assertEqual(screen.changed_rows(), [(0, expected)])
                self.assertEqual(screen.changed_rows(), [])

    def test_ed_followed_by_same_text_emits_redraw(self):
        screen = Screen()
        screen.feed('abcdef')
        screen.flush()
        screen.feed('\x1b[2J\x1b[Habcdef')
        self.assertEqual(screen.changed_rows(), [(0, 'abcdef')])

    def test_ed_emits_fully_erased_rows_too(self):
        screen = Screen()
        screen.feed('abcdef\r\nsecond')
        screen.flush()
        screen.feed('\x1b[1;4H\x1b[J')
        self.assertEqual(screen.changed_rows(), [(0, 'abc'), (1, '')])
