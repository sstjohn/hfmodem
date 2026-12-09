# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""An answering station and a keyboard caller, two `qso.Session`s on rendered audio."""
from __future__ import annotations

import pytest

from hfmodem.lanner.answer import ID_LEAD_S, LINE_BYTES, TURNAROUND_S, Answer
from hfmodem.lanner.qso import FS
from hfmodem.lanner.rtty import FrameEvent
from hfmodem.tests.lanner.air import Air, retire, station

READ = ''.join(f'LINE {n:02} OF AN UNPAGED READ, ALL OF IT ONE OVER\n' for n in range(44))


class Pair:
    def __init__(self, root, **options):
        self.air = Air(seed=7)
        self.board = station(self.air, 'N0BBS', root / 'board')
        self.caller = station(self.air, 'K1ABC', root / 'caller')
        self.answer = Answer(self.board, **options)
        self.events = []
        self.rx = ''
        self.keyed_at = None

    def step(self):
        self.air.step()
        self.board.step()
        self.caller.step()
        self.answer.step()
        if self.answer.keyed and self.keyed_at is None:
            self.keyed_at = self.air.now
        self.events += self.answer.events()
        while self.caller.pieces:
            kind, text, _ = self.caller.pieces.popleft()
            if kind == 'rx':
                self.rx += text

    def run(self, seconds, until=lambda: False):
        end = self.air.now + seconds
        while self.air.now < end:
            self.step()
            if until():
                return True
        return False

    def say(self, text, *, burst=None):
        assert self.run(60, lambda: not self.answer.keyed)
        for ch in f'\n{text}\n':
            assert self.caller.type(ch)
        self.caller.turn_over()
        if burst is not None:
            self.run(burst)
            self.air.burst(self.board.audio, .25)
        assert self.run(60, lambda: self.caller.state == 'rx')

    def take(self, kind, seconds=10):
        assert self.run(seconds, lambda: any(event[0] == kind for event in self.events)), self.events
        event = next(event for event in self.events if event[0] == kind)
        self.events.remove(event)
        return event[1]

    def admitted(self):
        self.say('N0BBS DE K1ABC K')
        peer = self.take('call')
        self.answer.admit(peer)
        return peer

    def heard(self, text, seconds=30):
        assert self.run(seconds, lambda: text in self.rx), self.rx
        assert self.run(10, lambda: not self.answer.keyed)


@pytest.fixture
def pair(tmp_path):
    made = []

    def make(**options):
        made.append(Pair(tmp_path, **options))
        return made[-1]
    yield make
    for p in made:
        retire(p.board)
        retire(p.caller)


def test_only_a_call_addressed_to_the_board_opens_a_contact_and_the_greeting_identifies(pair):
    p = pair()
    for text in ('CQ CQ DE K1ABC K', 'QRZ DE K1ABC K', 'W9SSJ DE K1ABC K', 'N0BBS DE K1ABC'):
        p.say(text)
    p.run(4)
    assert p.events == [] and p.answer.peer is None and not p.answer.keyed
    assert p.admitted() == 'K1ABC'
    p.answer.over()
    p.heard('K1ABC DE N0BBS\nK\n')
    assert [row['kind'] for row in p.answer.ids] == ['greeting']


def test_turns_alternate_on_k_and_k_alone_is_enter(pair):
    p = pair()
    p.admitted()
    p.answer.send('MAIN: D DOORS\n')
    p.answer.over()
    p.heard('MAIN: D DOORS\nK\n')
    p.say('OPEN MAILBOX K')
    assert p.take('over') == [('OPEN MAILBOX', False)]
    assert p.answer.ours
    p.answer.over()
    p.heard('MAIN: D DOORS\nK\nK\n')
    p.say('N0BBS DE K1ABC\nLOOK\nK')
    assert p.take('over') == [('LOOK', False)]
    p.answer.over()
    p.say('K')
    assert p.take('over') == []


def test_the_board_keys_only_once_the_callers_carrier_has_gone(pair):
    p = pair()
    p.say('N0BBS DE K1ABC K')
    p.answer.admit(p.take('call'))
    unkeyed = p.caller.audio.keyed[-1][1] / 48000
    p.run(5, lambda: p.answer.keyed)
    assert p.keyed_at >= unkeyed + TURNAROUND_S - .5


def test_a_damaged_line_says_so_and_a_lost_marker_ends_the_over_damaged(pair):
    p = pair()
    p.admitted()
    p.answer.over()
    p.say('OPEN THE SMALL MAILBOX NOW K', burst=1.2)
    lines = p.take('over')
    assert any(damaged for _, damaged in lines) and ('OPEN THE SMALL MAILBOX NOW', False) not in lines
    p.answer.over()
    p.say('LOOK')
    assert p.take('over', 10) == [('LOOK', True)]


def test_the_id_rides_an_over_once_it_comes_due_and_every_contact_closes_with_one(pair):
    p = pair(id_interval_s=60, timeout_s=40)
    p.admitted()
    p.answer.over()
    p.heard('K1ABC DE N0BBS\nK\n')
    p.say('LOOK K')
    p.take('over')
    p.answer.over()
    p.heard('K1ABC DE N0BBS\nK\nK\n')
    p.run(15)
    p.say('LOOK K')
    p.take('over')
    p.answer.over()
    p.heard('\nDE N0BBS K\n')
    p.say('73 SK')
    assert p.take('end') == 'caller signed off'
    p.answer.end('caller signed off')
    p.heard('K1ABC DE N0BBS SK\n')
    p.run(1)
    assert p.answer.peer is None
    assert [row['kind'] for row in p.answer.ids] == ['greeting', 'periodic', 'closing']


def test_a_silent_caller_ends_the_contact_with_the_closing_id(pair):
    p = pair(id_interval_s=60, timeout_s=20)
    p.admitted()
    p.answer.over()
    p.heard('K1ABC DE N0BBS\nK\n')
    start = p.air.now
    assert p.take('end', 40) == 'caller silent'
    assert p.air.now - start >= 20
    p.answer.end('caller silent')
    p.heard('K1ABC DE N0BBS SK\n')


def test_a_transmission_the_interval_would_leave_unidentified_gets_its_own_id(pair):
    p = pair(id_interval_s=40, timeout_s=25)
    p.admitted()
    p.answer.over()
    p.heard('K1ABC DE N0BBS\nK\n')
    p.say('LOOK K')
    p.take('over')
    p.answer.send('A PAGE, THEN THE BOARD WAITS ON ITS DOOR\n')
    assert p.run(20, lambda: p.answer.sent)
    p.answer.pause()
    assert p.run(50, lambda: [row['kind'] for row in p.answer.ids][-1:] == ['interval'])
    p.heard('\nDE N0BBS\n')
    assert p.answer.ours and p.events == []


def test_a_long_over_carries_the_id_inside_the_interval(pair):
    p = pair(id_interval_s=60, timeout_s=40)
    p.admitted()
    p.answer.send(READ)
    assert p.run(70, lambda: len(p.answer.ids) == 2)
    greeting, interval = p.answer.ids
    assert interval['kind'] == 'interval' and interval['t'] - greeting['t'] <= 60
    assert p.answer.keyed and len(p.board.unsent) > len(READ) / 2


def test_a_2kb_read_keyed_539_s_after_the_last_id_opens_with_one(pair):
    p = pair()
    p.admitted()
    p.answer.over()
    p.heard('K1ABC DE N0BBS\nK\n')
    p.say('READ 1 K')
    p.take('over')
    assert len(READ) >= 2048
    p.board.id_at = p.board.audio.samples - round(539 * FS)
    last = p.board.id_at / FS
    p.answer.send(READ)
    assert p.run(15, lambda: p.answer.ids[-1]['kind'] == 'interval')
    assert p.answer.ids[-1]['t'] - last <= p.answer.id_interval_s + ID_LEAD_S
    assert p.answer.keyed and len(p.board.unsent) > len(READ) - 40


def test_a_line_past_the_command_cap_is_dropped_whole_and_an_over_keeps_four(pair):
    p = pair()
    p.admitted()
    p.answer.over()
    p.heard('K1ABC DE N0BBS\nK\n')

    def hear(text, shift_known=True):
        for ch in text:
            p.board.hear(FrameEvent(0, 0, ch, True, shift_known))
        p.answer.step()
        return p.answer.events()

    long = 'OPEN ' + 'X' * LINE_BYTES
    assert hear(f'\nLOOK\n{long} K\n') == [('over', [('LOOK', False)])]
    p.answer.over()
    assert p.run(10, lambda: p.answer.sent and not p.answer.keyed)
    assert hear('\nLOOK\n') == []
    assert hear(long, shift_known=False) == []
    assert hear(' K\n') == [('over', [('LOOK', False)])]
    p.answer.over()
    assert p.run(10, lambda: p.answer.sent and not p.answer.keyed)
    line = 'Y' * (LINE_BYTES - 1)
    assert hear(f'\n{line}\n' * 5 + 'K\n') == [('over', [(line, False)] * 4)]
    p.answer.over()
    assert p.run(10, lambda: p.answer.sent and not p.answer.keyed)
    assert hear(f'\n{long} SK\n') == [('end', 'caller signed off')]


def test_cancel_drops_ptt_at_once_and_ends_the_contact(pair):
    p = pair()
    p.admitted()
    p.answer.send('A PAGE THAT WILL NOT FINISH ' * 4)
    assert p.run(15, lambda: 'A PAGE' in p.rx)
    p.answer.cancel()
    assert not p.answer.keyed and p.answer.peer is None and not p.board.unsent
    assert not p.board.keyer.up
    assert [row['kind'] for row in p.answer.ids] == ['greeting']


def test_an_answering_station_needs_a_call_and_a_timeout_inside_the_id_lead(tmp_path):
    air = Air()
    nameless = station(air, '', tmp_path / 'x')
    board = station(air, 'N0BBS', tmp_path / 'y')
    try:
        with pytest.raises(ValueError):
            Answer(nameless)
        with pytest.raises(ValueError):
            Answer(board, id_interval_s=300, timeout_s=300 - ID_LEAD_S)
    finally:
        retire(nameless)
        retire(board)
