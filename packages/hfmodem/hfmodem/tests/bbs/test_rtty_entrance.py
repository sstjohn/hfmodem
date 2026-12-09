# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The RTTY entrance on the station BBS owner, reached by a keyboard caller over
rendered RTTY audio."""
import threading

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.frontends.rtty import RttyEntrance
from hfmodem.bbs.frontends.stream import StreamPump
from hfmodem.bbs.service import Service
from hfmodem.lanner.answer import Answer
from hfmodem.station.bbs import StationBBS
from hfmodem.tests.lanner.air import Air, retire, station


class Rig:
    def __init__(self, root, **options):
        self.air = Air(seed=3)
        self.board = station(self.air, 'N0BBS', root / 'board')
        self.caller = station(self.air, 'K1ABC', root / 'caller')
        self.answer = Answer(self.board, **options)
        self.services = []

        def opener():
            self.services.append(Service(BBSConfig(state_root=root / 'state', title='414 BBS'), games={}))
            return self.services[-1]
        self.owner = StationBBS(opener=opener)
        self.events = []
        self.entrance = RttyEntrance(self.owner, self.answer, observe=self.events.append)
        self.rx = ''

    @property
    def core(self):
        return self.services[-1].core

    def step(self):
        self.air.step()
        self.board.step()
        self.caller.step()
        while self.caller.pieces:
            kind, text, _ = self.caller.pieces.popleft()
            if kind == 'rx':
                self.rx += text

    def run(self, seconds, until):
        end = self.air.now + seconds
        while self.air.now < end:
            if until():
                return True
            self.step()
        return until()

    def turns(self):
        return sum(line.split()[-1:] == ['K'] for line in self.rx.split('\n')[:-1])

    def over(self, text):
        assert self.run(120, lambda: not self.answer.keyed)
        for ch in f'\n{text}\n':
            assert self.caller.type(ch)
        self.caller.turn_over()
        assert self.run(120, lambda: self.caller.state == 'rx')

    def exchange(self, text, expect):
        mark, turns = len(self.rx), self.turns()
        self.over(text)
        assert self.run(300, lambda: self.turns() > turns), self.rx[mark:]
        heard = self.rx[mark:]
        assert expect in heard, heard
        return heard

    def closing(self, seconds=120):
        assert self.run(seconds, lambda: 'K1ABC DE N0BBS SK\n' in self.rx), self.rx[-300:]
        assert self.run(30, lambda: self.answer.peer is None and not self.answer.keyed)

    def retire(self):
        try:
            if not self.entrance.driver.done():
                done = threading.Event()
                closer = threading.Thread(target=lambda: (self.entrance.close(), done.set()))
                closer.start()
                self.run(120, done.is_set)
                closer.join(10)
            self.owner.close()
        finally:
            retire(self.board)
            retire(self.caller)


@pytest.fixture
def rig(tmp_path):
    made = []

    def make(**options):
        made.append(Rig(tmp_path, **options))
        return made[-1]
    yield make
    for r in made:
        r.retire()


def test_an_addressed_caller_reaches_the_menu_and_doors_and_leaves_with_the_closing_id(rig):
    r = rig()
    r.over('CQ CQ DE K1ABC K')
    r.run(5, lambda: False)
    assert r.answer.peer is None and r.board.audio.keyed == []
    heard = r.exchange('N0BBS DE K1ABC K', 'MAIN: D DOORS; ? HELP')
    assert heard.index('K1ABC DE N0BBS\n') < heard.index('414 BBS\n')
    r.exchange('D K', 'DOOR: ? HELP; Q BACK')
    r.over('G K')
    r.closing()
    assert 'GOODBYE' in r.rx
    assert r.core.session.state == 'closed'
    pages = [event['value'] for event in r.events if event['kind'] == 'page']
    assert pages and max(pages) <= 160
    assert [row['kind'] for row in r.answer.ids] == ['greeting', 'closing']


def test_a_damaged_command_is_echoed_and_runs_only_on_ok_and_repeat_changes_nothing(rig):
    r = rig()
    r.exchange('N0BBS DE K1ABC K', 'MAIN:')
    heard = r.exchange('D', '?? D\nOK RUNS IT, OR RESEND\n')
    assert 'DOOR' not in heard and r.core.session.view == 'main'
    r.exchange('REPEAT K', '?? D\n')
    assert r.core.session.view == 'main'
    r.exchange('OK K', 'DOOR: ? HELP; Q BACK')
    page = r.core.session.last_page
    r.exchange('REPEAT K', 'DOOR: ? HELP; Q BACK')
    assert r.core.session.view == 'doors' and r.core.session.last_page.text == page.text
    r.exchange('Q', '?? Q\n')
    r.exchange('Q K', 'MAIN:')
    echoes = [event['value'] for event in r.events if event['kind'] == 'echo']
    assert echoes == ['D', 'D', 'Q']


def test_a_silent_caller_is_hung_up_with_the_closing_id(rig):
    r = rig(id_interval_s=60, timeout_s=20)
    r.exchange('N0BBS DE K1ABC K', 'MAIN:')
    quiet = r.air.now
    r.closing(60)
    assert r.air.now - quiet >= 20
    assert r.run(10, lambda: r.core.session.state == 'closed')


def test_stop_closes_the_contact_with_its_id_and_returns_the_lease(rig):
    r = rig()
    r.exchange('N0BBS DE K1ABC K', 'MAIN:')
    done = threading.Event()
    closer = threading.Thread(target=lambda: (r.entrance.close(), done.set()))
    closer.start()
    r.closing()
    assert r.run(60, done.is_set)
    closer.join(5)
    assert r.owner.submit(lambda: 'leased', lambda deadline: None).result(10) == 'leased'


def test_a_failing_entrance_still_closes_the_contact_with_its_id(rig):
    r = rig()
    r.exchange('N0BBS DE K1ABC K', 'MAIN:')

    def fail():
        raise RuntimeError('tick failed')
    r.entrance.tick = fail
    r.closing()
    assert str(r.entrance.driver.exception(10)) == 'tick failed'
    assert [row['kind'] for row in r.answer.ids] == ['greeting', 'closing']
    assert not r.board.keyer.up


def test_only_the_rtty_entrance_negotiates_a_page_under_256_bytes(tmp_path):
    with Service(BBSConfig(state_root=tmp_path), games={}) as service:
        with pytest.raises(ValueError):
            StreamPump(service.core, None).up('ptc', 1, 'K1ABC', {'page_bytes': 160})
        pump = StreamPump(service.core, None, floor=160)
        token = pump.up('rtty', 1, 'K1ABC', {'page_bytes': 160, 'width': 60, 'height': 8})
        assert token.entrance == 'rtty' and service.core.session.presentation.page_bytes == 79
