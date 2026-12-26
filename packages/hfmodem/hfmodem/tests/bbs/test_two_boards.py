# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Two stations that both answer with the board, with nobody at either."""
import time

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.core import STRAYS, BBSCore
from hfmodem.bbs.frontends.link import LinkEntrance
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.service import Service
from hfmodem.bbs.store import Store
from hfmodem.station.bbs import StationBBS
from hfmodem.tests.bbs.test_core import settle
from hfmodem.tests.bbs.test_link_entrance import FakeLink, kinds, until
from hfmodem.tests.harrier.test_js8_station import Channel


@pytest.fixture
def cores(tmp_path):
    made = []
    for call in ('K1ABC', 'W9XYZ'):
        store = Store(tmp_path / call)
        made.append((BBSCore(BBSConfig(state_root=tmp_path / call, title='Test Board'), store), store))
    yield [core for core, _ in made]
    for core, store in made:
        core.shutdown()
        settle(core)
        core.shutdown()
        store.close()


def test_three_entries_the_board_does_not_know_end_the_contact_and_refusals_do_not(cores):
    core = cores[0]
    sid = core.open('W9XYZ', Presentation())
    n = 0

    def enter(text):
        nonlocal n
        n += 1
        settle(core)
        while events := core.poll(sid):
            core.output_done(sid, events[0].output_id)
        return core.input(sid, str(n), text)

    for _ in range(3):
        assert not enter('HELLO THERE') and not enter('XYZZY')
        assert enter('?')
    for refused in ('PLAY ZORK', 'READ 1', 'MENUS') * STRAYS:
        assert not enter(refused)
    assert not core.session.strays
    warned = []
    for _ in range(STRAYS):
        assert core.session.state != 'closed'
        enter('HELLO THERE')
        warned.append('One more ends' in core.session.pending[-1].text)
    assert warned == [False, True, False]
    assert core.session.state == 'closed' and 'Goodbye' in core.session.pending[-1].farewell


def test_entries_typed_ahead_of_the_menu_are_not_counted(cores):
    core = cores[0]
    sid = core.open('W9XYZ', Presentation())
    for n in range(STRAYS + 2):
        core.input(sid, str(n), 'NONSENSE')
    assert core.session.state != 'closed'


class Desk:
    """One station's board on its JS8 link, as the chat session runs it."""

    def __init__(self, station, core):
        self.station, self.core, self.sid, self.shown, self.n = station, core, None, None, 0
        self.opened = 0
        station.listening, was = True, station.observe
        station.observe = lambda kind, *v: (was(kind, *v), self.heard(kind, *v))

    def heard(self, kind, *values):
        if kind == 'connected':
            self.opened += 1
            self.sid = self.core.open(values[0], Presentation(page_bytes=240))
        elif kind == 'disconnected' and self.sid:
            self.core.close(self.sid)
            self.sid = self.shown = None
        elif kind == 'text' and self.sid:
            self.n += 1
            settle(self.core)
            self.core.input(self.sid, str(self.n), values[0])

    def step(self):
        link = self.station.link
        if self.sid is None or link is None:
            return
        settle(self.core)
        if self.core.session.state == 'closed':
            self.sid = self.shown = None
            self.station.end()
        elif self.shown is not None:
            if not self.station._unsent(link):
                self.core.output_done(self.sid, self.shown.output_id)
                self.shown = None
        elif events := self.core.poll(self.sid):
            self.shown = events[0]
            self.station.write(self.shown.text)


@pytest.mark.parametrize('by_hand', [True, False])
def test_two_boards_over_js8_part(cores, by_hand):
    channel = Channel('K1ABC', 'W9XYZ')
    desks = [Desk(station, core) for station, core in zip(channel.stations.values(), cores)]
    caller = channel.stations['K1ABC']
    caller.send('W9XYZ HELLO')
    if not by_hand:
        caller._talking = lambda over: None
        caller._talked.clear()
    for _ in range(400):
        channel.run(1)
        for desk in desks:
            desk.step()
    assert [desk.opened for desk in desks] == ([0, 1] if by_hand else [1, 1])
    if not by_hand:
        assert all(station.link is None and not station._queue for station in channel.stations.values())
        assert len(channel.log) <= 4 * STRAYS


def test_two_boards_on_a_connected_mode_part(tmp_path):
    links = [FakeLink('ardop'), FakeLink('ardop')]
    for link, other in (links, links[::-1]):
        send, drop = link.send, link.drop
        link.send = lambda data, *a, send=send, other=other, **kw: (other.feed(data), send(data, *a, **kw))
        link.drop = lambda drop=drop, other=other: (drop(), other.connected and other.drop())
    events, owners, entrances = [], [], []
    try:
        for n, link in enumerate(links):
            root = tmp_path / str(n)
            owners.append(StationBBS(opener=lambda root=root: Service(BBSConfig(state_root=root), games={})))
            events.append([])
            entrances.append(LinkEntrance(owners[-1], link, f'N{n}BBS', observe=events[-1].append))
            assert entrances[-1].ready.wait(5) and entrances[-1].failure is None
        for link in links:
            link.call_in()
        until(lambda: all(kinds(seen, 'down') for seen in events), 30)
        assert any('disconnect' in link.calls for link in links)
        assert all(len(link.sent) <= 4 * STRAYS for link in links)
    finally:
        for entrance in entrances:
            if entrance.failure is None:
                entrance.close(deadline=time.monotonic() + 5)
        for owner in owners:
            owner.close()
