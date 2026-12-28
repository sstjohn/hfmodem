# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import threading
from types import SimpleNamespace

import pytest

from hfhost.config import ConfigError
from hfmodem.ax25 import aprs, aprs_send
from hfmodem.ax25.connected import ui_frame
from hfmodem.core import config
from hfmodem.station.aprs import Desk


class Lane:
    """Sends at once, and hears what `answers` says to it."""

    def __init__(self):
        self.sent, self.answer = [], lambda info: None
        self.outcome = ('sent', '')

    def enqueue(self, raw):
        self.sent.append(aprs.of_frame(raw))
        if reply := self.answer(self.sent[-1]):
            self.hear(*reply)
        return SimpleNamespace(completion=self.outcome)

    def hear(self, sender, info, via=()):
        self._on_frame(ui_frame(sender, 'APRS', info, via))


@pytest.fixture
def desk():
    lane, said, now = Lane(), [], [0.]

    def clock():
        now[0] += .5
        return now[0]
    station = SimpleNamespace(cfg=SimpleNamespace(station=SimpleNamespace(mycall='W9SSJ')), lanes={'packet': lane},
                              _stop=threading.Event())
    made = Desk(station, via=('WIDE1-1',), say=said.append, acknowledge=True, clock=clock)
    made._heard = SimpleNamespace(get=lambda timeout: queue_of(lane.inbox))
    lane.inbox = []
    lane._on_frame = lane.inbox.append
    made.said, made.now = said, now
    return made


def queue_of(inbox):
    import queue
    if not inbox:
        raise queue.Empty
    return inbox.pop(0)


def test_a_message_is_repeated_until_it_is_acknowledged(desk):
    lane = desk.lane
    lane.answer = lambda report: (('N1ABC', aprs_send.acknowledge('W9SSJ', '12')) if len(lane.sent) == 2 else None)
    assert desk.message('N1ABC', 'Hello', '12')
    assert [r.kind for r in lane.sent] == ['message'] * 2 and desk.said[-1] == 'N1ABC has it'


def test_an_unanswered_message_is_given_up(desk):
    desk.lane.answer = lambda report: ('N1ABC', aprs_send.acknowledge('W9SSJ', '99'))     # another message's
    assert not desk.message('N1ABC', 'Hello', '12')
    assert len(desk.lane.sent) == 3 and desk.now[0] >= 180


def test_only_a_numbered_message_to_us_is_acknowledged_and_once_for_its_copies(desk):
    lane = desk.lane
    for info in (aprs_send.message('W9SSJ', 'Hi', '7'), aprs_send.message('W9SSJ', 'Hi', '7'),
                 aprs_send.message('W9SSJ', 'no number'), aprs_send.message('N2XYZ', 'Hi', '8'),
                 aprs_send.message('W9SSJ-1', 'Hi', '9'), aprs_send.acknowledge('W9SSJ', '3')):
        lane.hear('N1ABC', info, ('WIDE1-1',))
    desk.listen(10)
    assert [(r.kind, r.to, r.number) for r in lane.sent] == [('ack', 'N1ABC', '7')]
    desk.now[0] += 60           # asked again: our acknowledgement was not heard
    lane.hear('N1ABC', aprs_send.message('W9SSJ', 'Hi', '7'))
    desk.listen(5)
    assert len(lane.sent) == 2


def test_no_message_is_acknowledged_where_that_is_off(desk):
    desk.acknowledge = False
    desk.lane.hear('N1ABC', aprs_send.message('W9SSJ', 'Hi', '7'))
    desk.listen(10)
    assert not desk.lane.sent and 'Hi' in desk.said[-1]


def test_a_beacon_keeps_its_interval_and_stops(desk):
    at = []
    desk.lane.answer = lambda report: at.append(desk.now[0]) or (len(at) == 3 and desk.station._stop.set() or None)
    desk.beacon(aprs_send.position(grid='EN53ab'), 600)
    assert len(at) == 3 and all(600 <= b - a < 610 for a, b in zip(at, at[1:]))


def parse(station=None, **tables):
    return config.parse(dict(schema=1, station=dict(mycall='W9SSJ', grid='EN53ab', control='local', regulatory='unregulated',
                                                    because='a test', **(station or {})),
                             rig=dict(model='generic', centre_hz=10_149_300, ptt=dict(backend='vox')), **tables),
                        environ={})


def test_the_station_file_places_the_station_and_words_its_reports():
    cfg = parse()
    assert cfg.station.exact is None and cfg.station.place == pytest.approx((43.0625, -89.9583), abs=1e-3)
    assert (cfg.aprs.comment, cfg.aprs.symbol, cfg.aprs.path, cfg.aprs.every_min) == ('hfmodem', '/-', ('GATE', 'WIDE1-1'), 30)
    exact = parse(dict(latitude=43.05, longitude=-89.95))
    assert exact.station.place == exact.station.exact == (43.05, -89.95)


@pytest.mark.parametrize('station, tables, why', [
    (dict(latitude=43.), {}, 'go together'), (dict(latitude=91., longitude=0.), {}, 'latitude'),
    ({}, dict(aprs=dict(every_min=5)), 'between 10'), ({}, dict(aprs=dict(path='WIDE1-1')), 'list')])
def test_settings_that_cannot_be_sent_are_refused(station, tables, why):
    with pytest.raises(ConfigError, match=why):
        parse(station, **tables)
