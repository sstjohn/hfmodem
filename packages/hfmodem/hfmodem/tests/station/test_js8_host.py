# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest

from hfmodem.contact.vchat import Heard
from hfmodem.harrier.js8 import NORMAL
from hfmodem.harrier.js8_message import Message
from hfmodem.harrier.js8_station import Js8Station
from hfmodem.station.js8_host import Js8Host


def test_js8_frame_missed_by_the_card_is_explained():
    from hfmodem.harrier.js8_message import pack
    from hfmodem.station.arbiter import MissedIndex
    from hfmodem.station.link import Js8Link

    def miss(request):
        raise MissedIndex("late", 480)

    events = []
    rig = SimpleNamespace(ptt=SimpleNamespace(settle_s=.04))
    station = SimpleNamespace(slot_times=[], arbiter=SimpleNamespace(submit=miss),
                              cfg=SimpleNamespace(rig=rig, declared_power_w=None),
                              rig=SimpleNamespace(dial=lambda: 14078000))
    link = Js8Link(station)
    link.modem._frames = pack('W9XYZ HELLO', 'K1ABC')
    link.modem.station.observe = lambda *event: events.append(event)
    assert link._send([0.], 12000, 1000, (1400, 1600)) is None
    assert events == [('say', 'computer too late by 10 ms')]


def test_only_the_operators_own_commands_turn_on_answers_and_heartbeats():
    station = Js8Station('W9XYZ')
    modem = SimpleNamespace(station=station, post=lambda work, *args, failed: work(*args))
    host = Js8Host(modem, lambda *event: None)
    station.answers = lambda: host.auto
    host.command('LISTEN ON')
    assert station.listening and not station.answers() and not station.heartbeat_s
    host.command('AUTO ON')
    host.command('HEARTBEAT 30')
    assert station.answers() and station.heartbeat_s == 1800
    host.command('AUTO OFF')
    assert not station.answers()


def test_a_station_heard_reaches_the_listener_as_a_record_it_can_file():
    events = []
    host = Js8Host(SimpleNamespace(station=Js8Station('W9XYZ')), lambda *event: events.append(event))
    host.observe('heard', Message(1500, 0, 0, -11.6, 'K1ABC', '@HB', 'HEARTBEAT', grid='FN42'), NORMAL)
    (kind, fields), = events
    entry = Heard(0, **fields)
    assert (kind, entry.call, entry.sn, entry.grid, entry.beacon) == ('heard', 'K1ABC', -12, 'FN42', True)


def test_a_speed_the_key_limit_cannot_carry_is_neither_offered_nor_taken():
    from hfmodem.station.link import Js8Link
    rig = SimpleNamespace(max_key_s=30.0, ptt=SimpleNamespace(settle_s=0.1))
    lane = SimpleNamespace(station=SimpleNamespace(cfg=SimpleNamespace(rig=rig), rig=None))
    station = Js8Station('W9XYZ')
    station.longest_s = lambda: Js8Link._longest_s(lane)
    station.needs_s = lambda duration: Js8Link._needs_s(lane, duration)
    host = Js8Host(SimpleNamespace(station=station), lambda *event: None)
    assert host.speeds() == ['normal', 'fast', 'turbo', 'ultra']
    with pytest.raises(ValueError, match=r'\[rig\] max_key_s to 32 or more to use slow'):
        host._command('SPEED SLOW')
    assert station.speed is NORMAL
    rig.max_key_s = 32.0
    host._command('SPEED SLOW')
    assert station.speed.name == 'slow'
