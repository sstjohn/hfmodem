# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import threading
import time
from types import SimpleNamespace

import pytest

from hfhost.waits import sleep_until
from hfmodem.core.cat import RigctldCat, YaesuCat
from hfmodem.core.config import Audio, StationConfig
from hfmodem.core.config import Rig as RigSection
from hfmodem.core.config import Station as StationSection
from hfmodem.core.regulatory import Control, Unregulated, centred
from hfmodem.core.rig import Rig, RigError
from hfmodem.core.x6100_pc import X6100PcCat
from hfmodem.harrier.js8_message import Message
from hfmodem.harrier.station_runtime import js8_spot
from hfmodem.kestrel.rx.beacon import BeaconResult
from hfmodem.kestrel.rx.cq import CQResult
from hfmodem.shrike.pchat_unproto import envelope
from hfmodem.station.overheard import Overheard
from hfmodem.station.process import Station
from hfmodem.tests.core.fakerig import FakePtt, FakeRigctld
from hfmodem.tests.core.fakeyaesu import FakeYaesu, PtySerial


@pytest.fixture
def ear():
    told, now = [], [1000]
    ear = Overheard(told.append, clock=lambda: now[0])
    ear.told, ear.now = told, now
    ear.read(1001, 14_105_000)
    now[0] = 1100
    return ear


def said(ear):
    return [(s.call, s.source, s.mode, s.frequency_hz, s.received_at) for s in ear.told]


def test_a_vara_cq_is_reported_on_the_dial_read_after_it(ear):
    ear.vara(CQResult(b'', 'K1ABC-3', 500))
    assert not ear.told
    ear.read(1101, 14_105_000)
    assert said(ear) == [('K1ABC', 'cq', 'VARAC', 14_106_500, 1100)]


def test_a_dial_read_soon_after_is_the_one_and_one_that_moved_reports_nothing(ear):
    ear.vara(CQResult(b'', 'K1ABC-3', 500))
    ear.read(1101, 7_105_000)
    assert [s.frequency_hz for s in ear.told] == [7_106_500]
    ear.told.clear()
    ear.now[0] = 1110
    ear.vara(CQResult(b'', 'K1ABC-3', 500))
    ear.read(1111, 14_105_000)
    assert not ear.held and not ear.told


@pytest.mark.parametrize('result', [CQResult(b'', 'K1ABC', 500), BeaconResult('no beacon'),
                                    SimpleNamespace(command=0, info=b'x', sn=0)])
def test_only_chat_cqs_and_beacons_name_a_station(ear, result):
    ear.vara(result)
    assert not ear.held


def test_checked_pactor_chat_text_is_reported_and_unchecked_is_not(ear):
    ear.pactor(b'<1|K1ABC|0A|FN42|!>')
    ear.pactor(envelope('2', 'K2DEF-5', '0A', ''))
    ear.read(1101, 14_120_000)
    assert said(ear) == [('K2DEF', 'cq', 'SAFECOM', 14_121_500, 1100)]


def placed(rig, *, held=1, cfg=None):
    """An idle station without its audio, and the dials its reports were given."""
    reads, station = [], Station.__new__(Station)
    station.arbiter, station.lanes = None, {}
    station._stop, station._poll_stop = threading.Event(), threading.Event()
    station.rig, station.cfg, station._dial_asked = rig, cfg, -1000.0
    station.overheard = SimpleNamespace(held=[1] * held, read=lambda at, hz: reads.append(hz))
    return station, reads


def test_the_radio_is_asked_only_when_something_waits():
    asked, fails = [], [False]

    def dial():
        asked.append(1)
        if fails[0]:
            raise RigError('no answer')
    station, reads = placed(SimpleNamespace(asynchronous=False, dial_aside=dial, dial_read=(1.0, 14_105_000)), held=0)
    station._place_overheard()
    assert not asked and reads == [14_105_000]
    station.overheard.held.append(1)
    station._place_overheard()
    station._place_overheard()
    assert len(asked) == 1
    station._dial_asked, fails[0] = -1000.0, True
    station._place_overheard()
    assert len(asked) == 2 and len(reads) == 3


def keyed_by_line(cat):
    rig = Rig(model='ft891', cat=cat, ptt=FakePtt(), profile=Unregulated(because='no radio'),
              control=Control.LOCAL, mycall='N0CALL', transmit=True)
    rig._armed, rig.line_state = True, 'low'
    rig._cache_dial(14_108_750)
    return rig


@pytest.fixture(params=['yaesu', 'rigctld'])
def slow(request):
    """A line-keyed rig whose radio takes 0.4 s to give its dial, or just under what a serial read allows."""
    if request.param == 'yaesu':
        radio = FakeYaesu(replies={'FA;': (.25, 'FA014105000;')})
        cat = YaesuCat(radio.port, serial_factory=PtySerial)
        cat.open()
        radio.asked = lambda: 'FA;' in radio.log
    else:
        radio = FakeRigctld(freq=14_105_000, delay=.2)
        cat = RigctldCat('127.0.0.1', radio.port)
        radio.asked = lambda: '+f' in radio.log
    rig = keyed_by_line(cat)
    yield rig, radio
    rig.close()
    radio.close()


def aside(rig):
    worker = threading.Thread(target=rig.dial_aside, daemon=True)
    worker.start()
    return worker


def test_a_key_does_not_wait_for_a_dial_read_under_way_and_its_answer_is_let_go(slow):
    rig, radio = slow
    worker = aside(rig)
    assert sleep_until(radio.asked, time.monotonic() + 10)
    began = time.monotonic()
    with rig.hold() as held:
        token = rig.key(centred(14_105_000, 500), why='test', duration_s=.5)
    took = time.monotonic() - began
    assert held and rig.ptt.line and worker.is_alive() and took < .1
    worker.join(10)
    rig.unkey(token)
    assert rig.dial_read[1] == 14_108_750
    aside(rig).join(10)
    assert rig.dial_read[1] == 14_105_000


def test_a_dial_wanted_while_one_is_being_read_is_that_one(slow):
    rig, radio = slow
    worker = aside(rig)
    assert sleep_until(radio.asked, time.monotonic() + 10)
    asked = list(radio.log)
    assert rig.dial() == 14_105_000 and radio.log == asked
    worker.join(10)


def test_a_dial_asked_beside_a_read_that_fails_is_read_for_itself():
    """The radio leaves the first question unanswered."""
    lost = iter([None])
    radio = FakeYaesu(replies={'FA;': lambda command: next(lost, 'FA014105000;')})
    rig = keyed_by_line(YaesuCat(radio.port, serial_factory=PtySerial))
    rig.cat.open()
    try:
        failed = []

        def read():
            try:
                rig.dial_aside()
            except RigError as error:
                failed.append(error)
        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        radio.wait_for('FA;')
        assert rig.dial() == 14_105_000
        worker.join(10)
        assert failed
    finally:
        rig.close()
        radio.close()


def test_a_read_aside_through_rigctld_sends_nothing_once_keyed():
    radio = FakeRigctld(freq=14_105_000, delay=.2)
    rig = keyed_by_line(RigctldCat('127.0.0.1', radio.port))
    try:
        refused = []

        def read():
            try:
                rig.dial_aside()
            except RigError as error:
                refused.append(error)
        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        assert sleep_until(lambda: '+\\set_cache 0' in radio.log, time.monotonic() + 10)
        token = rig.key(centred(14_105_000, 500), why='test', duration_s=1)
        worker.join(10)
        assert refused and '+f' not in radio.log
        rig.unkey(token)
    finally:
        rig.close()
        radio.close()


def test_a_receive_only_x6100_is_asked_through_its_own_helper(monkeypatch):
    cat = X6100PcCat('serial:none')
    monkeypatch.setattr(cat, 'freq', lambda: 14_105_000)
    rig = Rig(model='x6100', cat=cat, ptt=None, profile=Unregulated(because='no radio'), control=Control.LOCAL,
              mycall='N0CALL', transmit=False)
    monkeypatch.setattr(RigctldCat, '_connect', lambda *args: pytest.fail('asked a daemon that is not its own'))
    rig.dial_aside()
    assert rig.dial_read[1] == 14_105_000


def test_a_read_aside_gives_way_to_whoever_holds_the_cat(slow):
    rig, radio = slow
    with rig.hold():
        refused = []

        def read():
            try:
                rig.dial_aside()
            except RigError as error:
                refused.append(str(error))
        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        worker.join(10)
    assert refused == ['CAT is in use'] and not radio.asked()


def test_a_days_beacons_are_reported_on_the_dial_they_came_in_on(monkeypatch):
    """142 beacons over 24 hours at an idle line-keyed station whose operator moves the knob at noon."""
    now, dial, asked, told = [0.0], [14_108_750], [], []
    monkeypatch.setattr('hfmodem.station.process.time', SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0]))
    cat = SimpleNamespace(freq_aside=lambda: asked.append(now[0]) or dial[0], clock=lambda: now[0], operations=None)
    rig = Rig(model='ft891', cat=cat, ptt=FakePtt(), profile=Unregulated(because='no radio'),
              control=Control.LOCAL, mycall='N0CALL', transmit=True)
    rig.clock = lambda: now[0]
    station, _ = placed(rig)
    station.overheard = Overheard(told.append, clock=lambda: now[0])
    due = [600.0 * n + (n % 3) for n in range(1, 142)]
    due.append(due[70] + 4)
    for second in range(86_400):
        now[0] = float(second)
        if second == 43_000:
            dial[0] = 14_105_000
        if second in due:
            station.overheard.vara(CQResult(b'', 'K1ABC-3', 500))
        station._place_overheard()
    assert len(told) == 142
    assert all(s.frequency_hz == (14_110_250 if s.received_at < 43_000 else 14_106_500) for s in told)
    assert min(b - a for a, b in zip(asked, asked[1:])) >= 10 and len(asked) <= 142


@pytest.mark.parametrize('centre, dials, said', [(14_106_500, [14_105_000], '14105 kHz'),
                                                 (0, [], 'nothing is reported')])
def test_a_radio_without_cat_reports_on_the_configured_dial_or_says_why_not(centre, dials, said, capsys):
    cfg = StationConfig(station=StationSection(), rig=RigSection(cat='none', centre_hz=centre), audio=Audio(),
                        protocols={})
    station, reads = placed(None, cfg=cfg)
    station.arbiter, station.lanes = None, {}
    station._stop, station._poll_stop = threading.Event(), threading.Event()
    station._poll_failed = lambda exc: pytest.fail(f'the station failed: {exc!r}')
    passes = [False, False, True]
    station._refresh_idle_dial(SimpleNamespace(wait=lambda seconds: passes.pop(0)))
    assert reads == dials * 2
    assert capsys.readouterr().out.count(said) == 1


def test_what_waited_too_long_for_a_dial_is_let_go(ear):
    ear.vara(CQResult(b'', 'K1ABC-3', 500))
    ear.read(1100 + ear.WAITS_S + 1, 14_105_000)
    assert not ear.held and not ear.told


def test_a_whole_js8_message_is_a_report_and_a_broken_one_is_not():
    heard = Message(hz=1200, begun=1000, ended=1015, snr_db=-14, call='K1ABC', grid='FN42')
    told = js8_spot(heard, 14_078_000)
    assert (told.call, told.mode, told.frequency_hz, told.snr_db, told.grid) == ('K1ABC', 'JS8', 14_079_200, -14, 'FN42')
    heard.whole = False
    assert js8_spot(heard, 14_078_000) is None
