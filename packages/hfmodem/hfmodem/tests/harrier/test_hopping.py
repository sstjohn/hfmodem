# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A band for each slot, and where a transmission may go, with a clock and a radio that are not there."""
from collections import Counter
from types import SimpleNamespace

import pytest

from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.rig import RigError
from hfmodem.harrier import hopping
from hfmodem.harrier import station_runtime as air
from hfmodem.harrier.hopping import ORDERS, SCHEDULE, Plan, Rounds
from hfmodem.harrier.slot import MODES, OHFD, WSPR
from hfmodem.tests.harrier.test_station_runtime import Bench

ALL = SCHEDULE
DIALS = {air.band_of(d): d for d in reversed(WSPR.dials)}
#: 2027-01-15 08:00 UTC, the start of a cycle.
FIRST = 15_000_000
SETS = [(ALL, ALL), (ALL, (40, 20)), (ALL, ()), ((80, 40, 30, 20), (40, 20)), ((80, 40, 30, 20), ())]


def test_the_schedule_is_the_one_wsjtx_gives():
    midnight = 1_800_057_600 // 120
    assert [hopping.scheduled(midnight + n) for n in range(10)] == [160, 80, 60, 40, 30, 20, 17, 15, 12, 10]
    assert [hopping.scheduled(midnight - 1 + n) for n in range(3)] == [10, 160, 80]
    assert hopping.scheduled(midnight + 720 + 13) == 40        # 00:26 the next day


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('listen,send', SETS)
def test_only_the_bands_named_are_visited_and_sent_on(listen, send, order):
    rows = Plan(listen, send, order).preview(FIRST, 600)
    assert {band for _, band, _ in rows} == set(listen)
    sent = [(slot, band) for slot, band, sends in rows if sends]
    assert {band for _, band in sent} == set(send)
    assert all(b - a >= 2 for (a, _), (b, _) in zip(sent, sent[1:]))
    assert {band for _, band, sends in rows if not sends} == set(listen)
    assert len(sent) <= 600 / 5 + 2
    if send:
        each = Counter(band for _, band in sent)
        assert max(each.values()) - min(each.values()) <= 1
        assert len(sent) >= 55


def test_every_slot_is_on_its_scheduled_band_and_opposite_never_is():
    assert all(band == hopping.scheduled(slot) for slot, band, _ in Plan(ALL, ALL).preview(FIRST, 40))
    assert not any(band == hopping.scheduled(slot) for slot, band, _ in Plan(ALL, ALL, 'opposite').preview(FIRST, 40))
    mixed = Plan(ALL, ALL, 'mixed').preview(FIRST, 40)
    assert all((band == hopping.scheduled(slot)) == sends for slot, band, sends in mixed)
    assert not any(band == hopping.scheduled(slot) for slot, band, _ in Plan((40, 20), (), 'opposite').preview(FIRST, 40))


def test_slots_of_missing_bands_go_to_the_likeliest():
    plan = Plan((80, 40, 20, 10), likely=lambda at: (20, 40, 80, 10, 160))
    bands = [band for _, band, _ in plan.preview(FIRST)]
    assert [bands[n] for n in (1, 3, 5, 9)] == [80, 40, 20, 10]
    assert set(bands[n] for n in (0, 2, 4, 6, 7, 8)) == {20, 40, 80}


@pytest.mark.parametrize('every', [3, 5, 10])
def test_the_share_sent_is_the_one_asked_for(every):
    sent = sum(sends for _, _, sends in Plan(ALL, ALL, every=every).preview(FIRST, 900))
    assert 0.9 * 900 / every <= sent <= 900 / every + 2


def test_the_sun_and_what_was_heard_order_the_bands():
    noon, midnight = 1_805_803_200, 1_805_760_000      # 2027-03-23
    assert hopping.sun_deg(noon, 'JJ00aa') == pytest.approx(89, abs=2)
    assert hopping.sun_deg(midnight, 'JJ00aa') < -85
    assert hopping.by_daylight(noon, 'JJ00aa')[0] == 20 and hopping.by_daylight(midnight, 'JJ00aa')[0] == 40
    assert hopping.likely(noon, 'JJ00aa', {10: 4, 80: 1})[:3] == [10, 80, 20]


class Air:
    """An `OnAir` whose clock moves only as it is used."""
    mode, call = WSPR, 'K1ABC'
    begins = air.OnAir.begins
    next_slot, next_text = air.OnAir.next_slot, air.OnAir.next_text

    def __init__(self, *, tune_s=lambda hz: 1.0, refuse=lambda band: None):
        self.now, self.sent, self.dial, self.may_send_on = FIRST * 120 - 30.0, 0, 0, None
        self.tune_s, self.refuse = tune_s, refuse
        self.keyed, self.visits, self.said, self.stopped = [], [], [], False
        self.station = SimpleNamespace(rig=SimpleNamespace(retired=False))
        self.say = self.said.append
        self.set_power = lambda: None
        self.ramp, self.watts = (), 5

    def clock(self):
        return self.now

    def visit(self, hz):
        self.now += self.tune_s(hz)
        self.dial = hz
        self.visits.append(hz)

    def until(self, when, heard):
        self.now = max(self.now, when)

    def send(self, text, slot, hz):
        band = air.band_of(self.dial)
        assert band in self.may_send_on
        if self.now > self.begins(slot) + 3:
            return False
        if why := self.refuse(band):
            raise why
        self.keyed.append((slot, band, text))
        self.now, self.sent = self.begins(slot) + 111.6, self.sent + 1
        return True


def fly(on, plan, texts=('A',), slots=100, **kw):
    hopping.run(on, plan, DIALS, list(texts), 1500, first=FIRST, until=(FIRST + slots) * 120, heard=lambda h: None, **kw)
    return on


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('listen,send', SETS)
def test_the_run_keeps_to_the_plan_shown(listen, send, order):
    plan = Plan(listen, send, order)
    rows = plan.preview(FIRST, 100)
    on = fly(Air(), plan)
    assert on.visits == [DIALS[band] for _, band, _ in rows]
    assert [(slot, band) for slot, band, _ in on.keyed] == [(slot, band) for slot, band, sends in rows if sends]


def test_a_late_tune_costs_its_own_slot_and_no_other():
    on = fly(Air(tune_s=lambda hz: 8.0 if hz == DIALS[20] else 1.0), Plan(ALL, ALL))
    assert len(on.visits) == 100 and on.keyed and all(band != 20 for _, band, _ in on.keyed)
    assert all(band == hopping.scheduled(slot) for slot, band, _ in on.keyed)


def test_a_tune_longer_than_a_slot_goes_on_with_the_slot_of_the_time():
    on = fly(Air(tune_s=lambda hz: 300.0 if hz == DIALS[60] else 1.0), Plan(ALL, ALL))
    assert len(on.visits) < 100 and all(band == hopping.scheduled(slot) for slot, band, _ in on.keyed)


@pytest.mark.parametrize('order', ORDERS)
def test_nothing_is_sent_after_a_failed_tune(order):
    def tune(hz):
        if hz == DIALS[40]:
            raise RigError('readback failed')
        return 1.0
    on = fly(Air(tune_s=tune), Plan(ALL, (40, 20), order))
    assert on.keyed and {band for _, band, _ in on.keyed} == {20}
    assert any('nothing is sent' in line for line in on.said)


def test_a_radio_that_never_tunes_ends_the_run():
    def tune(hz):
        raise RigError('readback failed')
    with pytest.raises(RigError):
        fly(Air(tune_s=tune), Plan(ALL, ALL))


@pytest.mark.parametrize('why', [RigError('high SWR'), BurstInvalidated('unkeyed')])
def test_a_band_the_radio_stops_on_is_only_listened_to_from_then_on(why):
    asked = []

    def refuse(band):
        asked.append(band)
        return why if band == 30 else None
    on = fly(Air(refuse=refuse), Plan(ALL, (30, 20)))
    assert asked.count(30) == 1 and len(on.keyed) >= 4 and on.visits.count(DIALS[30]) == 10
    on = fly(Air(refuse=lambda band: why), Plan(ALL, (30,)), times=5)
    assert not on.keyed and 'no band is left to send on' in on.said


def test_the_two_messages_of_a_long_callsign_take_turns_on_each_band():
    on = fly(Air(), Plan(ALL, (40, 20)), texts=('full', 'hashed'))
    for band in (40, 20):
        there = [text for _, b, text in on.keyed if b == band]
        assert len(there) >= 3 and there == (['full', 'hashed'] * 9)[:len(there)]


def test_times_ends_the_run():
    assert len(fly(Air(), Plan(ALL, ALL), times=3).keyed) == 3


def test_the_dial_read_before_keying_decides_whether_anything_is_sent():
    bench = Bench(dial=DIALS[40])
    on = bench.on(WSPR, watts=5)
    on.may_send_on = (20,)
    assert not on.send('K1ABC FN42 37', on.next_slot(), 1500)
    assert not bench.audio.transmitted and '7038.6 kHz' in bench.said[-1]
    on.may_send_on = (40,)
    assert on.send('K1ABC FN42 37', on.next_slot(), 1500) and len(bench.audio.transmitted) == 1
    bench.arbiter.close()


def test_a_dial_is_tuned_again_after_it_failed_and_not_while_it_holds(monkeypatch):
    bench, tuned = Bench(dial=DIALS[40]), []

    def retune(station, hz, *, protocol):
        tuned.append(hz)
        station.rig.tune(hz + 1500)
        if len(tuned) == 1:
            raise RigError('mode readback failed')
    monkeypatch.setattr(air, 'retune', retune)
    on = bench.on(WSPR)
    with pytest.raises(RigError):
        on.visit(DIALS[20])
    for _ in range(3):
        on.visit(DIALS[20])
    assert tuned == [DIALS[20]] * 2 and on.dial_hz == DIALS[20]
    bench.arbiter.close()


OHFD60 = MODES['ohfd60']


class Unclocked(Air):
    mode = OHFD60

    def until(self, when, heard):
        if when > self.now:
            heard((self.dial, self.now, when))
        super().until(when, heard)

    def send(self, text, slot, hz):
        band = air.band_of(self.dial)
        assert band in self.may_send_on
        if why := self.refuse(band):
            raise why
        self.keyed.append((slot, band, text))
        self.now, self.sent = max(self.now, self.begins(slot)) + OHFD60.duration_s, self.sent + 1
        return True


def go_round(on, plan, texts=('A',), rounds=4, **kw):
    dials, heard = {air.band_of(d): d for d in reversed(OHFD60.dials)}, []
    until = on.now + rounds * len(plan.listen) * (plan.stay_s + 3)
    hopping.run(on, plan, dials, texts, 2600, until=until, heard=heard.append, **kw)
    return [air.band_of(hz) for hz in on.visits], heard


def test_ohfd_sends_once_on_each_band_in_turn_and_listens_there():
    on = Unclocked(tune_s=lambda hz: 4.0)
    visits, heard = go_round(on, Rounds((80, 40, 20), (80, 40, 20), OHFD60))
    assert visits[:6] == [80, 40, 20] * 2 and [band for _, band, _ in on.keyed] == visits
    listened = [when - since for _, since, when in heard if when - since > 5]
    assert len(listened) == len(visits) and all(4 * 56 < each < 4 * 56 + 13 for each in listened)


@pytest.mark.parametrize('mode', OHFD)
@pytest.mark.parametrize('every', [1, 5])
def test_a_visit_lasts_as_every_says_and_until_the_last_message_is_read(mode, every):
    assert Rounds((80,), (80,), mode, every).stay_s == every * mode.period_s + 10


def test_a_band_not_sent_on_is_listened_to_as_long():
    on = Unclocked()
    visits, heard = go_round(on, Rounds((80, 40, 20), (40,), OHFD60))
    assert visits[:3] == [80, 40, 20] and {band for _, band, _ in on.keyed} == {40}
    assert sum(when - since for _, since, when in heard[:1]) == pytest.approx(290, abs=2)


def test_a_slow_tune_costs_ohfd_no_transmission():
    on = Unclocked(tune_s=lambda hz: 30.0)
    visits, _ = go_round(on, Rounds((80, 40), (80, 40), OHFD60))
    assert len(on.keyed) == len(visits) > 4


def test_an_ohfd_band_the_radio_stops_on_is_only_listened_to_from_then_on():
    on = Unclocked(refuse=lambda band: RigError('high SWR') if band == 80 else None)
    visits, _ = go_round(on, Rounds((80, 40), (80, 40), OHFD60))
    assert visits.count(80) > 2 and {band for _, band, _ in on.keyed} == {40} and on.may_send_on == (40,)


def test_ohfd_hopping_ends_after_the_transmissions_asked_for():
    on = Unclocked()
    go_round(on, Rounds((80, 40, 20), (80, 40, 20), OHFD60), times=2)
    assert [band for _, band, _ in on.keyed] == [80, 40]


def test_every_band_gets_every_piece_of_a_text_and_every_step_of_a_ramp():
    on = Unclocked()
    go_round(on, Rounds((80, 40, 20), (80, 40, 20), OHFD60), texts=('A', 'B', 'C'), rounds=3)
    assert {(band, text) for _, band, text in on.keyed} == {(b, t) for b in (80, 40, 20) for t in 'ABC'}
    on = Unclocked()
    on.ramp, on.set_power = (1, 2, 5), lambda step: setattr(on, 'watts', step)
    go_round(on, Rounds((80, 40, 20), (80, 40, 20), OHFD60), texts=lambda watts: [str(watts)], rounds=3)
    assert {(band, text) for _, band, text in on.keyed} == {(b, t) for b in (80, 40, 20) for t in '125'}


def test_ohfd_changes_band_on_the_station_only_while_unkeyed(monkeypatch):
    mode, bench, tuned = MODES['ohfd30'], Bench(dial=14085000), []

    def retune(station, hz, *, protocol):
        assert not station.rig.keyed
        tuned.append((hz, station.audio.samples))
        station.rig.tune(hz + 1500)
    monkeypatch.setattr(air, 'retune', retune)
    on = bench.on(mode, watts=5)
    dials = {80: 3585000, 40: 7044000}
    assert hopping.run(on, Rounds((80, 40), (80, 40), mode, 1), dials, ['K1ABC'], 2600, times=2, heard=bench.said.append) == 2
    (first, x), (second, _) = bench.audio.transmitted
    assert [hz for hz, _ in tuned] == [3585000, 7044000] and first + len(x) < tuned[1][1] < second
    assert [round(hz - 2600) for _, hz, _ in on.went] == [3585000, 7044000]
    bench.arbiter.close()
