# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One preparation for a P4 long whose header names its form, and none that
would hold the key."""
import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p4receiver
from hfmodem.shrike.p4receiver import Clock, Expect, Kind, P4Receiver
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_copy_combining_1222 import (
    CYCLE, FLIGHT_0348, FLIGHT_0405, FLIGHT_0452, FS)

FLIGHT_0711 = 'onair-20261218T071156369187Z-d92535f5-b6cd-4a16-9f8c-57ebcf350ba0'


def prepared(rx, flight, onset, cfo, *, short=0):
    """Prepare one slot as the driver does. Returns the slot's audio, its
    origin, and what each preparation came to."""
    origin = onset-FS//2
    path = require_input(OPERATOR_DATA / 'captures' / flight) / 'stream.wav'
    audio = wav.read(path, start=origin, stop=onset+round(3.4*FS))
    rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, cfo)
    seen = len(rx.live_events)
    rx.read_partial(audio[:round(1.345*FS)], origin, deadline=onset+round(.845*FS))
    prefix = audio[:round(3.730*FS)-short]
    rx.prepare_sf8(prefix, origin)
    if not rx.has_normal_long(onset):
        rx.prepare_long(prefix, origin)
    return audio, origin, {e['event'].removesuffix(' prepare'): (e['result'], e['reason'])
                           for e in rx.live_events[seen:] if e['event'].endswith(' prepare')}


def receiver(cfo):
    rx = P4Receiver(FS, admitted=True, cfo_hz=cfo, breakin=True)
    rx.enable_hold()
    return rx


def read(rx, audio, origin):
    records = rx.read_window(audio[:round(3.830*FS)], origin, whole=True)
    return next((r.observation.frame for r in records if r.observation.kind == Kind.LONG
                 and r.observation.frame is not None), None)


def test_an_sf8_prefix_is_prepared_alone():
    rx = receiver(5.749)
    audio, origin, forms = prepared(rx, FLIGHT_0348, 3048707, 5.749)
    assert forms == {'sf8': ('prepared', 'prefix'), 'long': ('skipped', 'sf8-prefix')}
    read(rx, audio, origin)
    # The second copy places under the knee, so SF16 keeps its turn.
    audio, origin, forms = prepared(rx, FLIGHT_0348, 3048707+CYCLE, 5.749)
    assert forms == {'sf8': ('prepared', 'prefix'), 'long': ('prepared', 'prefix')}
    frame = read(rx, audio, origin)
    assert frame.status.byte == 0x61


def test_a_normal_long_with_a_clear_header_prepares_itself_alone():
    rx = receiver(-.189)
    for onset in 53467972, 53467972+CYCLE:
        audio, origin, forms = prepared(rx, FLIGHT_0405, onset, -.189)
        assert forms == {'normal': ('prepared', 'filter-windows'), 'sf8': ('skipped', 'normal-header')}
        frame = read(rx, audio, origin)
    assert frame.status.byte == 0x63


@pytest.mark.parametrize('flight, onset, cfo, forms', [
    (FLIGHT_0405, 53467972, -.189, {'normal': ('prepared', 'filter-windows'), 'sf8': ('skipped', 'normal-header')}),
    (FLIGHT_0348, 3048707, 5.749, {'sf8': ('prepared', 'prefix'), 'long': ('skipped', 'sf8-prefix')}),
])
def test_a_header_read_that_moves_the_placement_leaves_the_prefix_long_enough(flight, onset, cfo, forms):
    # VE3KPG-80 12-20 04:29Z: six of 18 slots moved by 3 to 33 samples between
    # the driver's capture and the preparation, and prepared nothing.
    assert prepared(receiver(cfo), flight, onset, cfo, short=33)[2] == forms


@pytest.mark.parametrize('spent, searched', [(.070, True), (.090, False)])
def test_an_unread_long_leaves_the_slot_its_answer(monkeypatch, spent, searched):
    # The slot has 100 ms of work; looking for a short in it takes 20 ms.
    now, calls = [0.], []
    monkeypatch.setattr(p4receiver, 'monotonic', lambda: now[0])
    rx = receiver(-.189)

    class Limits:
        def work_limit(self):
            return .100
        def publishable(self):
            return True
    rx.long_deadline = lambda *a, **kw: Limits()
    audio, origin, _ = prepared(rx, FLIGHT_0405, 53467972, -.189)
    rx._long_frontend_s = {'others': .020}
    monkeypatch.setattr(rx, '_normal_eligible', lambda: True)
    monkeypatch.setattr(rx, '_normal', lambda *a, **kw: calls.append(a))
    now[0] = spent
    assert read(rx, audio, origin) is None
    assert bool(calls) == searched


@pytest.mark.parametrize('cost, forms', [
    (.080, {'sf8': ('prepared', 'prefix'), 'long': ('skipped', 'sf8-prefix')}),
    (.120, {'sf8': ('skipped', 'budget'), 'long': ('skipped', 'budget')}),
])
def test_a_preparation_that_would_hold_the_key_is_left_for_behind_it(monkeypatch, cost, forms):
    # The slot has 100 ms of work left and no header to say which form it is.
    now = [0.]
    monkeypatch.setattr(p4receiver, 'monotonic', lambda: now[0])
    monkeypatch.setattr(P4Receiver, '_long_form', lambda *a: None)
    rx = receiver(5.749)

    class Limits:
        def work_limit(self):
            return .100
    rx.long_deadline = lambda *a, **kw: Limits()
    rx._long_frontend_s = {'sf8': cost, 'sf16': cost}
    assert prepared(rx, FLIGHT_0348, 3048707, 5.749)[2] == forms


def test_one_slow_preparation_does_not_stop_the_later_ones(monkeypatch):
    now = [0.]
    monkeypatch.setattr(p4receiver, 'monotonic', lambda: now[0])
    rx = receiver(0.)
    rx.clock = Clock(Expect.PACKET, FS, .33, 3.75, 0.)

    class Limits:
        def work_limit(self):
            return .100
    rx.long_deadline = lambda *a, **kw: Limits()
    rx._measured_frontend('sf16', .150)
    fits = []
    for _ in range(3):
        fits.append([rx._frontend_fits('sf16') for _ in range(2)])
        rx.clock.next_due += CYCLE
    assert fits == [[False, False], [False, False], [True, True]]
    # What it takes now replaces the slow one, and the least of those stands.
    rx._measured_frontend('sf16', .030)
    rx._measured_frontend('sf16', .040)
    assert rx._long_frontend_s['sf16'] == .030 and rx._frontend_fits('sf16')
    # A form that is slow every time is not taken for a fast one.
    rx._long_frontend_s['sf16'] = .110
    assert not rx._frontend_fits('sf16')
    rx.clock.next_due += CYCLE
    assert rx._frontend_fits('sf16')
    rx._measured_frontend('sf16', .110)
    assert not rx._frontend_fits('sf16')


@pytest.mark.parametrize('form', ('normal', 'sf8', 'sf16'))
def test_a_slot_without_the_early_stage_costs_the_whole_preparation(monkeypatch, form):
    now = [0.]
    monkeypatch.setattr(p4receiver, 'monotonic', lambda: now[0])
    rx = receiver(0.)
    rx.clock = Clock(Expect.PACKET, FS, .33, 3.75, 0.)
    part = 'spread' if form == 'sf16' else 'rows'

    def started(*a):
        now[0] += .040
        return {'lo': 0, part: {}}
    monkeypatch.setattr(p4receiver.p4oracle, 'begin_despread_long', started)
    monkeypatch.setattr(rx, '_convert_long_head', started)
    monkeypatch.setattr(rx, '_long_form', lambda *a: form)

    class Limits:
        def work_limit(self):
            return now[0]+.060
    rx.long_deadline = lambda *a, **kw: Limits()
    for _ in range(3):
        rx.prepare_long_head(np.zeros(8*FS), rx.clock.next_due-FS)
        rx._measured_frontend(form, .030)
        assert rx._frontend_fits(form)
        rx.clock.next_due += CYCLE
    # 30 ms after a 40 ms early stage is 70 ms without it, until measured.
    assert not rx._frontend_fits(form)
    rx._measured_frontend(form, .050)
    assert rx._frontend_fits(form)
    # The whole preparation's cost does not raise that of the rest.
    rx.clock.next_due += CYCLE
    rx.prepare_long_head(np.zeros(8*FS), rx.clock.next_due-FS)
    assert rx._frontend_cost(form) == .030


def test_a_slow_whole_preparation_recovers_between_slots_with_the_early_stage(monkeypatch):
    now = [0.]
    monkeypatch.setattr(p4receiver, 'monotonic', lambda: now[0])
    rx = receiver(0.)
    rx.clock = Clock(Expect.PACKET, FS, .33, 3.75, 0.)

    def started(*a):
        now[0] += .030
        return {'lo': 0, 'rows': {}}
    monkeypatch.setattr(rx, '_convert_long_head', started)
    monkeypatch.setattr(rx, '_long_form', lambda *a: 'sf8')

    class Limits:
        def work_limit(self):
            return now[0]+.080
    rx.long_deadline = lambda *a, **kw: Limits()
    rx._measured_frontend('sf8', .110)
    fits = []
    for early in (True, False)*4:
        rx.clock.next_due += CYCLE
        if early:
            rx.prepare_long_head(np.zeros(8*FS), rx.clock.next_due-FS)
        fits.append(rx._frontend_fits('sf8'))
        if fits[-1]:
            rx._measured_frontend('sf8', .030 if early else .050)
    assert fits == [False, False]+[True]*6
    assert rx._long_frontend_s == {'sf8': .050, ('sf8', 'head'): .030}


def test_a_slot_skipped_for_time_is_read_behind_the_key():
    rx = receiver(1.837)
    onset = 21698615

    class Limits:
        def work_limit(self):
            return p4receiver.monotonic()-.001
        def publishable(self):
            return False
    rx.long_deadline = lambda *a, **kw: Limits()
    rx._long_frontend_s = {'sf8': .010, 'sf16': .010}
    audio, origin, forms = prepared(rx, FLIGHT_0452, onset, 1.837)
    assert forms['sf8'] == ('skipped', 'budget')
    assert read(rx, audio, origin) is None
    records = [r for _ in range(3) for r in rx.refine(deadline=p4receiver.monotonic()+30)]
    late, = {r.observation.frame.status.byte for r in records if r.observation.frame is not None}
    assert late == 0x63 and all(r.observation.late_decode for r in records)


def test_a_repeat_recut_at_another_level_still_prepares_both_forms(monkeypatch):
    # The SL4 packet at 93.418 is repeated at 97.168 as SL3. Its header says
    # only that it repeats, so the last level named cannot rule SF16 out.
    rx = receiver(-8.24)
    audio, origin, _ = prepared(rx, FLIGHT_0711, 4484080, -8.24)
    assert read(rx, audio, origin).status.byte == 0x60
    audio, origin, forms = prepared(rx, FLIGHT_0711, 4664080, -8.24)
    assert forms == {'sf8': ('prepared', 'prefix'), 'long': ('prepared', 'prefix')}
    assert read(rx, audio, origin).status.byte == 0x60
    # The new packet at 100.920 names SL3: its read owes SF8 nothing.
    audio, origin, forms = prepared(rx, FLIGHT_0711, 4844168, -8.24)
    assert forms == {'long': ('prepared', 'prefix'), 'sf8': ('skipped', 'sf16-prefix')}
    monkeypatch.setattr(rx, '_recover_sf8', None)
    assert read(rx, audio, origin).status.byte == 0x61
