# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike.onair import _p4_link_due
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import Kind
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_flights_1211 import keyed
from hfmodem.tests.shrike.test_p4_grant_raster_1213 import granted
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import BASE, FS
from hfmodem.tests.shrike.test_p4turn import body, machine

NAME = 'ws8eoc-80-1213-0110'
CAPTURE = 'onair-20261213T011005795575Z-601bf50e-94c0-47b4-96b4-27778d299f17'


def n(seconds):
    return round(seconds * FS)


def receiving():
    m, _ = machine(role='irs', breakin='stock', answer_offset=.925,
                   long_answer_offset=3.425)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.clock = Clock(Expect.PACKET, n(10), .330, 1.25, 0.)
    return m, rx


def announcement(m, rx, onset, value=60, header='A', late=False):
    obs = Observation(Kind.SHORT, FS, 0, onset, onset, .76, 0., .7,
                      value=value, header=header, placed=True, walsh_peak=62)
    result = []
    rx._emit(obs, result)
    due = onset + n(.925)
    now = due - m.lead + n(.015) if late else onset + n(.8)
    for reg in result:
        m.observe(reg, now=now)
    if late:
        m.silence(now, answer_due=due)
    return m.decide(now if late else due - m.lead)


def key(m, rx):
    sent = m.keyed()
    rx.note_emission(Emission(sent.kind, Role.IRS, sent.stream_sample, .244,
                             current_slot=sent.current_slot, word=sent.word))
    return sent


@pytest.mark.parametrize('register', ['X27', 'V27', 'T27'])
@pytest.mark.parametrize('header', ['A', 'B', '?'])
@pytest.mark.parametrize('late', [False, True])
def test_row36_a_decoded_announcing_short_draws_u27(register, header, late):
    m, rx = receiving()
    m._register = register
    p = announcement(m, rx, n(10), header=header, late=late)
    assert (p.kind, p.word, p.stream_sample) == (Kind.WORD, 'U27', n(10.925))
    assert p.current_slot == n(10)


@pytest.mark.parametrize('value,step', [(48, 1.25), (53, 1.256), (59, 1.25), (60, 1.25)])
@pytest.mark.parametrize('decoded', [False, True])
def test_row04_after_our_u27_the_announced_long_is_awaited_and_answered_at_3425ms(value, step, decoded):
    m, rx = receiving()
    announcement(m, rx, n(10), value)
    assert key(m, rx).word == 'U27'
    onset = n(10 + step)
    assert (rx.clock.expects, rx.clock.next_due, rx.clock.cycle_s) == (Expect.PACKET, onset, 3.75)
    assert m.decide(onset + n(.925) - m.lead) is None
    assert m.decide(onset + n(2.175) - m.lead) is None
    kind = Kind.CHIRP if value == 53 else Kind.LONG
    if decoded:
        result = []
        rx._emit(replace(body(onset).observation, kind=kind), result)
        for reg in result:
            m.observe(reg, now=onset + n(3.3))
    due = _p4_link_due(m, {}, rx.clock.next_due, 3.425, onset, m.lead, False)
    assert due == onset + n(3.425)
    m.silence(due - m.lead, answer_due=due)
    p = m.decide(due - m.lead)
    assert (p.kind, p.word, p.stream_sample) == (Kind.WORD, 'X27' if decoded else 'U27', due)
    key(m, rx)
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset + n(3.75), 3.75)


def test_k4msu_0557_v60_copies_count_once_per_slot_on_one_announcement():
    m, rx = receiving()
    first = n(33.511)
    announcement(m, rx, first)
    assert key(m, rx).word == 'U27'
    phase = m._announced_phase
    assert phase is not None
    for i in range(1, 6):
        at = first + i * n(1.25)
        field = dict(first_chip=at, p4_value=60, p4_hdr='?' if i == 4 else 'B',
                     p4_walsh_peak=64, coherence=.7)
        onset = None if at == rx.clock.next_due else at
        with patch('hfmodem.shrike.p4receiver.p4oracle.robust_at', return_value=field):
            reg, = rx.read_repeat_short([], 0, onset=onset)
            assert rx.read_repeat_short([], 0, onset=onset) == []
        m.observe(reg, now=at + n(.8))
        assert m._announced_phase == phase
        if i == 3:
            due = at + n(.925)
            m.silence(due - m.lead, answer_due=due)
            assert key(m, rx).word == 'U27'
    copies = [e for e in m.link_events if e['event'] == 'peer-control-no-progress']
    assert [(e['at'], e['value'], e['header'], e['copies']) for e in copies] == [
        (first + i * n(1.25), 60, header, i + 1) for i, header in enumerate('ABBBBB')]


def test_row04_a_repeated_announcement_preserves_the_long_answer_slot():
    # Class B, rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
    # K4MSU-80 12:52Z and WS8EOC-40 14:23Z retain the 3.750 raster.
    m, rx = receiving()
    announcement(m, rx, n(10))
    key(m, rx)
    onset = rx.clock.next_due
    assert announcement(m, rx, onset, header='B') is None
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset, 3.75)
    due = onset + n(3.425)
    m.silence(due-m.lead, answer_due=due)
    assert m.decide(due-m.lead).word == 'U27'
    key(m, rx)
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset+n(3.75), 3.75)


@pytest.mark.parametrize('step', [1.25, 2.5])
@pytest.mark.parametrize('value', [13, 48])
@pytest.mark.parametrize('header,peak,coherence', [('A', 48, .25), ('B', 62, .7), ('B', 64, .20)])
def test_row04_a_short_read_inside_the_awaited_long_span_returns_to_the_short_raster(step, value, header, peak, coherence):
    m, rx = receiving()
    announcement(m, rx, n(10))
    key(m, rx)
    onset = rx.clock.next_due
    assert m.decide(onset + n(.925) - m.lead) is None
    short = onset + n(step)
    field = dict(first_chip=short, p4_value=value, p4_hdr=header,
                 p4_walsh_peak=24, coherence=.243)
    with patch('hfmodem.shrike.p4receiver.p4oracle.robust_at', return_value=field):
        assert rx.read_repeat_short([], 0, onset=short) == []
        assert (rx.clock.next_due, rx.clock.cycle_s) == (onset, 3.75)
        field.update(p4_walsh_peak=peak, coherence=coherence)
        for reg in rx.read_repeat_short([], 0, onset=short):
            m.observe(reg, now=short + n(.810))
    assert (rx.clock.next_due, rx.clock.cycle_s) == (short, 1.25)
    due = _p4_link_due(m, {}, short, .925, short, m.lead, False)
    p = m.decide(due - m.lead)
    assert (p.word, p.stream_sample, p.current_slot) == ('U27' if value >= 48 else 'X27', short + n(.925), short)
    key(m, rx)
    assert (rx.clock.next_due, rx.clock.cycle_s) == (
        short + n(1.25), 3.75 if value >= 48 else 1.25)


def assert_keys_clear_of_packets(rx, packets):
    assert all(e.stream_sample + n(e.duration_s) <= start or end <= e.stream_sample
               for e in rx.emissions for start, end in packets)


def test_row04_a_new_announcement_rearms_but_its_repeat_keeps_the_long_wait():
    # Class B, rows 4/35b/36, rule 1: the 12-12 gateway repeat
    # sequences retain U27 and leave intervening short slots unkeyed.
    m, rx = receiving()
    assert announcement(m, rx, n(10)).word == 'U27'
    key(m, rx)
    assert announcement(m, rx, n(11.25), header='B') is None
    assert rx.clock.cycle_s == 3.75
    assert announcement(m, rx, n(12.5), 61).word == 'U27'
    assert key(m, rx).stream_sample == n(13.425)
    onset = n(13.75)
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset, 3.75)
    for offset in (.925, 2.175):
        assert m.decide(onset + n(offset) - m.lead) is None
    due = _p4_link_due(m, {}, onset, 3.425, onset, m.lead, False)
    assert due == n(17.175)
    m.silence(due - m.lead, answer_due=due)
    p = m.decide(due - m.lead)
    assert (p.word, p.stream_sample, p.current_slot_accepted) == ('U27', due, False)
    key(m, rx)
    assert [e.stream_sample for e in rx.emissions] == [n(s) for s in (10.925, 13.425, 17.175)]
    assert_keys_clear_of_packets(rx, [(n(s), n(s + .76)) for s in (10, 11.25, 12.5)]
                                + [(onset, onset + n(3.28))])


@pytest.mark.parametrize('header,peak,coherence', [
    ('?', 62, .7), ('?', 64, .7), ('A', 46, .7), ('B', 62, .249),
    ('B', 64, .199),
])
def test_row04_a_headerless_short_inside_the_awaited_long_does_not_end_the_wait(header, peak, coherence):
    # Row 4/rule 1 reserves the long until a whole short is read; a Walsh
    # identification without its header cannot establish a clear short slot.
    m, rx = receiving()
    announcement(m, rx, n(10))
    key(m, rx)
    onset = rx.clock.next_due
    observations = list(rx.observations)
    field = dict(first_chip=n(12.5), p4_value=13, p4_hdr=header,
                 p4_walsh_peak=peak, coherence=coherence)
    with patch('hfmodem.shrike.p4receiver.p4oracle.robust_at', return_value=field):
        assert rx.read_repeat_short([], 0, onset=n(12.5)) == []
    assert rx.observations == observations
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset, 3.75)
    for offset in (.925, 2.175):
        assert m.decide(onset + n(offset) - m.lead) is None
    due = _p4_link_due(m, {}, onset, 3.425, onset, m.lead, False)
    assert due == onset + n(3.425)
    m.silence(due - m.lead, answer_due=due)
    p = m.decide(due - m.lead)
    assert (p.word, p.stream_sample, p.current_slot_accepted) == ('U27', due, False)
    key(m, rx)
    assert [e.stream_sample for e in rx.emissions] == [n(10.925), due]
    assert_keys_clear_of_packets(rx, [(n(10), n(10.76)), (onset, onset + n(3.28))])


def test_row37_repeated_announcements_retain_u27_in_owned_slots():
    # Class B, rows 35b/36: VE3KPG-40 12-12 19:39Z, K4MSU-80
    # 12:52Z and WS8EOC-40 14:23Z retain U27, eight answers in four runs.
    m, rx = receiving()
    m._register = 'U27'
    assert announcement(m, rx, n(10), header='B').word == 'U27'
    key(m, rx)
    assert announcement(m, rx, n(11.25)) is None
    assert announcement(m, rx, n(13.75), header='B').word == 'U27'



def test_row04_a_granted_peer_awaits_its_announced_long_after_our_u27():
    m, rx, request = granted()
    onset = request + n(1.25)
    assert announcement(m, rx, onset).word == 'U27'
    key(m, rx)
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset + n(1.25), 3.75)
    due = _p4_link_due(m, {}, rx.clock.next_due, 3.425, rx.clock.next_due, m.lead, False)
    assert due == onset + n(1.25 + 3.425)
    m.silence(due - m.lead, answer_due=due)
    assert m.decide(due - m.lead).word == 'U27'
    key(m, rx)
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset + n(5), 3.75)


@cache
def flown():
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(flights.CAPTURES, {NAME: CAPTURE}), \
            patch.dict(owed.FLIGHTS, {NAME: 48}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        return owed.replay(NAME, BASE, queue=())


@pytest.mark.slow
def test_row04_ws8eoc_0110_no_key_inside_the_announced_sl3_long():
    # Row 36 first changes our 34.436 X27 to U27. The open-loop tape repeats
    # v60 until its first SL3 at 43.511; row 4/rule 1 still protects that span.
    # Later gateway packets answer the flight's old keys, so stop at this long.
    probe = flown()
    sent = keyed(probe)
    assert any(at == pytest.approx(34.436, abs=.005) and e['word'] == 'U27'
               for at, e in sent)
    assert not [e for e in probe.emissions
                if e['audio_start'] < n(46.80) and e['audio_end'] > n(43.511)]
    assert any(at == pytest.approx(46.936, abs=.005) and e['kind'] == Kind.WORD
               for at, e in sent)
