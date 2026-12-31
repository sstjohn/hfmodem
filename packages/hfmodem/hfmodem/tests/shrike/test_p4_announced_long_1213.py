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


def station(monkeypatch, samples):
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx

    stream = Stream(samples)
    stream.transmit = True
    stream.wall = 0
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.key_notice, stream._blk, stream.tx_latency_n = n(.060), 128, n(.007)
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .040
    tx.p4_probe.emissions.clear()
    opts = tx.p4_link_options
    opts.p4_link_timeout = len(samples)/FS
    opts.p4_answer_offset, opts.p4_long_answer_offset = .925, 3.425
    opts.p4_breakin, opts.p4_data = 'stock', 'long'
    opts.tx_timing_plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay',
        'generic', 336, 0, False, 30., 1440, 'replay lead', '', '', 7.)
    rx = tx.sessrx.p4
    rx.cfo_hz = 0.
    rx.expect_peer_packets(FS)

    def charge(obj, name, ms):
        method = getattr(obj, name)
        def run(*a, **kw):
            result = method(*a, **kw)
            stream.wall = stream.sample_now() + round(ms*FS/1000)
            return result
        monkeypatch.setattr(obj, name, run)

    return stream, tx, rx, charge


def run_station(stream, tx):
    from contextlib import ExitStack
    from hfmodem.shrike import onair

    with ExitStack() as stack:
        flights.declared(stack, stream)
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            0, n(1.25), 0, packet_n=36000, cs_n=12000, d_max_n=4800), role='irs')
    return tx.p4_probe


def seed_receiver(monkeypatch, rx, slot):
    from hfmodem.shrike import p4turn

    rx.clock.slack_s = .035
    rx._had_irs_emission = True
    rx.peer_onset = FS-n(1.25)
    initialize = p4turn.P4Turn.__init__

    def seed(turn, *args, **kwargs):
        initialize(turn, *args, **kwargs)
        turn._open_receive_epoch(0)
        if slot == 'breakin':
            turn._next = p4turn.Proposal(Kind.BODY, n(.075), status=0x40,
                                         state=p4turn.State.IRS_BREAKIN)
        else:
            turn._next = p4turn.Proposal(Kind.WORD, n(.675), word='V27',
                                         state=p4turn.State.IRS_ANSWER)
        turn.keyed()
        if slot in ('breakin', 'control'):
            turn.peer_watch = p4turn.PeerWatch(rx.peer_onset, n(1.25), 0., 1)
            rx.sync_peer_watch(turn.peer_watch)

    monkeypatch.setattr(p4turn.P4Turn, '__init__', seed)


@pytest.mark.parametrize('slot', ['normal', 'breakin', 'control', 'unread-body'])
def test_short_answer_precedes_recovery(monkeypatch, slot):
    import numpy as np
    from hfmodem.shrike import p4breakintx, p4hold, p4robusttx, p4shorttx

    samples = np.zeros(n(2.22), np.float32)
    data = bytes(range(40))
    if slot == 'normal':
        packet = p4shorttx.short_packet(data, 0)
    elif slot == 'control':
        packet = p4robusttx.robust_short(13)
    else:
        packet = p4breakintx.changeover_packet(b'', 0x40, word_render='stock')
        if slot == 'unread-body':
            packet[n(.32):] = 0
    samples[FS:FS+len(packet)] = packet
    stream, tx, rx, charge = station(monkeypatch, samples)
    seed_receiver(monkeypatch, rx, slot)
    charge(stream, 'take_until', 5)
    charge(rx, 'prepare_packet', 20)
    charge(rx, 'read_partial', 24 if slot != 'control' else 40)
    charge(rx, 'read_window', 85)
    decode = p4hold.BreakinHold._decode_normal
    attempts = []

    def recover(hold, scores, *, iterations):
        if iterations == 1:
            hold._normal_crc_valid = False
            return None
        attempts.append(bool(tx.slots_used))
        stream.wall = stream.sample_now()+n(.820)
        return decode(hold, scores, iterations=iterations)

    monkeypatch.setattr(p4hold.BreakinHold, '_decode_normal', recover)
    probe = run_station(stream, tx)
    decision, = [e for e in probe.link_events if e['event'] == 'Decision']
    assert decision['now_sample'] <= decision['planning_at']
    sent, = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert abs(sent['at']-n(1.925)) < n(.002)
    assert not [e for e in probe.link_events if e['event'] == 'Refused']
    frames = [h for h in probe.heard if h.get('crc_ok')]
    if slot == 'normal':
        assert attempts == [True]
        assert [h['data'] for h in frames] == [data.hex()]
    if slot == 'unread-body':
        assert not frames
    if slot == 'control':
        assert sent['word'] == 'X27'
    if slot == 'breakin':
        assert [h['status'] for h in frames] == [0x40]


def test_failed_first_body_pass_retains_the_checked_bytes_after_keying(monkeypatch):
    import numpy as np
    from hfmodem.shrike import p4breakin, p4breakintx

    data = bytes(range(31))
    samples = np.zeros(n(2.22), np.float32)
    packet = p4breakintx.changeover_packet(data, 0, word_render='stock')
    samples[FS:FS+len(packet)] = packet
    stream, tx, rx, charge = station(monkeypatch, samples)
    seed_receiver(monkeypatch, rx, 'unread-body')
    charge(stream, 'take_until', 5)
    charge(rx, 'read_window', 85)
    decode = p4breakin.decode_scores
    calls = []

    def recover(scores, *, iterations=8):
        calls.append((iterations, bool(tx.slots_used)))
        if iterations > 1:
            return decode(scores, iterations=iterations)

    monkeypatch.setattr(p4breakin, 'decode_scores', recover)
    probe = run_station(stream, tx)
    assert calls == [(1, False), (8, True)]
    assert [h['data'] for h in probe.heard if h.get('crc_ok')] == [data.hex()]
    decision, = [e for e in probe.link_events if e['event'] == 'Decision']
    assert decision['now_sample'] <= decision['planning_at']


def test_ws8eoc_short_answers_keep_their_deadlines(monkeypatch):
    """12-30 15:01Z. Ten v13, then v49 with three copies per announced slot."""
    import numpy as np
    from hfmodem.shrike import p4oracle, p4robusttx

    controls = [13]*10 + [49]*34
    samples = np.zeros(n(1.25*len(controls) + .95), np.float32)
    for i, value in enumerate(controls):
        start = FS + i*n(1.25)
        packet = p4robusttx.robust_short(value, 'A' if i in (0, 10) else 'B')
        samples[start:start+len(packet)] = packet

    stream, tx, rx, charge = station(monkeypatch, samples)
    # Station capture lag and split of the 33.5 ms short read. Both the
    # full bracket and the tracked repeat get the full field allowance.
    charge(stream, 'take_until', 5)
    charge(rx, 'prepare_packet', 12)
    charge(rx, 'read_partial', 1.5)
    charge(p4oracle, 'tracked_short', 24)
    charge(p4oracle, 'robust_at', 24)
    charge(rx, 'read_window', 17.3)
    charge(rx, 'read_turn_word', 44.6)
    charge(rx, 'prepare_sf8', 96.1)
    run_station(stream, tx)
    events = tx.p4_probe.link_events
    decisions = [e for e in events if e['event'] == 'Decision']
    sent = [e for e in events if e['event'] == 'Keyed']
    assert not [e for e in events if e['event'] in ('Refused', 'slot-fault')]
    assert [e['word'] for e in sent] == ['X27']*10 + ['U27']*12
    assert len(decisions) == len(sent)
    for decision, key, i in zip(decisions, sent, [*range(10), *range(10, len(controls), 3)]):
        assert decision['now_sample'] <= decision['planning_at']
        assert abs(key['at'] - n(1.925 + i*1.25)) < n(.002)
        assert not {'read_window', 'read_turn_word', 'sf8_prepare'} & decision['work_ms'].keys()


def test_tracked_short_requires_the_current_header_value_and_coherence():
    import numpy as np
    from hfmodem.shrike import p4oracle, p4robusttx

    def packet(value, header):
        field = p4robusttx.robust_short(value, header)
        audio = np.zeros(FS)
        audio[n(.1):n(.1)+len(field)] = field
        return audio

    at = n(.1)
    assert p4oracle.tracked_short(packet(49, 'A'), FS, at, 0., 49) is None
    assert p4oracle.tracked_short(packet(13, 'B'), FS, at, 0., 49) is None
    assert p4oracle.tracked_short(np.zeros(FS), FS, at, 0., 49) is None
    copy = packet(49, 'B')
    assert p4oracle.tracked_short(copy[:n(.85)], FS, at, 0., 49) is None
    copy += .8 * np.sin(2*np.pi*2250*np.arange(FS)/FS)
    field = p4oracle.tracked_short(copy, FS, at, 0., 49)
    assert (field['p4_hdr'], field['p4_value'], field['p4_walsh_peak']) == ('B', 49, 64)


def test_prepared_y27_still_requires_a_complete_checked_body():
    import numpy as np
    from hfmodem.shrike import p4breakintx

    data = bytes(range(31))
    packet = p4breakintx.changeover_packet(data, 0, word_render='stock')
    for intact in (True, False):
        audio = np.zeros(2*FS)
        audio[FS:FS+len(packet)] = packet
        if not intact:
            audio[FS+n(.32):] = 0
        rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=0.)
        rx.enable_hold()
        rx.expect_peer_packets(FS)
        rx.clock.slack_s = .035
        early = FS+n(.400)
        prepared = rx.prepare_packet(audio[:early], 0)
        rx.read_partial(audio[:early], 0, deadline=early, packet_head=prepared)
        head = rx.prepare_body(audio[:early], 0)
        assert head.word == 'Y27' and not head.provisional
        assert not any(o.frame for o in rx.observations)
        end = head.stream_sample+n(.805)
        rx.read_window(audio[n(.2):end], n(.2), whole=True, body_head=head)
        frames = [o.frame.data for o in rx.observations if o.frame]
        assert frames == ([data] if intact else [])


@pytest.mark.parametrize('level', [5, 6])
@pytest.mark.parametrize('changed', [False, True])
def test_prepared_normal_keeps_the_complete_frames_and_rejects_stale_samples(level, changed):
    import numpy as np
    from hfmodem.shrike import p4shorttx

    data = bytes(range(40 if level == 5 else 84))
    packet = p4shorttx.short_packet(data, 0, speedlevel=level)
    audio = np.zeros(2*FS)
    audio[FS:FS+len(packet)] = packet
    rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=0.)
    rx.enable_hold()
    rx.expect_peer_packets(FS)
    rx._had_irs_emission = True
    rx.peer_onset = FS-n(1.25)
    rx.clock.slack_s = .035
    prefix = audio[:FS+n(.700)].copy()
    if changed:
        prefix[FS:FS+n(.400)] = 0
    rx.prepare_normal_short(prefix, 0)
    assert not rx.observations
    records = rx.read_partial(audio, 0, deadline=FS+n(.810))
    normal, = (r.observation for r in records if r.observation.kind == Kind.NORMAL)
    assert normal.frame.data == data
    assert normal.frame.status.byte == 0
    assert rx._short_prefix is None


def test_failed_normal_pass_uses_the_time_left_before_keying(monkeypatch):
    import numpy as np
    from hfmodem.shrike import p4hold, p4shorttx

    samples = np.zeros(n(2.22), np.float32)
    data = bytes(range(40))
    packet = p4shorttx.short_packet(data, 0)
    samples[FS:FS+len(packet)] = packet
    stream, tx, rx, charge = station(monkeypatch, samples)
    seed_receiver(monkeypatch, rx, 'normal')
    charge(stream, 'take_until', 5)
    charge(rx, 'read_partial', 4)
    decode = p4hold.BreakinHold._decode_normal
    attempts = []

    def recover(hold, scores, *, iterations):
        attempts.append((iterations, bool(tx.slots_used)))
        stream.wall = stream.sample_now()+n(.001*iterations)
        if iterations == 1:
            hold._normal_crc_valid = False
            return None
        return decode(hold, scores, iterations=iterations)

    monkeypatch.setattr(p4hold.BreakinHold, '_decode_normal', recover)
    probe = run_station(stream, tx)
    assert attempts == [(1, False), (8, False)]
    decision, = [e for e in probe.link_events if e['event'] == 'Decision']
    assert decision['now_sample'] <= decision['planning_at']
    sent, = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert sent['current_slot_accepted']
    assert [h['data'] for h in probe.heard if h.get('crc_ok')] == [data.hex()]
