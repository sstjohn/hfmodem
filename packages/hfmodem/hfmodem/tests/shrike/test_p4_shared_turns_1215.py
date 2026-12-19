# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4host, p4oracle
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.shrike import test_p4_ws8eoc_0048_1216 as w00
from hfmodem.tests.shrike import test_p4_ws8eoc_0524_1216 as w05
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, preset
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4turn import FS, machine


@cache
def packet(flight, at, kind):
    probe, audio, _ = (w00 if flight == 'w00' else w05).recording()
    cfo = min(probe['heard'], key=lambda h: abs(h['onset_sample'] - at))['cfo_hz']
    if kind == Kind.SHORT:
        origin = at - n(.1)
        field = p4oracle.robust_at(audio[origin:at+n(.85)], FS, .1, cfo)
        assert field['first_chip'] is not None and field['p4_hdr'] in ('A', 'B')
        obs = Observation(kind, FS, origin, field['first_chip'], at, .76, cfo,
            field['coherence'], value=field['p4_value'], header=field['p4_hdr'],
            walsh_peak=field['p4_walsh_peak'], placed=True)
    else:
        obs = decode(audio, at, kind, cfo)
    return replace(obs, stream_sample=at)


def receive(turn, obs, *, now=None, responds_to=None):
    turn.observe(RegisteredObservation(obs, Registered.ENRICHED if obs.kind == Kind.BODY
                                      else Registered.NEW, responds_to=responds_to),
                 now=obs.stream_sample+n(.81 if obs.kind == Kind.BODY else
                     3.28 if obs.kind == Kind.LONG else .8) if now is None else now)


def receiver():
    turn, queue = machine(role='irs', data='long', normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    turn._open_receive_epoch(0)
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *a: None)
    return turn, queue, delivered


def key_answer(turn, obs, *, now=None):
    due = obs.stream_sample+n(3.425 if obs.kind == Kind.LONG else .925)
    chosen = turn.decide(max(due-turn.lead, now or 0))
    if chosen is None:
        chosen = turn.held_answer(due)
    assert chosen is not None and chosen.stream_sample == due
    turn._next = chosen
    return turn.keyed()


def test_w05_measured_body_retires_the_old_raster_and_protects_its_next_body():
    # Rule 1 / W05 05:24Z 6,930,722: neither an old V27 nor a late
    # taking X27 may key inside the Y27 body at 6,915,072.
    turn, queue, delivered = receiver()
    old = packet('w05', 6795085, Kind.BODY)
    assert source_payload(old.frame.status, old.frame.data) == b''
    receive(turn, old, now=6851991)
    assert turn.peer_phase.onset == old.stream_sample
    turn._next = Proposal(Kind.WORD, 6870722, word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    head = read_word(w05.recording()[1], 6915072, old.cfo_hz)
    assert head.word == 'Y27'
    turn.observe(RegisteredObservation(head, Registered.NEW), now=6930000)
    stale = Proposal(Kind.WORD, 6930722, word='V27', state=State.IRS_ANSWER)
    assert not turn.peer_packet_fits(stale, n(.244))
    assert not turn.peer_span_fits(stale, n(.244), n(.1))
    answer = turn.held_answer(head.stream_sample+n(.925))
    assert answer.stream_sample == head.stream_sample+n(.925)
    assert turn.peer_packet_fits(answer, n(.244))
    turn._next = answer
    turn.keyed()
    repeat = packet('w05', 6975113, Kind.BODY)
    receive(turn, repeat)
    assert key_answer(turn, repeat).stream_sample == 7019513
    assert not delivered and queue.tx_acked_bytes == 0


def test_w05_taken_v45_b_keeps_its_word_and_new_v12_still_changes_it():
    # Rows 33/35b / W05 05:24Z: both recorded v45/B copies identify
    # one short packet; the following v12 is a distinct idle rung.
    turn, queue, delivered = receiver()
    turn._register = 'X27'
    words = []
    for at in (7095093, 7155083, 7215105):
        obs = packet('w05', at, Kind.SHORT)
        assert (obs.value, obs.header) == ((12, 'A') if at == 7215105 else (45, 'B'))
        receive(turn, obs)
        words.append(key_answer(turn, obs).word)
    assert words == ['V27', 'V27', 'X27']
    assert queue.tx_acked_bytes == 0 and not delivered


@pytest.mark.parametrize('last,packet_at,at,word', [
    (6750722, 6766322, 6795085, 'Y27'),
    (7319505, 7335105, 7363877, 'V27'),
])
def test_w05_answer_phase_acquires_the_body_head_and_still_reads_v27(last, packet_at, at, word):
    # Rules 1/6, row 46 / W05 05:24Z: the off-packet answer phase
    # carries a Y27 body as well as the later bare V27 receiver run.
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    cfo = packet('w05', 6795085, Kind.BODY).cfo_hz
    rx.cfo_hz = cfo
    rx.note_emission(Emission(Kind.WORD, Role.IRS, last, .244, word='V27',
                              current_slot_accepted=False))
    rx.clock = Clock(Expect.PACKET, packet_at, .325, 1.25, cfo)
    origin = last+n(.244)
    regs = rx.read_turn_word(w05.recording()[1][origin:at+n(.28)], origin)
    obs, = [r.observation for r in regs if r.outcome != Registered.DUPLICATE]
    assert obs.word == word
    assert obs.stream_sample/FS == pytest.approx(at/FS, abs=3/FS)
    assert rx.clock.expects == Expect.WORD
    if word == 'Y27':
        assert rx.pending_body is not None and obs.frame is None


def test_w05_driver_moves_the_body_horizon_before_selecting_an_answer():
    # Rule 1 / W05 05:24Z base replay: 6,795,085 replaces the old
    # packet clock; neither 6,930,722 nor 6,990,722 is a body answer slot.
    probe, audio, _ = w05.recording()
    run, init = onair._run_p4_link, P4Turn.__init__
    first, end = 6750722, 7480000
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic',
                        336, 0, False, 30., n(.030), 'replay lead', '', '', 7.)
    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:end]
        stream.pos = stream.wall = first+11621
        stream.key_notice = 1476
        tx.p4_probe.emissions = [dict(audio_start=first, audio_end=first+11621,
            kind=Kind.WORD, word='V27', value=None)]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        cfo = packet('w05', 6795085, Kind.BODY).cfo_hz
        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            turn._open_receive_epoch(0)
            turn._acked_data = True
            turn._next = Proposal(Kind.WORD, first, word='V27', state=State.IRS_ANSWER,
                purpose='repeat-request', current_slot_accepted=False)
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, first, 11621/FS, word='V27',
                                      current_slot_accepted=False))
            rx.cfo_hz = cfo
            rx.clock = Clock(Expect.PACKET, 6766322, .325, 1.25, cfo)
        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)
    with patch.dict(flights.CAPTURES, {'ts1-w05': str(w05.COPIED/w05.RECORD)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: [
                (e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('ts1-w05', queue=(), p4_breakin='stock',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed']
    head = next(o for o in replay.heard if o.get('word') == 'Y27' and not o['provisional'])
    assert head['onset_sample']/FS == pytest.approx(6795085/FS, abs=3/FS)
    assert keys[0]['at'] == head['onset_sample']+n(.925)
    assert not [e for e in keys if e['at'] in (6930722, 6990722)]
    taken = [e for e in keys if 7095093 < e['at'] < 7215105]
    assert [(e['at'], e['word']) for e in taken] == [(7139493, 'V27'), (7199483, 'V27')]
    shorts = [e for e in keys if e['kind'] == Kind.SHORT]
    assert [(e['at'], e['value'], e['header']) for e in shorts] == [
        (7379505, 13, 'A'), (7439505, 13, 'B')]
    assert not [e for e in keys if e['kind'] == Kind.BODY]
    assert not [e for e in replay.link_events if e['event'] == 'slot-fault']


def test_w05_receiver_v27_run_enters_idle_sender_without_an_empty_request():
    # Row 46 / W05 05:24Z 7,303,863/7,363,877: the peer already
    # receives; another Y27 body would manufacture a request crossing.
    turn, queue, delivered = receiver()
    control = packet('w05', 7215105, Kind.SHORT)
    receive(turn, control)
    last = key_answer(turn, control)
    for index, at in enumerate((7303863, 7363877)):
        if index:
            turn._next = turn._held_proposal(last.stream_sample+n(1.25))
            turn.keyed()
        word = read_word(w05.recording()[1], at, control.cfo_hz)
        assert word.word == 'V27'
        turn.observe(RegisteredObservation(word, Registered.NEW), now=at+n(.245))
    chosen = turn._next
    assert (chosen.kind, chosen.value, chosen.header) == (Kind.SHORT, 13, 'A')
    assert chosen.stream_sample == 7379505
    assert turn._held_answer is None and turn._deferred is None
    assert queue.tx_acked_bytes == 0 and not delivered
    turn.keyed()
    held = read_word(w05.recording()[1], 7423888, control.cfo_hz)
    turn.observe(RegisteredObservation(held, Registered.NEW, responds_to=chosen.stream_sample),
                 now=held.stream_sample+n(.245))
    again = turn._next
    assert (again.kind, again.value, again.header, again.stream_sample) == (
        Kind.SHORT, 13, 'B', 7439505)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('charged', [False, True])
def test_w00_granted_pm_body_gets_x27_with_timely_or_charged_read(charged):
    # Rows 22/26/33/35b / W00 00:48Z: the previous V27 grants the
    # peer's turn; its new PM source must be admitted and taken with X27.
    turn, queue, delivered = receiver()
    turn._close_receive_epoch('local acquisition', preserve_source=True)
    turn._next = Proposal(Kind.WORD, 5850433, word='V27', state=State.IRS_ANSWER,
                          purpose='peer-grant', current_slot=5806033)
    turn.keyed()
    assert turn._receive_active
    body = packet('w00', 5866027, Kind.BODY)
    now = 5906932 if charged else 5904907
    receive(turn, body, now=now, responds_to=5850433)
    first = key_answer(turn, body, now=now)
    assert first.word == 'X27' and first.accepted_target == body.stream_sample
    assert b''.join(delivered) == b';PM: W9SSJ 69NWV6236KKU 1698 sa'
    assert queue.tx_acked_bytes == 0


def test_w00_current_sl3_offer_supersedes_the_late_pm_ack():
    # Rows 33/34/43 / W00 00:48Z: the next c3 offer owns 6,810,420;
    # an old c2 ACK cannot be spent two long cycles later at 6,990,397.
    turn, queue, delivered = receiver()
    turn._register = 'U27'
    late = replace(packet('w00', 6465997, Kind.LONG), late_decode=True)
    receive(turn, late, now=6642616)
    assert turn._deferred is not None
    offer = packet('w00', 6646020, Kind.LONG)
    assert offer.frame.status.byte == 0x43
    receive(turn, offer, now=6807300)
    chosen = key_answer(turn, offer)
    assert (chosen.kind, chosen.status, chosen.stream_sample) == (Kind.BODY, 0x40, 6810420)
    assert turn._deferred is None
    assert b''.join(delivered) == w00.source_payload(late.frame.status, late.frame.data)
    assert queue.tx_acked_bytes == 0


def test_w00_long_horizon_reads_each_receiver_word_before_recovering_the_turn():
    # Row 46 / W00 00:48Z: all three V27s are complete before
    # 6,990,397; selecting only the final one loses the receiver run.
    _, audio, _ = w00.recording()
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, 6826090, .33, 3.75, -3.)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, 6630490, .244, word='U27'))
    rx.clock = Clock(Expect.PACKET, 6826090, .33, 3.75, -3.)
    regs = rx.read_repeat_answer(audio[6800000:6989800], 6800000)
    words = [r.observation for r in regs]
    assert len(words) == 3 and [o.word for o in words] == ['V27']*3
    assert [o.stream_sample/FS for o in words] == pytest.approx(
        [at/FS for at in (6854807, 6914782, 6974817)], abs=5/FS)
    turn, queue, delivered = receiver()
    queue.on_host_data(b';FW: W9SSJ\r')
    turn._next = Proposal(Kind.WORD, 6630490, word='U27', state=State.IRS_ANSWER)
    turn.keyed()
    for reg in regs:
        turn.observe(reg, now=reg.observation.stream_sample+n(.28))
    assert turn._next.kind == Kind.SHORT and turn._next.value == 13
    assert turn._held_answer is None and turn._deferred is None
    assert queue.tx_acked_bytes == 0 and not delivered


def test_w00_driver_reads_the_offer_after_an_unchecked_normal_placement():
    # Rules 1/6 / W00 00:48Z base replay: the unchecked normal at
    # 6,646,100 belongs to the SL3 0x43 offer, whose answer is 6,810,420.
    probe, raw, _ = w00.recording()
    audio = raw[:7080000].copy()
    spans = [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]
    for left, right in spans:
        audio[left:right] = 0
    stream = Stream(audio)
    stream.pos = stream.wall = 6642616
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1476, 128, 336
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now()+stream.key_notice-at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [dict(audio_start=6630490, audio_end=6630490+n(.244),
        kind=Kind.WORD, word='U27', value=None, header=None)]
    for key, value in preset().items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio)-stream.pos)/FS
    tx.p4_link_options.tx_timing_plan = TxTimingPlan('ftdx10', 'replay', 7.,
        'rig-profile', 'replay', 'generic', 336, 0, False, 30., n(.030),
        'replay lead', '', '', 7.)
    rx = tx.sessrx.p4
    take = stream.take_until
    def feed(end):
        start = stream.pos
        part = take(end)
        for left, right in spans:
            if start < right and stream.pos > left:
                rx.note_gap(max(start, left), min(stream.pos, right))
        return part
    stream.take_until = feed
    for method, cost in (('read_partial', .003), ('read_window', .004)):
        read = getattr(rx, method)
        def timed(*args, _read=read, _cost=cost, **kwargs):
            result = _read(*args, **kwargs)
            stream.wall = stream.sample_now()+n(_cost)
            return result
        setattr(rx, method, timed)
    emit = tx._tx
    def key(wave, what):
        emit(wave, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)
    tx._tx = key
    turns = []
    def opening(turn, *args, **kwargs):
        turns.append(turn)
        turn._opening_source = False
        turn._open_receive_epoch(0)
        turn._next = Proposal(Kind.WORD, 6630490, word='U27', state=State.IRS_ANSWER)
        turn.keyed()
        receive(turn, replace(packet('w00', 6465997, Kind.LONG), late_decode=True), now=6642616)
        rx.note_emission(Emission(Kind.WORD, Role.IRS, 6630490, .244, word='U27'))
        rx.cfo_hz = -3.
        rx._body_carrier_known = True
        rx.clock = Clock(Expect.PACKET, 6646090, .33, 3.75, -3.)
    adapter = p4host.P4Host
    with ExitStack() as stack:
        declared(stack, stream)
        stack.enter_context(patch.object(P4Turn, 'seed_opening', opening))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda h, **kw: adapter(h, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(6630490 % n(1.25), n(1.25), 0,
            packet_n=36000, cs_n=12000, d_max_n=4800))
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    first = keys[0]
    assert (first['at'], first['kind'], first['status']) == (6810420, Kind.BODY, 0x40)
    assert first['payload'] == ''
    # Rows 26/46 / W00 00:48Z: V27 at 6,854,807 grants the
    # current request; the old 6,990,397 long ACK has no remaining turn.
    short = next(e for e in keys if e['kind'] == Kind.SHORT)
    assert (short['at'], short['value'], short['header']) == (6870420, 13, 'A')
    assert not [e for e in keys if e['kind'] == Kind.WORD and e['word'] == 'X27']
    assert not [e for e in tx.p4_probe.link_events if e['event'] == 'slot-fault']
