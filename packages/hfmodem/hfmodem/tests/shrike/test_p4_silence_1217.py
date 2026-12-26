# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stock no-decode loss, with the December 17 Air tapes as Class B pins."""
from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair, p4turn
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role, UNANSWERED_CYCLES, NO_DECODE_REASON
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_close_take_1219 as take
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4_link_0927 import Tx, FS
from hfmodem.tests.shrike.test_p4_opus_driver_1011 import GRID
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
from hfmodem.tests.shrike.test_p4turn import body, machine, word

RECORDS = {
    'k4msu-1427': 'onair-20261217T142718858685Z-07350b5c-087f-4a8d-9771-0142c08bf164',
    'ws8eoc-1509': 'onair-20261217T150923959370Z-46642946-6f22-4fc3-ab77-28b693fa1ffa',
    'k4msu-1429': 'onair-20261217T142956874885Z-87f9b9e5-fddb-41a3-8cbe-0fcb0dc9dcb9',
    've3kpg-2042': 'onair-20261216T204254111341Z-a8a4d746-5071-40d2-88fb-2f7135c6a05d',
    've3kpg-1446': 'onair-20261217T144609603107Z-9f67ab95-06d5-46e8-b4a4-8afc483a82d7',
    'k4msu-1532': 'onair-20261219T153244545045Z-ae08bf64-b39b-4924-9f93-82116d67922e',
    'k4msu-0351': 'onair-20261220T035150485972Z-7f9ba759-1436-4053-893a-25a24f6312f4',
}


def n(seconds):
    return round(seconds*FS)


@cache
def replay(name, end=None):
    path = OPERATOR_DATA / 'captures' / RECORDS[name]
    recorded = json.loads(require_input(path/'p4-probe.json').read_text())
    options = {k: tuple(v) if isinstance(v, list) else v
               for k, v in recorded['config'].items() if k.startswith('p4_')}
    cycles = []
    finish = P4Receiver.finish_cycle

    def spans(*args):
        # As in the calibrated morning replay: the enqueue coordinate plus
        # the measured TX latency locates the waveform on the receive tape.
        latency = recorded['config']['timing_plan']['latency_samples']
        result = []
        for e in recorded['emissions']:
            start = e.get('output_enqueue_sample', e['audio_start']-2532)+756+latency
            result.append((max(0, start-384), start+e['audio_end']-e['audio_start']+1200))
        result += [(e['start_sample'], e['end_sample']) for e in recorded.get('id', [])
                   if e.get('start_sample') is not None and e.get('end_sample') is not None]
        return result

    def counted(rx, onset):
        before = rx._counted_cycle
        value = finish(rx, onset)
        if before != rx._counted_cycle:
            cycles.append((onset, value))
        return value

    with (patch.dict(flights.CAPTURES, {name+'-silence': str(path)}),
          patch.object(arms, '_lane_tape', lane),
          patch.object(flights, 'tape', lambda path: arms.tape(path)[:end].copy()),
          patch.object(flights, 'own_transmissions', spans),
          patch.object(P4Receiver, 'finish_cycle', counted)):
        probe = flights.replay(name+'-silence', **options)
    return probe, cycles


def test_k4msu_1427_empty_cycles_climb_instead_of_staying_zero():
    # Answer 3 of ONESIDE: no complete live read after the 40.359 body.
    probe, cycles = replay('k4msu-1427')
    tail = [(at, silent) for at, silent in cycles if n(43.) <= at]
    assert len(tail) >= 8
    assert max(silent for _, silent in tail) >= 8
    assert all(b == a+1 for (_, a), (_, b) in zip(tail, tail[1:]))


def test_ws8eoc_1509_empty_slots_count_and_decoding_controls_reset():
    # This directory is labelled WS8EOC-40 in the flown log; it is the
    # exact 15:09:23Z capture requested for the WS8EOC-80 pin.
    probe, cycles = replay('ws8eoc-1509')
    assert any(silent > 0 for _, silent in cycles)
    decoded = [r for r in probe.heard if r['kind'] == Kind.WORD
               and not r['provisional'] and not r['weak'] and not r['unexpected']]
    assert len(decoded) > 16
    assert sum(silent == 0 for _, silent in cycles) > 16
    assert probe.reason != NO_DECODE_REASON


def test_k4msu_1429_still_answering_after_57_silent_cycles():
    probe, cycles = replay('k4msu-1429')
    assert probe.reason == 'session ceiling'
    tail = cycles[-57:]
    assert [silent for _, silent in tail] == list(range(1, 58))
    checked = [h['onset_sample'] for h in probe.heard
               if not h['provisional'] and not h['weak'] and not h['unexpected']
               and (h.get('crc_ok') or h.get('word'))]
    assert max(checked) == 4694702
    assert [(h['onset_sample'], h['status']) for h in probe.heard
            if h['kind'] == Kind.BODY and h['crc_ok'] and h['onset_sample'] >= n(90.)] == [
        (4694702, 0x40)]
    assert tail[0][0]-max(checked) == pytest.approx(n(1.25), abs=n(.003))
    assert tail[-1][0]-tail[0][0] == n(56*1.25)
    keys = flights.keyed(probe, 90.)
    assert [(e['at'], e['word']) for e in keys] == [(at, 'V27') for at in (
        4470316, 4650316, 4739102, 4919102, 5099057, 5279102, 5459102, 5639102,
        5819102, 5999102, 6179102, 6359102, 6539102, 6719102, 6899102, 7079102,
        7259102, 7439102, 7619170, 7799102, 7979102, 8159102)]
    assert keys[-1]['state'] == p4turn.State.IRS_ANSWER
    assert not [e for e in probe.link_events if e['event'] == 'Refused' and e['at'] >= n(90.)]


@pytest.mark.parametrize('name, body_at, onset, expected', [
    ('ve3kpg-2042', 8170255, 8350257, [
        (8214655, 'V27'), (8274655, 'X27'), (8334657, 'U27'), (8574657, 'U27')]),
    ('ve3kpg-1446', 2686228, 2866220, [
        (2730628, 0x40), (2790628, 0x40), (3030620, 0x40)]),
    ('k4msu-0351', 5237133, 5297133, [
        (5221532, 'V27'), (5281533, 'V27'), (5461533, 'V27'), (5521511, 'U27')]),
])
def test_keys_clear_the_long_after_a_request(name, body_at, onset, expected):
    probe, _ = replay(name, onset+n(5.5))
    assert any(h['kind'] == Kind.BODY and h['onset_sample'] == body_at
               and h['crc_ok'] and h['status'] == 0x40 for h in probe.heard)
    assert any(h['kind'] == Kind.LONG and h['onset_sample'] == onset for h in probe.heard)
    keys = flights.keyed(probe, body_at/FS-.5, onset/FS+5.)
    assert [(e['at'], e['word'] or e['status']) for e in keys] == expected
    assert all(e['at'] < onset or e['at'] >= onset+n(3.34) for e in keys)


def test_ve3kpg_1645_the_unread_long_after_y27_owns_both_interior_slots():
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925,
                      long_answer_offset=3.425, prekey_lead=.079)
    turn._opening = False
    turn._body(7914806, 0x40, p4turn.State.IRS_BREAKIN)
    turn.keyed()
    take.heard(turn, take.FQ_TAKEN, 7959190, 'word')
    take.heard(turn, take.FQ_TAKEN, 7959190, 'word', 'extended')
    take.heard(turn, take.FQ_TAKEN, 7959190, 'body', 'enriched')
    grant = turn.arm(8003590)
    assert (grant.stream_sample, grant.word) == (8003590, 'V27')
    turn.keyed()
    take.heard(turn, take.FQ_TAKEN, 8019190, 'long', 'new')
    assert turn.arm(8063590) is None
    assert turn.arm(8123590) is None
    answer = turn.arm(8183590)
    assert (answer.stream_sample, answer.word) == (8183590, 'V27')
    turn.keyed()
    take.heard(turn, take.FQ_TAKEN, 8019190, 'long', 'expired')


def test_k4msu_1532_only_a_word_fits_before_v45():
    probe, _ = replay('k4msu-1532')
    assert [(h['onset_sample'], h['value']) for h in probe.heard
            if h['kind'] == Kind.SHORT and n(119.) <= h['onset_sample'] < n(123.)] == [
        (5714792, 45), (5774790, 45), (5834783, 45), (5894721, 33)]
    assert [(e['at'], e['word']) for e in flights.keyed(probe, 116., 140.)] == [
        (5610362, 'V27'), (5699140, 'V27'), (5759192, 'X27'), (5819190, 'X27'),
        (5879183, 'X27'), (5939121, 'V27'), (5999119, 'V27'), (6059119, 'V27'),
        (6119119, 'V27'), (6179119, 'V27'), (6239119, 'V27'), (6299119, 'V27'),
        (6359119, 'V27'), (6419171, 'X27'), (6479111, 'X27'), (6539111, 'X27'),
        (6599111, 'X27'), (6659111, 'X27'), (6719111, 'X27')]


def after_long():
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925,
                      long_answer_offset=3.425, prekey_lead=.079)
    turn.observe(packet(n(10.), Kind.LONG, 3), now=n(13.3))
    turn.decide(n(13.425)-turn.lead)
    turn.keyed()
    return turn


def test_ve3kpg_0540_crossing_through_end_of_recording():
    probe = flights.replay('ve3kpg-80-1224-0540', p4_breakin='stock',
                           p4_answer_offset=.925, p4_long_answer_offset=3.425)
    keys = flights.keyed(probe, 575.)
    assert [(e['at'], e['word'] or e['status']) for e in keys] == [
        (27600207, 0x40), (27720167, 'X27'), (27780170, 'V27'),
        (27840170, 'T27'), (27900193, 'T27'), (27960220, 0x40),
        (28049007, 0x00), (28109007, 0x00),
        *((28169007+i*n(1.25), 'T27') for i in range(72))]
    assert not [e for e in probe.link_events if e['event'] == 'Refused' and e['at'] >= n(575.)]
    assert probe.reason == NO_DECODE_REASON


def test_short_training_resolves_the_initial_long_watch():
    turn, queue = machine(role='irs', data='long', breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    turn.observe(packet(n(10.), Kind.LONG, 3), now=n(13.3))
    queue.on_host_data(b'mail')
    turn._break_in(n(13.425))
    turn.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.sync_peer_watch(turn.peer_watch)
    watch = rx.peer_watch
    at = watch.clock.next_due+n(.050)
    obs = Observation(Kind.NORMAL, FS, 0, at, at, .805, 0., .9, placed=True,
                      lattice=.9, header='A', form='normal-short')
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        rx._emit(obs, [])
    assert watch.clock.next_due == at and watch.clock.cycle_s == 1.25
    assert watch.answer_raster == watch.acquired_raster == (at, n(1.25))
    assert watch.answer_candidates == (watch.answer_raster,)


@pytest.mark.parametrize('evidence', ['weak', 'checked', 'trained', 'short'])
@pytest.mark.parametrize('following', ['silence', 'long'])
def test_crossing_after_long_cycle_request(evidence, following):
    turn = after_long()
    at = n(18.1)
    turn.observe(body(at, b'', 0x40), now=at+n(.8))
    turn.outbox.arq.on_host_data(b'mail')
    first = at+n(.925)
    turn.decide(first-turn.lead)
    turn._body(first, 0x40, p4turn.State.IRS_BREAKIN)
    turn.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.sync_peer_watch(turn.peer_watch)
    watch = rx.peer_watch
    turn.answer_raster = lambda: watch.answer_raster if turn.peer_watch else None
    turn.answer_candidates = lambda: watch.answer_candidates if turn.peer_watch else ()
    turn.heard = lambda: watch.acquired_raster if turn.peer_watch else None
    onset = watch.clock.next_due
    assert onset == at+n(1.25)
    assert turn.next_raster(first) == first+n(3.75)

    def receive(obs):
        records = []
        with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
            rx._emit(obs, records)
            for reg in records:
                turn.observe(reg, now=obs.stream_sample+n(obs.duration_s))

    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        rx._protect_peer_packet(onset, Kind.LONG)
    moved = onset+n(.050)
    obs = packet(moved, Kind.NORMAL, 0, b'\x1e'*128).observation
    if evidence == 'weak':
        obs = replace(obs, frame=None, coherence=.096, lattice=.342, form='normal-short')
    elif evidence == 'trained':
        obs = replace(obs, frame=None, placed=True, header='A', lattice=.9, form='normal-short')
    elif evidence == 'short':
        obs = replace(obs, kind=Kind.SHORT, frame=None, placed=True, header='A', value=11)
    receive(obs)
    head, cycle = (onset, n(3.75)) if evidence == 'weak' else (moved, n(1.25))
    assert watch.answer_raster == watch.acquired_raster == (head, cycle)
    assert watch.answer_candidates == ((head, cycle),)
    due = head+cycle-n(.325)
    assert turn.next_raster(moved+n(.81)) == due

    def answer(due, *, guard=False):
        proposal = turn.arm(due)
        assert proposal.stream_sample == due and proposal.kind == Kind.WORD
        assert turn.can_key(proposal) and turn.peer_span_fits(proposal, n(.244), n(.1))
        if guard:
            late = replace(proposal, stream_sample=due+n(.050))
            assert not turn.decision_view.can_key(late)
            assert not turn.peer_span_fits(late, n(.244), n(.1))
        turn.keyed()

    answer(due, guard=evidence == 'weak')
    assert turn.next_raster(due) == due+cycle
    if following == 'silence':
        answer(due+cycle)
    else:
        next_head = head+cycle
        rx.finish_peer_watch(watch, head)
        assert watch.clock.next_due == next_head
        receive(packet(next_head, Kind.LONG, 0).observation)
        conflict = replace(turn.last, stream_sample=next_head+n(.925))
        assert not turn.peer_span_fits(conflict, n(.244), n(.1))
        assert turn.next_raster(next_head+n(3.3)) == next_head+n(3.425)
        answer(next_head+n(3.425))


@pytest.mark.parametrize('late', [False, True])
@pytest.mark.parametrize('following', ['silence', 'repeat', 'immediate long', 'long'])
def test_request_after_long_owns_the_answer_and_repeat_slots(late, following):
    turn = after_long()
    at, cycle = n(18.1), n(3.75)
    request = body(at, b'', 0x40)
    now = at+n(1.1 if late else .81)
    turn.observe(replace(request, observation=replace(request.observation, late_decode=late)),
                 now=now)
    first = at+n(.925)
    assert (turn.peer_phase.kind, turn.peer_phase.onset, turn.peer_phase.cycle) == (
        Kind.BODY, at, cycle)
    due = first+cycle if late else first
    assert turn.next_raster(now) == turn.breakin_due(now) == due

    def answer(due, expected):
        proposal = turn.arm(due)
        assert (proposal.stream_sample, proposal.kind, proposal.word) == (due, Kind.WORD, expected)
        assert turn.peer_span_fits(proposal, n(.244), n(.1))
        turn.keyed()

    if not late:
        answer(first, 'V27')
        assert turn.next_raster(first) == first+cycle
    if following.endswith('long'):
        onset = at+(n(1.25) if following == 'immediate long' else cycle)
        turn.observe(packet(onset, Kind.LONG, 0), now=onset+n(3.3))
        conflict = replace(turn.last, stream_sample=onset+n(.925))
        assert not turn.peer_span_fits(conflict, n(.244), n(.1))
        assert turn.peer_phase.onset == onset
        assert turn.breakin_due(onset+n(3.3)) == onset+n(3.425)
        answer(onset+n(3.425), 'V27' if late else 'X27')
        return
    if following == 'repeat':
        at += cycle+7
        turn.observe(word('Y27', at, extent=.796, responds_to=None))
        assert turn.peer_phase.onset == request.observation.stream_sample
        turn.observe(body(at, b'', 0x40), now=at+n(.81))
        assert turn.peer_phase.onset == at and turn.peer_phase.cycle == cycle
        first += 7
    expected = 'X27' if late and following == 'silence' else 'V27'
    answer(first+cycle, expected)
    assert turn.next_raster(first+cycle) == first+2*cycle
    answer(first+2*cycle, expected)


@pytest.mark.parametrize('bad', ['unread', 'weak', 'unexpected', 'provisional', 'expired'])
def test_unchecked_request_cannot_move_the_long_phase(bad):
    turn = after_long()
    phase = turn.peer_phase
    at = n(18.1)
    turn.observe(word('Y27', at, extent=.796, responds_to=None))
    request = body(at, b'', 0x40)
    if bad == 'expired':
        request = replace(request, outcome=Registered.EXPIRED)
    else:
        fields = {'frame': None} if bad == 'unread' else {bad: True}
        request = replace(request, observation=replace(request.observation, **fields))
    turn.observe(request, now=at+n(.81))
    assert turn.peer_phase is phase
    assert turn.breakin_due(at+n(.81)) == n(20.925)
    assert not turn.peer_span_fits(replace(turn.last, stream_sample=at+n(.925)), n(.244), n(.1))


@pytest.mark.parametrize('late, repeat', [(1.1, False), (1.1, True), (5., False)])
def test_late_checked_request_defers_to_its_next_long_cycle(late, repeat):
    turn = after_long()
    at = n(18.1)
    request = body(at, b'', 0x40)
    turn.observe(replace(request, observation=replace(request.observation, late_decode=True)),
                 now=at+n(late))
    due = at+n(.925)+n(3.75 if late < 3.75 else 7.5)
    assert turn._deferred[1]['due'] == turn.next_raster(at+n(late)) == due
    if repeat:
        copy = at+n(3.75)+7
        turn.observe(word('Y27', copy, extent=.796, responds_to=None))
        turn.observe(body(copy, b'', 0x40), now=copy+n(.81))
        due += 7
        assert turn._deferred[1]['due'] == due
    assert turn.decide(due-turn.lead).stream_sample == due


@pytest.mark.parametrize('kind', [Kind.WORD, Kind.NORMAL, Kind.LONG])
def test_audit_structure_and_mask_cannot_forgive_a_no_decode_slot(kind):
    # Audit #6/#7: deliberately no decoded peer word or CRC-valid frame.
    rx = P4Receiver(FS, admitted=True)
    onset = n(10.)
    rx.silent_cycles = 7
    rx.peer_onset = onset-n(1.25)
    rx.clock = Clock(Expect.PACKET, onset, .330, 3.75, 0.)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, onset, .244, word='V27'))
    obs = Observation(kind, FS, 0, onset, onset, 3.3, 0., .9,
                      provisional=True, placed=True, lattice=.9)
    rx._live(RegisteredObservation(obs, Registered.NEW))
    rx.observations.append(obs)
    assert rx.finish_cycle(onset) == 8
    assert rx.finish_cycle(onset) == 8


def test_a_checked_packet_off_the_old_raster_ends_the_no_decode_run():
    # K4MSU-80 12-11 04:26Z: ten unread slots after the last packet phase, the
    # normal at 39.760 passed its CRC and drew our answer 17 ms off that phase.
    rx = P4Receiver(FS, admitted=True)
    onset = n(39.760)
    rx.silent_cycles = 10
    rx.peer_onset = onset-n(21*1.25)-n(.017)
    rx.clock = Clock(Expect.PACKET, onset, .925, 1.25, 0.)
    checked = replace(body(onset, status=0x41).observation, kind=Kind.NORMAL)
    rx._live(RegisteredObservation(checked, Registered.NEW))
    assert rx.finish_cycle(onset) == 0
    # The phase itself still owns receive timing.
    assert not rx.live_onsets


def test_catch_up_charges_each_slot_and_does_not_borrow_a_future_decode():
    rx = P4Receiver(FS, admitted=True)
    rx.enable_hold()
    first = n(10.)
    rx.clock = Clock(Expect.WORD, first, .925, 1.25, 0.)
    rx.register(word('Z27', first+n(3*1.25)).observation)
    # Preserve the clock being advanced, independent of registration's phase.
    rx.clock = Clock(Expect.WORD, first, .925, 1.25, 0.)
    rx.new_cycle(first+n(3*1.25))
    assert rx.silent_cycles == 3 and rx.completed_cycles == 3
    assert rx.finish_cycle(first+n(3*1.25)) == 0
    assert rx.finish_cycle(first+n(4*1.25)) == 1


@pytest.mark.parametrize('state', ['IRS_ANSWER', 'ISS_DATA_ACK'])
def test_stock_loss_gate_ignores_carrier_and_role_exemptions(state):
    turn, _ = machine(role='irs' if state.startswith('IRS') else 'iss')
    turn.state = p4turn.State(state)
    rx = P4Receiver(FS, admitted=True)
    rx.live_onsets.append(n(20.))
    rx.restart_silence(15)
    assert not onair._p4_peer_silent(turn, rx, n(20.))
    rx.restart_silence(16)
    assert onair._p4_peer_silent(turn, rx, n(20.))


class LiveSilence:
    """A live-style sample owner with no finite replay `audio` attribute."""
    def __init__(self):
        self.pos = 0

    def sample_now(self):
        return self.pos

    def clamp_late(self, at):
        return max(0, self.pos-at)

    def take_until(self, end):
        assert end < n(100.), 'unset timeout failed to reach stock loss'
        part = np.zeros(max(0, end-self.pos), np.float32)
        self.pos = end
        return part


def silent_driver(timeout=None, hold=None, *, refused_refinement=False):
    stream = LiveSilence()
    tx = Tx(stream)
    tx.settle = .025
    tx.p4_probe.emissions, tx.p4_probe.peer_breakin = [], True
    tx.p4_link_options.p4_data = 'body'
    tx.p4_link_options.p4_link_timeout = timeout
    rx = tx.sessrx.p4
    rx.expected = True
    rx.clock = Clock(Expect.PACKET, n(.5), .330, 1.25, 0.)
    if refused_refinement:
        reads = 0
        for name in ('read_partial', 'read_window'):
            read = getattr(rx, name)
            def refined(*args, _read=read, **kwargs):
                nonlocal reads
                reads += 1
                assert reads < 512, 'a refined completed slot was reopened indefinitely'
                result = _read(*args, **kwargs)
                rx.clock = replace(rx.clock)
                return result
            setattr(rx, name, refined)
        def refuse(*args):
            tx.refused = True
        tx._tx = refuse
    if hold is not None:
        tx.p4_link_budget = hold
        tx.p4_link_host.wire_sent_total = tx.p4_link_host.rcvd_total = 0
    cls = p4turn.P4Turn
    machines = []

    def irs(*args, **kwargs):
        kwargs['role'] = 'irs'
        result = cls(*args, **kwargs)
        machines.append(result)
        return result

    with patch.object(p4turn, 'P4Turn', irs):
        onair._run_p4_link(tx, stream, GRID)
    return machines[0], rx, stream


def test_typed_live_timeout_is_fixed_and_unset_uses_stock_loss():
    assert onair.build_parser().parse_args([]).p4_link_timeout is None
    turn, rx, stream = silent_driver(3.)
    assert turn.reason == 'session ceiling' and stream.pos == n(3.)
    assert rx.silent_cycles < UNANSWERED_CYCLES
    turn, rx, stream = silent_driver()
    assert turn.reason == NO_DECODE_REASON and rx.silent_cycles == UNANSWERED_CYCLES


def test_refined_completed_clock_and_refused_keys_still_charge_each_slot():
    # 1059's real late-read trace replaced the clock at 2628029 after
    # completing 2628032, then kept reading that same slot. No new decoder
    # result or local key is required to advance a completed receive slot.
    turn, rx, _ = silent_driver(refused_refinement=True)
    assert turn.reason == NO_DECODE_REASON
    assert rx.silent_cycles == rx.completed_cycles == UNANSWERED_CYCLES


@pytest.mark.parametrize('unbounded', [False, True])
@pytest.mark.parametrize('ceiling', [1, onair.HOLD_MAX_CYCLES])
def test_inherited_typed_hold_keeps_its_already_spent_cycles(unbounded, ceiling):
    hold = onair._HoldBudget(5, ceiling=ceiling, unbounded=unbounded)
    hold.cycles = hold.slots = 3
    turn, rx, stream = silent_driver(hold=hold)
    assert turn.reason == 'hold expired'
    assert hold.cycles == 5 and rx.completed_cycles == 2
    assert rx.silent_cycles < UNANSWERED_CYCLES


def test_inherited_default_hold_does_not_replace_stock_loss():
    hold = onair._HoldBudget(1, p4_limit=False)
    turn, rx, _ = silent_driver(hold=hold)
    assert turn.reason == NO_DECODE_REASON and rx.silent_cycles == UNANSWERED_CYCLES
    # The terminal completed cycle is charged before leaving the P4 owner.
    assert hold.cycles == UNANSWERED_CYCLES and hold.slots >= UNANSWERED_CYCLES


def test_staged_runtime_charges_empty_receive_horizons_and_loses_link():
    from hfmodem.shrike.staged_runtime import StagedPactorRuntime
    from hfmodem.shrike.arq import State

    runtime = StagedPactorRuntime(mycall='W9SSJ', level=4)
    runtime._last_packet = 0
    runtime._enter_p4(False)
    rx = runtime.p4rx
    first = rx.clock.next_due
    rx.clock.cycle_s = 3.75
    # Consume actual empty read horizons; schedule/drive own all finish calls.
    for count in range(1, 17):
        runtime.sample = first+n((count-1)*3.75+3.340)
        runtime._p4_read_schedule()
        assert rx.silent_cycles == count
        if count < 16:
            assert runtime.p4.state != p4turn.State.DOWN
    runtime._p4_drive()
    assert runtime.p4.reason == NO_DECODE_REASON
    assert runtime.ptc.arq.state == State.DISCONNECTED
    assert runtime._rx_due is runtime._p4_due is None


@pytest.mark.parametrize('key_outcome', ['sent', 'refused'])
def test_staged_caller_counts_loss_through_rx_timer_and_tx_events(key_outcome):
    from hfmodem.shrike.staged_runtime import StagedPactorRuntime
    from hfmodem.shrike.arq import State

    runtime = StagedPactorRuntime(mycall='W9SSJ', level=4, settle_samples=0)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(True)
    completed = []
    for _ in range(30000):
        if runtime.p4.state == p4turn.State.DOWN:
            break
        before = runtime.sample
        event = runtime.next_event_sample()
        stop = min(before+480, event) if event is not None else before+480
        runtime.complete(stop, key_outcome=key_outcome)
        if runtime._pending is not None and runtime._pending[3] is None:
            runtime.complete_tx(runtime._pending[0].token, stop, 'refused')
        if runtime._pending is not None and runtime._pending[0].end_sample == stop:
            runtime.complete_tx(runtime._pending[0].token, stop)
        runtime.receive(stop, np.zeros(stop-before, np.float32))
        runtime.dispatch_host(stop)
        runtime.timers(stop)
        runtime.barrier(stop)
        if runtime.p4rx.completed_cycles > len(completed):
            completed.append(runtime.p4rx.silent_cycles)
    assert completed == list(range(1, 17))
    assert runtime.p4.reason == NO_DECODE_REASON
    assert runtime.ptc.arq.state == State.DISCONNECTED
    assert runtime._rx_due is runtime._p4_due is None
