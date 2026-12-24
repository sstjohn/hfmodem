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
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role, NO_DECODE_LIMIT, NO_DECODE_REASON
from hfmodem.tests.evidence import FLIGHT_RECORDS, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4_link_0927 import Tx, FS
from hfmodem.tests.shrike.test_p4_opus_driver_1011 import GRID
from hfmodem.tests.shrike.test_p4turn import body, machine, word

SCRATCH = FLIGHT_RECORDS
RECORDS = {
    'k4msu-1427': 'onair-20261217T142718858685Z-07350b5c-087f-4a8d-9771-0142c08bf164',
    'ws8eoc-1509': 'onair-20261217T150923959370Z-46642946-6f22-4fc3-ab77-28b693fa1ffa',
    'k4msu-1429': 'onair-20261217T142956874885Z-87f9b9e5-fddb-41a3-8cbe-0fcb0dc9dcb9',
}


def n(seconds):
    return round(seconds*FS)


@cache
def replay(name):
    path = SCRATCH / 'flights-1217b' / RECORDS[name]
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
          patch.object(flights, 'tape', lambda path: arms.tape(path).copy()),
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


def test_k4msu_1429_peer_silent_at_sixteen_completed_no_decode_slots():
    probe, cycles = replay('k4msu-1429')
    assert probe.reason == NO_DECODE_REASON
    assert [silent for _, silent in cycles[-16:]] == list(range(1, 17))
    checked = [h['onset_sample'] for h in probe.heard
               if not h['provisional'] and not h['weak'] and not h['unexpected']
               and (h.get('crc_ok') or h.get('word'))]
    assert cycles[-16][0]-max(checked) == pytest.approx(n(1.25), abs=n(.003))
    assert cycles[-1][0]-cycles[-16][0] == n(15*1.25)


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
    assert not onair._p4_peer_silent(turn, rx, 15, n(20.))
    assert onair._p4_peer_silent(turn, rx, 16, n(20.))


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
    assert rx.silent_cycles < NO_DECODE_LIMIT
    turn, rx, stream = silent_driver()
    assert turn.reason == NO_DECODE_REASON and rx.silent_cycles == NO_DECODE_LIMIT


def test_refined_completed_clock_and_refused_keys_still_charge_each_slot():
    # 1059's real late-read trace replaced the clock at 2628029 after
    # completing 2628032, then kept reading that same slot. No new decoder
    # result or local key is required to advance a completed receive slot.
    turn, rx, _ = silent_driver(refused_refinement=True)
    assert turn.reason == NO_DECODE_REASON
    assert rx.silent_cycles == rx.completed_cycles == NO_DECODE_LIMIT


@pytest.mark.parametrize('unbounded', [False, True])
@pytest.mark.parametrize('ceiling', [1, onair.HOLD_MAX_CYCLES])
def test_inherited_typed_hold_keeps_its_already_spent_cycles(unbounded, ceiling):
    hold = onair._HoldBudget(5, ceiling=ceiling, unbounded=unbounded)
    hold.cycles = hold.slots = 3
    turn, rx, stream = silent_driver(hold=hold)
    assert turn.reason == 'hold expired'
    assert hold.cycles == 5 and rx.completed_cycles == 2
    assert rx.silent_cycles < NO_DECODE_LIMIT


def test_inherited_default_hold_does_not_replace_stock_loss():
    hold = onair._HoldBudget(1, p4_limit=False)
    turn, rx, _ = silent_driver(hold=hold)
    assert turn.reason == NO_DECODE_REASON and rx.silent_cycles == NO_DECODE_LIMIT
    # The terminal completed cycle is charged before leaving the P4 owner.
    assert hold.cycles == NO_DECODE_LIMIT and hold.slots >= NO_DECODE_LIMIT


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
