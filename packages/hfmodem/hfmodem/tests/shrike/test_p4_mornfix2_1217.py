# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import fields, replace
from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4hold, p4longnative, p4oracle
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import Kind, P4Turn, PeerPhase, Proposal, State
from hfmodem.tests.shrike import test_p4_annrep_1215 as annrep
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4turn import machine, word
from hfmodem.tests.evidence import OPERATOR_DATA, require_input

FS = 48000
COPIED = annrep.COPIED
RECORDS = {
    'k4msu': 'onair-20261217T053426461839Z-bfdd8f20-408b-455e-a804-31ab83c9503a',
    'ws8eoc': annrep.RECORD,
}
PAYLOADS = {
    ('k4msu', 'long'): '3b504d3a20573953534a20563131435835465447354a512034323437207361756c2e73746a6f686e',
    ('k4msu', 'body'): 'd6b77fefdfe6a4eefe2dd7722ffda00fe3753b67f6a3fa7eb99f3a285f59b9',
    ('ws8eoc', 'long'): '524d53205472696d6f646520312e342e342e300d0a573953534a2068617320313230206461696c79206d696e757465732072656d61696e696e67207769746820575338454f',
}


@cache
def replay(name, read_window=.004, read_partial=.003, capture_lag=0.):
    capture = OPERATOR_DATA / 'captures' / RECORDS[name]
    if not capture.exists():
        capture = COPIED / RECORDS[name]
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    plan = recorded['config']['timing_plan']
    options = {k: tuple(v) if isinstance(v, list) else v
               for k, v in recorded['config'].items() if k.startswith('p4_')}
    options['tx_timing_plan'] = replace(TxTimingPlan(**{
        f.name: plan[f.name] for f in fields(TxTimingPlan) if f.name in plan
    }), p4_audio_input='', p4_audio_output='')
    groups = [[], []]
    for emission in recorded['emissions']:
        payload = bytes.fromhex(emission.get('payload') or '').rstrip(b'\x1e')
        if not payload:
            continue
        group = groups[1 if payload.startswith(b'\x01') or groups[1] else 0]
        if group and (group[-1][1].startswith(payload) or payload.startswith(group[-1][1])):
            group[-1][1] = max(payload, group[-1][1], key=len)
        else:
            group.append([emission['audio_start'], payload])
    queue = []
    for group, trigger in zip(groups, (b'>', b'FS Y')):
        if not group:
            continue
        hits = [h['onset_sample']-round(.1*FS) if trigger == b'>' else h['received_at_sample']
                for h in recorded['heard'] if 'data' in h and trigger in bytes.fromhex(h['data'])
                and h['received_at_sample'] < group[0][0]]
        at = min(hits) if hits else group[0][0]-round(1.3*FS)
        queue.append((at/FS, compress.Supervisor().feed(b''.join(p for _, p in group))))

    def spans(*args):
        result = []
        for e in recorded['emissions']:
            left = e.get('output_enqueue_sample', e['audio_start']-2532) + 756 + plan['latency_samples']
            result.append((max(0, left-384), left+e['audio_end']-e['audio_start']+1200))
        result.extend((e['start_sample'], e['end_sample']) for e in recorded.get('id', [])
                      if e.get('start_sample') is not None and e.get('end_sample') is not None)
        return result

    native = p4longnative.backend
    assert native is not None
    run = onair._run_p4_link

    def drive(tx, stream, raster):
        stream.key_notice = 1476
        stream.tx_latency_n = plan['latency_samples']
        take = stream.take_until

        def capture(end):
            part = take(end)
            stream.wall = max(stream.wall, stream.pos+round(capture_lag*FS))
            return part

        stream.take_until = capture
        return run(tx, stream, raster)

    def declared(stack, stream):
        arms.declared(stack, stream)

        def advance(job, deadline):
            original = job.component_budget
            try:
                while not job.done and (deadline is None or stream.sample_now()/FS < deadline):
                    before = job.tier, job.member_index, job.calls
                    step = 0 if job.tier == 0 else 1 if job.tier <= 2 else 2
                    budget = job.calls+step
                    job.component_budget = min(original, budget) if original is not None else budget
                    native(job, None)
                    if before == (job.tier, job.member_index, job.calls):
                        break
            finally:
                job.component_budget = original

        stack.enter_context(patch.object(p4longnative, 'backend', advance))

    with (
        patch.dict(flights.CAPTURES, {name+'-mornfix2': str(capture)}),
        patch.object(flights, 'own_transmissions', spans),
        patch.object(flights, 'tape', lambda path: arms.tape(path)),
        patch.object(flights, 'declared', declared),
        patch.object(onair, '_run_p4_link', drive),
    ):
        return flights.replay(name+'-mornfix2', queue=tuple(queue),
                              read_window=read_window, read_partial=read_partial, **options)


@pytest.mark.parametrize('announced_kind,placed,lattice,moves', [
    (Kind.CHIRP, False, 0., False), (Kind.CHIRP, True, 0., True),
    (Kind.CHIRP, False, .9, True), (Kind.LONG, False, 0., True),
])
def test_announced_form_changes_only_with_measured_packet_support(
        announced_kind, placed, lattice, moves):
    # Class B, rows 4/35b/36, rule 1: 2031's empty 66.009 LONG guess
    # must leave the v53 chirp raster available for the later IRS request.
    turn, _ = machine(role='irs')
    phase = PeerPhase(round(64.75945833333333*FS), announced_kind, round(3.75*FS),
                      turn._peer_generation, (Kind.SHORT, 3048166, 53))
    turn._announced_phase = phase
    at = phase.onset+round(1.25*FS)
    reg = word('Y27', at, responds_to=None)
    reg = replace(reg, observation=replace(reg.observation, kind=Kind.LONG,
                  word=None, provisional=True, placed=placed, lattice=lattice))
    turn._record_peer_phase(reg, at+round(.810*FS))
    assert turn._announced_phase == (
        replace(phase, onset=at, kind=Kind.LONG) if moves else phase)


@pytest.mark.parametrize('at', [171.882250, 175.632250])
def test_k4msu_announcing_repeat_keys_u27_in_its_owned_slot(at):
    # Rows 4/35b/37: a decoded v60 copy in an owned answer gap
    # retains U27 without waiting for another long packet's support.
    keys = [e for e in replay('k4msu').link_events
            if e['event'] == 'Keyed' and abs(e['at']/FS-at) < .004]
    assert len(keys) == 1
    assert (keys[0]['kind'], keys[0]['word']) == ('word', 'U27')


@pytest.mark.parametrize('read_window', [.004, .060])
def test_ws8eoc_standing_word_keys_all_four_owned_slots(read_window):
    # Rule 1 / row 34: an unread slot retains V27; speculative whole
    # reads of an empty packet phase cannot consume repeat admission.
    # The slots run from the request heard at 17.262; the gateway's short at
    # 26.012 follows the last of them by 0.325 s.
    keys = [e for e in replay('ws8eoc', read_window).link_events if e['event'] == 'Keyed']
    for at in (21.937, 23.187, 24.437, 25.687):
        match = [e for e in keys if abs(e['at']/FS-at) < .004]
        assert len(match) == 1
        assert (match[0]['kind'], match[0]['word']) == ('word', 'V27')


@pytest.mark.parametrize('name,at,kind,status', [
    ('k4msu', 198.455854, 'long', 0x62),
    ('k4msu', 305.903750, 'body', 0),
    ('ws8eoc', 51.012125, 'long', 0x62),
    ('ws8eoc', 54.762167, 'long', 0x62),
])
def test_flying_build_decodes_remain_admitted(name, at, kind, status):
    heard = [h for h in replay(name).heard if abs(h['onset_sample']/FS-at) < .004
             and h.get('crc_ok') and not h['provisional']
             and h['outcome'] not in ('expired', 'contradicted')]
    assert heard
    assert all((h['kind'], h['status'], h['data']) == (kind, status, PAYLOADS[name, kind])
               for h in heard)
    if kind == 'long':
        assert not [e for e in replay(name).emissions
                    if e['audio_start'] < heard[0]['onset_sample']+round(3.28*FS)
                    and e['audio_end'] > heard[0]['onset_sample']]


def test_annfix_v52_u27_run_and_c2_chirp_remain_intact():
    annrep.test_recorded_v52_repeats_keep_u27_on_the_announced_raster_and_receive_c2()


def test_k4msu_counter_answer_keeps_all_following_owned_body_slots():
    # The calibrated run reaches this keyed request with the old long watch
    # still live. Starting there isolates its counter from earlier CPU costs.
    request, long, counter, taking = 14459008, 13394608, 14503378, 14547778
    run = onair._run_p4_link

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:round(329*FS)]
        stream.pos = stream.wall = taking+round(.244*FS)
        tx.p4_probe.emissions = [dict(audio_start=taking, audio_end=stream.pos)]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = -3.380420920886121
        initialize = P4Turn.__init__

        def seed(turn, *args, **kwargs):
            initialize(turn, *args, **kwargs)
            turn.peer_phase = PeerPhase(long, Kind.LONG, round(3.75*FS),
                                       turn._peer_generation, (Kind.LONG, long, 0x42, b'\x1e'*69))
            turn._peer_cycle = 3.75
            turn._next = Proposal(Kind.BODY, request, status=0x40, state=State.IRS_BREAKIN)
            turn.keyed()
            assert turn.peer_watch is not None
            # The frozen run keys X27 to this full counter before the body
            # repeats; seed that observed key rather than earlier CPU history.
            turn.observe(word('Y27', counter, responds_to=request, extent=.796),
                         now=counter+round(.810*FS))
            turn._next = Proposal(Kind.WORD, taking, word='X27', state=State.IRS_ANSWER,
                                   current_slot=counter, accepted_target=counter)
            assert turn.can_key(turn._next)
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, taking, .244, word='X27'))

        # Row 34 still owes the register word when the body has no CRC
        # at admission; a qualified full Y27 owns the first counter answer.
        with (patch.object(P4Turn, '__init__', seed),
              patch.object(p4hold.BreakinHold, 'inline', return_value=None),
              patch.object(p4oracle, 'body_after', return_value=None)):
            return run(tx, stream, raster)

    # Frozen model: intercept + slope * representative per-call work from
    # this stretch (4 ms partial, 8 ms window), and its capture backlog floor.
    slope = 1.1687042040101707
    with patch.object(onair, '_run_p4_link', suffix):
        probe = replay('k4msu', .0010931901590987778+slope*.008,
                       .011920630092192836+slope*.004, .0075725)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    for at in (304.328708+1.25*i for i in range(19)):
        match = [e for e in keys if abs(e['at']/FS-at) < .004]
        assert len(match) == 1, (at, probe.reason)
        assert (match[0]['kind'], match[0]['word']) == ('word', 'X27')


@pytest.mark.parametrize('bad', [None, 'weak', 'provisional', 'unexpected', 'off-slot',
                                 'other-request', 'unaccepted', 'short-watch'])
def test_only_a_keyed_qualified_counter_answer_retires_the_crossing(bad):
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925,
                      long_answer_offset=3.425)
    long, request, counter, taking = 13394608, 14459008, 14503378, 14547778
    turn.peer_phase = PeerPhase(long, Kind.LONG, round(3.75*FS), turn._peer_generation,
                               (Kind.LONG, long, 0x42, b'\x1e'*69))
    turn._next = Proposal(Kind.BODY, request, status=0x40, state=State.IRS_BREAKIN)
    turn.keyed()
    if bad == 'short-watch':
        turn.peer_watch = replace(turn.peer_watch, cycle=round(1.25*FS))
    watch = turn.peer_watch
    head = word('Y27', counter, responds_to=request, extent=.796)
    if bad in ('weak', 'provisional', 'unexpected'):
        head = replace(head, observation=replace(head.observation, **{bad: True}))
    elif bad == 'off-slot':
        head = replace(head, observation=replace(head.observation, stream_sample=counter+round(.1*FS)))
    elif bad == 'other-request':
        head = replace(head, responds_to=None)
    turn.events.append(head)
    turn._next = Proposal(Kind.WORD, taking, word='X27', state=State.IRS_ANSWER,
                           current_slot_accepted=bad != 'unaccepted')
    turn._peer_spans.add((taking-round(.1*FS), taking+round(.1*FS)))
    # Preparation retains the crossing; only its actual taking key resolves it.
    assert turn.peer_watch is watch
    turn.keyed()
    assert (turn.peer_watch is None) == (bad is None)
    assert (turn.peer_phase is None) == (bad is None)
    assert not turn.peer_packet_fits(Proposal(Kind.WORD, taking, word='X27'), round(.244*FS))
