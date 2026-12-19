# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from consolelib.view import P4Link
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import (
    Clock, Emission, Expect, Kind, P4Receiver, Registered, RegisteredObservation, Role,
)
from hfmodem.shrike.p4turn import CYCLE, P4Turn, Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4turn import FS, machine


COPIED = FLIGHT_RECORDS / 'flights-1217b'
RECORD = 'onair-20261217T141447592261Z-6434edbb-acf5-49c9-b250-5155dcb9fda5'
CAPTURE = COPIED / RECORD
LATE = 22663441
UNREAD = 22843444
DUE = LATE + round(7.175 * FS)


@cache
def recording():
    probe = json.loads(require_input(CAPTURE / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', lane):
        return probe, arms.tape(CAPTURE)


@cache
def packet():
    probe, audio = recording()
    row = next(h for h in probe['heard'] if h['onset_sample'] == LATE and h.get('crc_ok'))
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=row['cfo_hz'])
    rx.expected = True
    rx.clock = Clock(Expect.PACKET, LATE, .33, 3.75, row['cfo_hz'])
    origin = LATE - round(.1 * FS)
    obs, = [r.observation for r in rx.read_window(audio[origin:LATE+round(3.6*FS)],
        origin, whole=True, reacquire=False, long_fallback=True)
        if r.observation.frame is not None]
    assert (obs.kind, obs.stream_sample, obs.frame.status.byte, obs.frame.data.hex()) == (
        Kind.LONG, LATE, 0x62, row['data'])
    return replace(obs, late_decode=True)


def seeded(turn, rx=None):
    probe, _ = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 22828404)
    assert entry['word'] == 'T27'
    turn._next = Proposal(Kind.WORD, entry['audio_start'], word='T27',
        state=State.IRS_ANSWER, purpose='repeat-request', current_slot_accepted=False)
    turn.keyed()
    obs = packet()
    answer = Proposal(Kind.WORD, DUE, word='X27', state=State.IRS_ANSWER,
        ack_identity=(obs.frame.status.byte, obs.frame.data), accepted_target=LATE,
        receive_epoch=turn._receive_epoch, source_root=LATE)
    pending = dict(body=obs, accepted=True, answer=answer,
        receive_epoch=turn._receive_epoch, source_root=LATE)
    turn._hold_answer(obs, answer, pending)
    turn._defer(LATE, pending, LATE+round(3.425*FS))
    if rx is not None:
        rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244,
            word='T27', current_slot_accepted=False))
        rx.clock = Clock(Expect.PACKET, UNREAD, .33, 3.75, obs.cfo_hz)
    return entry


@pytest.mark.parametrize('word', ['T27', 'V27', 'X27', 'U27'])
def test_bootstrap_seed_uses_the_last_keyed_word_despite_an_owed_answer(word):
    turn, _ = machine(role='irs', breakin='stock')
    seeded(turn)
    turn._next = Proposal(Kind.WORD, DUE-round(3.75*FS), word=word,
        state=State.IRS_ANSWER, current_slot_accepted=False)
    turn.keyed()
    proposal = turn.held_answer(DUE)
    assert (proposal.word, proposal.ack_identity, proposal.current_slot_accepted) == (
        word, None, False)


@pytest.mark.parametrize('skipped', [False, True])
def test_deferred_offer_still_gets_its_request_body_during_a_cooldown(skipped):
    from hfmodem.tests.shrike.test_p4_ws8eoc_0524_1216 import long_at

    # Row 43, WS8EOC-80 77.865: a late offer owes a request even if an
    # earlier request started a cooldown. That body takes no unread packet.
    obs = replace(long_at(77.865354), late_decode=True)
    assert obs.frame.status.byte == 0x43 and obs.frame.data == b'\x1e'*69
    turn, queue = machine(role='irs', data='long', managed_application=True,
        breakin='stock', answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    turn._next = Proposal(Kind.WORD, round(85.040354*FS), word='X27',
                          state=State.IRS_ANSWER)
    turn.keyed()
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=round(85.1*FS))
    due = turn._deferred[1]['due'] + (round(3.75*FS) if skipped else 0)
    turn.next_offer_at = due + round(30*FS)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.kind, proposal.status, proposal.payload, proposal.stream_sample) == (
        Kind.BODY, 0x40, b'', due)
    turn.keyed()
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('verified', [False, True])
@pytest.mark.parametrize('early', [0, round(.01*FS)])
@pytest.mark.parametrize('breakin', ['stock', 'body'])
def test_deferred_take_requires_the_slots_own_verified_repeat(verified, early, breakin):
    # Rows 34/7, rule 1: WS8EOC 14:14Z's late c2 may answer a checked
    # copy, but cannot take the unread 475.905 long with X27 at 479.330.
    turn, _ = machine(role='irs', breakin=breakin, answer_offset=.925,
        long_answer_offset=3.425, prekey_lead=.079)
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True)
    seeded(turn, rx)
    obs = replace(packet(), origin=UNREAD-round(.1*FS), stream_sample=UNREAD,
        late_decode=False)
    if not verified:
        obs = replace(obs, frame=None, provisional=True)
    regs = []
    rx._emit(obs, regs)
    for reg in regs:
        turn.observe(reg, now=UNREAD+round(3.33*FS))
    due = UNREAD+round(3.425*FS) if verified else DUE
    proposal = turn.decide(due-turn.lead-early)
    assert (proposal.word, proposal.stream_sample) == ('X27' if verified else 'T27', due)
    assert proposal.current_slot_accepted is verified
    assert proposal.ack_identity == ((0x62, packet().frame.data) if verified else None)
    if verified:
        assert turn.held_answer(due) is proposal
    turn.keyed()
    assert turn._deferred is None
    if not verified:
        assert any(e['event'] == 'deferred-answer-cancelled' for e in turn.link_events)
        again = due + round(3.75*FS)
        turn.silence(again-turn.lead, answer_due=again)
        proposal = turn.decide(again-turn.lead)
        assert (proposal.word, proposal.ack_identity) == ('T27', None)





@pytest.mark.parametrize('breakin', ['stock', 'body'])
def test_bootstrap_guarantee_rejects_a_stale_rolled_selection(breakin):
    turn, _ = machine(role='irs', breakin=breakin)
    seeded(turn)
    stale = replace(turn._held_answer.answer, stream_sample=DUE,
        current_slot=LATE, current_slot_accepted=True)
    turn._next = stale
    turn._accepted_proposal = (stale, LATE, dict(turn._held_answer.context),
                              turn._peer_generation)
    proposal = turn.held_answer(DUE)
    assert (proposal.word, proposal.ack_identity, proposal.current_slot_accepted) == (
        'T27', None, False)


@pytest.mark.parametrize('breakin', ['stock', 'body'])
def test_bootstrap_guarantee_preserves_an_answer_verified_for_its_own_slot(breakin):
    from hfmodem.tests.shrike.test_p4turn import body

    turn, _ = machine(role='irs', breakin=breakin)
    turn._next = Proposal(Kind.WORD, 0, word='V27', state=State.IRS_ANSWER,
        current_slot_accepted=False)
    turn.keyed()
    turn.observe(body(FS, b'own slot'))
    due = FS + round(turn.t[Kind.BODY] * FS)
    selected = turn.held_answer(due)
    assert selected.word == 'X27' and selected.current_slot_accepted
    assert selected.ack_identity is not None
    assert turn.held_answer(due) is selected
    turn.keyed()
    unread = turn.held_answer(due+round(CYCLE[Kind.BODY]*FS))
    assert (unread.word, unread.ack_identity, unread.current_slot_accepted) == (
        'X27', None, False)



@pytest.mark.parametrize('breakin', ['stock', 'body'])
@pytest.mark.parametrize('verified', [False, True])
def test_rolled_deferred_slot_requires_its_own_verified_copy(breakin, verified):
    from hfmodem.tests.shrike.test_p4turn import body

    turn, _ = machine(role='irs', breakin=breakin)
    turn._next = Proposal(Kind.WORD, 0, word='V27', state=State.IRS_ANSWER,
        current_slot_accepted=False)
    turn.keyed()
    reg = body(FS, b'rolled receipt')
    turn.observe(reg)
    due = FS + round(turn.t[Kind.BODY]*FS)
    assert turn.decide(due-turn.lead).word == 'X27'
    turn.refused('deadline')
    cycle = round(CYCLE[Kind.BODY]*FS)
    if verified:
        turn.observe(replace(reg, observation=replace(reg.observation,
            stream_sample=FS+cycle)), now=due+cycle-turn.lead)
    proposal = turn.hold_slot(due+cycle)
    assert (proposal.word, proposal.current_slot_accepted) == (
        'X27' if verified else 'V27', verified)
    assert proposal.ack_identity == ((reg.observation.frame.status.byte,
        reg.observation.frame.data) if verified else None)
    if not verified:
        assert turn._deferred is None
    turn._next = proposal
    turn.keyed()
    assert bool(turn._read_unacknowledged()) == (not verified)


@pytest.mark.parametrize('breakin', ['stock', 'body'])
def test_cancelled_deferred_take_cannot_survive_an_unread_form_change(breakin):
    from hfmodem.tests.shrike.test_p4turn import body

    # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
    # an unread changed form cannot resurrect the cancelled receipt's take.
    turn, _ = machine(role='irs', breakin=breakin)
    reg = body(FS, b'prior')
    turn.observe(reg)
    selected = turn.decide(FS + round(turn.t[Kind.BODY] * FS) - turn.lead)
    assert selected.word == 'X27' and selected.ack_identity is not None
    turn.refused('deadline')
    at = FS + round(CYCLE[Kind.BODY] * FS)
    unread = replace(reg.observation, stream_sample=at, kind=Kind.LONG, frame=None)
    turn.observe(replace(reg, observation=unread))
    assert turn._deferred is None
    answer = turn.decide(at + round(turn.t[Kind.LONG] * FS) - turn.lead)
    assert (answer.word, answer.ack_identity, answer.current_slot_accepted) == (
        'V27', None, False)
    turn.keyed()
    assert turn._read_unacknowledged() and turn._last_ack is None


def test_flight_unread_long_slot_repeats_t27_instead_of_deferred_x27():
    probe, audio = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 22828404)
    assert not any(h.get('crc_ok') for h in probe['heard']
                   if abs(h['onset_sample']-UNREAD) < round(.01*FS))
    run = onair._run_p4_link
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic',
        336, 0, False, 30., 1440, 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:round(479.6*FS)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = packet().cfo_hz
        init = P4Turn.__init__

        def initialize(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            seeded(turn, rx)

        with patch.object(P4Turn, '__init__', initialize):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'deferfix': str(CAPTURE)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args:
                [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('deferfix', queue=(), p4_breakin='stock',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    answer, = [e for e in replay.link_events if e['event'] == 'Keyed'
               and abs(e['at']-DUE) < round(.01*FS)]
    assert (answer['word'], answer['ack_identity'], answer['current_slot_accepted']) == (
        'T27', None, False)
    assert any(e['event'] == 'deferred-answer-cancelled' and e['at'] == LATE
               for e in replay.link_events)


def test_flight_cancelled_c3_console_line_has_no_stale_defer_time():
    log = require_input(CAPTURE / (
        'pactor-p4-bench-ws8eoc-80-force-20261217T141447Z-p4-mail-replica--'
        '6434edbb-acf5-49c9-b250-5155dcb9fda5.log')).read_text()
    start = log.index('    [p4 link] long - new at 370.905')
    end = log.index('    [p4 over] at 374.655', start)
    view = P4Link()
    view.feed('    [p4 probe] path: robust packets on the P1 ACK\n')
    out = ''.join(s for line in log[start:log.index('\n', end)+1].splitlines(keepends=True)
                  if not line.startswith('[transcript ')
                  for s in view.feed(line)[0]) + ''.join(view.close())
    cancelled, = [line for line in out.splitlines()
                  if '← long c3' in line and 'cancelled' in line]
    assert 'deferred answer cancelled: different packet' in cancelled
    assert 'answer deferred to' not in cancelled
    assert not any('← long c3' in line and 'answer deferred to 378.08' in line
                   for line in out.splitlines())
