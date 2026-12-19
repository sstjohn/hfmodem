# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from hfhost.recordings import extents
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_longgrid_1215 import COPIED
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261217T053426461839Z-bfdd8f20-408b-455e-a804-31ab83c9503a'
LONG = 13394608
CFO = -3.380420920886121


def capture_dir():
    path = OPERATOR_DATA / 'captures' / RECORD
    return path if path.exists() else COPIED / RECORD


def lane(capture, metadata):
    parts = []
    for name in metadata['segments']:
        stem = Path(name).stem
        held = capture / f'.{stem}.pending.wav'
        if not held.exists():
            held = capture / name
        journal = capture / f'.{stem}.pending.extents'
        if not journal.exists():
            journal = capture / f'{stem}.extents'
        runs = extents(require_input(journal), require_input(held))
        assert runs.rate == FS
        raw = held.read_bytes()
        parts += [(first, np.frombuffer(raw, '<i2', count=count,
                    offset=runs.payload+2*offset)) for first, count, offset in runs.runs]
    audio = np.zeros(max(first+len(pcm) for first, pcm in parts), np.float32)
    for first, pcm in parts:
        audio[first:first+len(pcm)] = pcm/32768.
    return audio


@cache
def recording():
    capture = capture_dir()
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', lane):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


@cache
def long_packet():
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=CFO)
    rx.expected = True
    rx.clock = Clock(Expect.PACKET, LONG, .33, 3.75, CFO)
    origin = LONG-n(.1)
    obs, = [r.observation for r in rx.read_window(recording()[1][origin:LONG+n(3.6)],
        origin, whole=True, reacquire=False, long_fallback=True) if r.observation.frame is not None]
    assert (obs.kind, obs.stream_sample, obs.frame.status.byte, obs.frame.data) == (
        Kind.LONG, LONG, 0x42, b'\x1e'*69)
    return obs


def seeded(turn, rx, entry):
    turn._next = Proposal(Kind.WORD, entry['audio_start'], word='X27',
        state=State.IRS_ANSWER, purpose='repeat-request', current_slot_accepted=False)
    turn.keyed()
    rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244,
                             word='X27', current_slot_accepted=False))
    rx.clock = Clock(Expect.PACKET, LONG+n(3.75), .33, 1.25, CFO)
    temporary = replace(rx.clock, next_due=LONG)
    with rx.scoped_clock(temporary):
        regs = []
        rx._emit(replace(long_packet(), late_decode=True), regs)
        for reg in regs:
            turn.observe(reg, now=13572890)


@pytest.mark.parametrize('late', [False, True])
def test_checked_long_replaces_a_short_clock_even_in_a_scoped_late_read(late):
    # Rows 7/34/43, rule 1: K4MSU 05:34Z's 279.054 c2 fill was
    # checked behind X27 282.461; its next answer is 286.229, not 283.729.
    probe, _, submitted = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 13558124)
    assert read_word(submitted, entry['output_enqueue_sample'], 0.).word == 'X27'
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079)
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=CFO)
    seeded(turn, rx, entry)
    assert (rx.clock.expects, rx.clock.next_due, rx.clock.cycle_s) == (
        Expect.PACKET, LONG+n(3.75), 3.75)
    if not late:
        rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=CFO)
        rx.note_emission(Emission(Kind.WORD, Role.IRS, LONG-n(.325), .244, word='X27'))
        timely, _ = machine(role='irs', breakin='stock', answer_offset=.925,
                            long_answer_offset=3.425, prekey_lead=.079)
        timely._next = Proposal(Kind.WORD, LONG-n(.325), word='X27', state=State.IRS_ANSWER)
        timely.keyed()
        regs = []
        rx._emit(long_packet(), regs)
        for reg in regs:
            timely.observe(reg, now=LONG+n(3.33))
        assert rx.clock.next_due == LONG and rx.clock.cycle_s == 3.75
        current = timely.decide(LONG+n(3.425)-timely.lead)
        assert (current.kind, current.status, current.stream_sample) == (
            Kind.BODY, 0x40, LONG+n(3.425))
    due = LONG+n(7.175)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.kind, proposal.status, proposal.payload, proposal.stream_sample) == (
        Kind.BODY, 0x40, b'', due)
    assert queue.tx_acked_bytes == 0


@pytest.mark.slow
def test_driver_keys_the_owed_long_answer_without_short_silence_decisions():
    # Rows 34/43, rule 1: retain the flown X27, then stop on the first
    # corrected answer, Y27 + empty 0x40 at 279.054 + 3.750 + 3.425.
    probe, audio, _ = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 13558124)
    run = onair._run_p4_link
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:n(287.2)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = CFO
        init = P4Turn.__init__

        def initialize(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            seeded(turn, rx, entry)

        with patch.object(P4Turn, '__init__', initialize):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'longgrid2': str(capture_dir())}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args:
                [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('longgrid2', queue=(), p4_breakin='stock',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed']
    answer, = [e for e in keys if e['at'] > entry['audio_start']]
    assert (answer['kind'], answer['status'], answer['at']) == (Kind.BODY, 0x40, LONG+n(7.175))
    decisions = [e for e in replay.link_events if e['event'] == 'Decision']
    assert [e['at'] for e in decisions] == [LONG+n(3.75)]


@pytest.mark.parametrize('kind,at', [(Kind.SHORT, 327.1537), (Kind.WORD, 302.1537)])
def test_decoded_short_or_word_can_end_the_long_expectation(kind, at):
    # Rule 1 / K4MSU 05:34Z: the checked Y27 and v61/A establish
    # their own short answer slots beside the held long raster.
    probe, audio, _ = recording()
    row = next(h for h in probe['heard'] if h['kind'] == kind and not h['provisional']
               and abs(h['onset_sample']-n(at)) < n(.002))
    at = row['onset_sample']
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=CFO)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, LONG+n(3.425), .244, word='X27'))
    rx._emit(long_packet(), [])
    assert rx.clock.cycle_s == 3.75
    if kind == Kind.WORD:
        obs = read_word(audio, at, CFO)
        assert obs.word == 'Y27'
    else:
        origin = at-n(.1)
        f = p4oracle.robust_at(audio[origin:at+n(.86)], FS, .1, CFO)
        assert (f['p4_value'], f['p4_hdr']) == (61, 'A')
        obs = Observation(kind, FS, origin, f['first_chip'], at, .76, CFO,
            f['coherence'], value=61, header='A', walsh_peak=f['p4_walsh_peak'])
    rx._emit(obs, [])
    assert rx.clock.cycle_s == 1.25 and rx.clock.next_due == obs.stream_sample


@pytest.mark.parametrize('bad', ['weak', 'provisional', 'unexpected', 'stale', 'sender'])
def test_unqualified_long_cannot_replace_the_current_clock(bad):
    # Rule 1: the checked 279.054 long is the positive control; a stale
    # or unqualified observation has no authority over the current turn.
    obs = long_packet()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=CFO)
    rx.note_emission(Emission(Kind.WORD, Role.ISS if bad == 'sender' else Role.IRS,
        LONG+n(7.175 if bad == 'stale' else 3.425), .244, word='X27'))
    old = rx.clock = Clock(Expect.WORD, LONG+n(3.75), .33, 1.25, CFO)
    if bad not in ('sender', 'stale'):
        obs = replace(obs, **{bad: True})
    rx._emit(replace(obs, late_decode=True), [])
    assert rx.clock is old and rx.clock.cycle_s == 1.25
