# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261217T053156989212Z-4fb924d0-00cc-4e1b-8b11-52f22f47877d'
COPIED = FLIGHT_RECORDS / 'flights-1217a'
ANNOUNCEMENT = 2568780
CFO = 5.801831824369085


def capture_dir():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not capture.exists():
        capture = COPIED / RECORD
    return capture


@cache
def recording():
    capture = capture_dir()
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


def receiving(at):
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079)
    turn._next = Proposal(Kind.WORD, at, word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=CFO)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, at, .244, word='V27'))
    rx.clock = Clock(Expect.WORD, ANNOUNCEMENT, .33, 1.25, CFO)
    return turn, queue, rx


def read(rx, at, duration):
    origin = at-n(.1)
    return rx.read_window(recording()[1][origin:at+n(duration)], origin,
                          whole=True, reacquire=False, long_fallback=True)


def read_short(rx, at):
    origin = at-n(.1)
    field = p4oracle.robust_at(recording()[1][origin:at+n(.85)], FS, .1, CFO)
    obs = Observation(Kind.SHORT, FS, origin, field['first_chip'],
        origin+field['first_chip'], .76, CFO, field['coherence'],
        value=field['p4_value'], header=field['p4_hdr'], walsh_peak=field['p4_walsh_peak'])
    regs = []
    rx._emit(obs, regs)
    return regs


def key(turn, rx):
    sent = turn.keyed()
    rx.note_emission(Emission(sent.kind, Role.IRS, sent.stream_sample, .244,
        current_slot=sent.current_slot, current_slot_accepted=sent.current_slot_accepted,
        word=sent.word))
    return sent


def test_row36_recorded_v49_before_its_answer_keys_u27_and_reserves_the_announced_long():
    # Rows 4/36, rules 1-3: VE3KPG-80 12-17 v49/B at 53.516;
    # k0003 1463.437->U27 1464.361->SL3 1464.688 is the stock control.
    turn, queue, rx = receiving(ANNOUNCEMENT-n(.325))
    regs = read_short(rx, ANNOUNCEMENT)
    short, = [r for r in regs if r.observation.kind == Kind.SHORT]
    assert (short.observation.value, short.observation.header) == (49, 'B')
    assert short.observation.stream_sample == ANNOUNCEMENT
    assert rx.clock.expects == Expect.PACKET
    for reg in regs:
        turn.observe(reg, now=ANNOUNCEMENT+n(.81))
    due = ANNOUNCEMENT+n(.925)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.word, proposal.stream_sample) == ('U27', due)
    assert key(turn, rx).word == 'U27'
    onset = ANNOUNCEMENT+n(1.25)
    assert (rx.clock.expects, rx.clock.next_due, rx.clock.cycle_s) == (Expect.PACKET, onset, 3.75)
    for offset in (.925, 2.175):
        assert turn.decide(onset+n(offset)-turn.lead) is None
    answer = onair._p4_link_due(turn, {}, onset, 3.425, onset, turn.lead, False)
    assert answer == onset+n(3.425)
    turn.silence(answer-turn.lead, answer_due=answer)
    proposal = turn.decide(answer-turn.lead)
    assert (proposal.word, proposal.stream_sample) == ('U27', answer)
    assert queue.tx_acked_bytes == 0


def test_row34_late_v49_replaces_the_word_clock_then_reads_the_recorded_chirp():
    # Rows 3/4/34/36: the flown V27 at 54.441 preceded the v49 read;
    # the peer then keyed v53/A at 54.766, and chirps at 56.022/59.769.
    # Rule 1 keeps +3.425 answers; no stock tape covers decoder lateness.
    probe, _, submitted = recording()
    fallback = next(e for e in probe['emissions'] if e['audio_start'] == 2613182)
    assert read_word(submitted, fallback['output_enqueue_sample'], 0.).word == 'V27'
    turn, queue, rx = receiving(fallback['audio_start'])
    old = rx.clock
    with rx.scoped_clock(old):
        regs = read_short(rx, ANNOUNCEMENT)
    for reg in regs:
        turn.observe(reg, now=2626946)
    onset = ANNOUNCEMENT+n(1.25)
    assert rx.clock is not old
    assert (rx.clock.expects, rx.clock.next_due, rx.clock.cycle_s) == (Expect.PACKET, onset, 3.75)
    regs = read(rx, onset, .85)
    short, = [r for r in regs if r.observation.kind == Kind.SHORT]
    assert (short.observation.value, short.observation.header) == (53, 'A')
    for reg in regs:
        turn.observe(reg, now=onset+n(.81))
    due = short.observation.stream_sample+n(.925)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.word, proposal.stream_sample) == ('U27', due)
    key(turn, rx)
    chirp = rx.clock.next_due
    assert chirp/FS == pytest.approx(56.022, abs=.003)
    assert rx.clock.expects == Expect.PACKET and rx.clock.cycle_s == 3.75
    regs = read(rx, chirp, 3.355)
    packet, = [r for r in regs if r.observation.frame is not None]
    obs = packet.observation
    assert (obs.kind, obs.frame.status.byte, obs.frame.data) == (
        Kind.CHIRP, 0x61, b'RMS Trimode 1.4.4.9\r\nW')
    for reg in regs:
        turn.observe(reg, now=obs.stream_sample+n(3.33))
    due = obs.stream_sample+n(3.425)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.kind, proposal.word) == (Kind.WORD, 'X27')
    assert proposal.stream_sample == due
    key(turn, rx)
    assert rx.clock.next_due == obs.stream_sample+n(3.75)
    assert all(e.stream_sample >= obs.stream_sample+n(3.425)
               or e.stream_sample+n(e.duration_s) <= obs.stream_sample for e in rx.emissions)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('at', [58.51625, 62.26625])
def test_wrong_long_windows_are_unread_but_the_correct_chirp_phase_has_crc(at):
    # Row 4/rule 1: VE3KPG's v53 announces the 56.022 chirp raster;
    # 58.516/62.266 are inside those packets, not packet onsets.
    _, _, rx = receiving(ANNOUNCEMENT-n(.325))
    rx.clock = Clock(Expect.PACKET, n(at), .33, 3.75, CFO)
    assert not [r for r in read(rx, n(at), 3.6) if r.observation.frame is not None]
    onset = n(59.77125 if at < 60 else 63.52125)
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=CFO)
    rx.expected = True
    rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, CFO)
    packet, = [r.observation for r in read(rx, onset, 3.6) if r.observation.frame is not None]
    assert packet.kind == Kind.CHIRP
    assert packet.frame.status.byte == 0x61
    assert packet.frame.data == b'RMS Trimode 1.4.4.9\r\nW'
    assert packet.stream_sample/FS == pytest.approx(onset/FS, abs=.003)


@pytest.mark.parametrize('bad', ['provisional', 'weak', 'unexpected', 'header', 'sender', 'stale'])
def test_unqualified_announcement_cannot_replace_the_word_clock(bad):
    # Rules 1-3: only a current, checked peer announcement establishes the
    # long expectation; the 53.516 tape supplies the unchanged valid control.
    _, _, rx = receiving(ANNOUNCEMENT-n(.325))
    short = read_short(rx, ANNOUNCEMENT)[0].observation
    rx = receiving(ANNOUNCEMENT-n(.325))[2]
    if bad == 'header':
        short = replace(short, header='?')
    elif bad == 'sender':
        rx.last_emission = replace(rx.last_emission, role=Role.ISS)
    elif bad == 'stale':
        rx.last_emission = replace(rx.last_emission, stream_sample=ANNOUNCEMENT+n(2.175))
    else:
        short = replace(short, **{bad: True})
    old = rx.clock
    rx._emit(short, [])
    assert rx.clock is old and rx.clock.expects == Expect.WORD


@pytest.mark.slow
def test_driver_recovers_the_first_recorded_chirp_after_the_late_v49():
    # Rows 3/4/34/36, rule 1: replay behind the flown 54.441 V27;
    # v53/A still draws the flown U27, then the 56.022 chirp draws X27.
    # Stop at that changed answer; subsequent taped replies answer old U27.
    probe, audio, _ = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 2613182)
    run = onair._run_p4_link
    delivered = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:n(59.7)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        tx.p4_link_host.deliver = delivered.append
        receiver = tx.sessrx.p4
        receiver.new_call()
        receiver.cfo_hz = CFO
        init = P4Turn.__init__

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            turn._next = Proposal(Kind.WORD, entry['audio_start'], word='V27',
                state=State.IRS_ANSWER, purpose='repeat-request')
            turn.keyed()
            receiver.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'],
                                            .244, word='V27'))
            receiver.clock = Clock(Expect.WORD, ANNOUNCEMENT, .33, 1.25, CFO)
            old = receiver.clock
            with receiver.scoped_clock(old):
                for reg in read_short(receiver, ANNOUNCEMENT):
                    turn.observe(reg, now=2626946)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    def own_spans(*args):
        return [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]

    with patch.dict(flights.CAPTURES, {'longgrid': str(capture_dir())}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', own_spans), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('longgrid', queue=(), p4_breakin='stock',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed']
    chirp, = [h for h in replay.heard if h['kind'] == Kind.CHIRP and h.get('crc_ok')]
    onset = chirp['onset_sample']
    answer, = [e for e in keys if abs(e['at']-onset-n(3.425)) < n(.003)]
    assert answer['word'] == 'X27' and answer['current_slot_accepted']
    assert answer['at'] == onset+n(3.425)
    assert not [e for e in replay.emissions if e['audio_start'] < onset+n(3.3075)
                and e['audio_end'] > onset]
    assert any(e['word'] == 'U27' and e['at']/FS == pytest.approx(55.691, abs=.003) for e in keys)
    assert b''.join(delivered) == b'RMS Trimode 1.4.4.9\r\nW'
