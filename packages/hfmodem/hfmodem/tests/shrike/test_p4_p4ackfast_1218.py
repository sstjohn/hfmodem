# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU-40 12-18 16:00Z: the announced c1 long at 92.859 is CRC'd before its
own +3.425 decision and taken with X27 in that slot, which lets the clean-long
run ask T27 on the next distinct long."""
from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261218T160011915031Z-8ffb92cf-4bc6-4a26-8926-bc1405e8a2c1'
CAPTURE = OPERATOR_DATA / 'captures' / RECORD
TRANSCRIPT = OPERATOR_DATA / 'working' / RECORD / (
    'pactor-p4-bench-k4msu-40-force-20261218T160011Z-p4-mail-replica--'
    '8ffb92cf-4bc6-4a26-8926-bc1405e8a2c1.log')
SHORT = 4397251         # v49/B, the announcing short's fourth copy
LONG = 4457251          # c1, status 0x61, predicted onset
DUE = 4621651           # LONG + 3.425 s: TX[63]'s audio start
C1 = '3b504d3a20573953534a204449484245593649433350332034333330207361756c2e73746a6f686e'
# The flight's own costs: capture lag in front of the 96.608 copy's timely
# long read, where nothing preceded it, and the 92.859 cycle's reader times
# (read_repeat_short 56.6 ms over three calls; SF8 placement 26.9 ms; SF16
# prefix 18.6 ms).
LAG = .0205
COSTS = dict(read_repeat_short=.0189, sf8=.0269, long=.0186)


@cache
def flight():
    with patch.object(arms, '_lane_tape', lane):
        audio = arms.tape(CAPTURE)
    events = [json.loads(line[len('tx_event '):]) for line in
              require_input(TRANSCRIPT).read_text().splitlines() if line.startswith('tx_event ')]
    events = [e for e in events if e.get('event') == 'completed' and 'audio_start_sample' in e]
    return audio, events


def replay(tmp_path, lag=LAG):
    audio, events = flight()
    entry, = [e for e in events if e['audio_start_sample'] == 4441651]
    opening = dict(kind='word', word='U27', audio_start=entry['audio_start_sample'],
                   audio_end=entry['audio_end_sample'])
    (tmp_path / 'p4-probe.json').write_text(json.dumps(dict(emissions=[opening], heard=[])))
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic',
        336, 0, False, 30., 1440, 'replay lead', '', '', 7.)
    run = onair._run_p4_link

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:round(101.5*FS)]
        stream.pos = stream.wall = opening['audio_end']
        # The flight's clocks: notice 1,476, settle 40 ms + 7 ms correction,
        # so the cycle's last read stops 49.0 ms before the key.
        stream.key_notice, stream.tx_latency_n = 1476, 336
        tx.settle = .040
        take = stream.take_until

        def capture(end):
            part = take(end)
            stream.wall = max(stream.wall, stream.pos+round(lag*FS))
            return part

        stream.take_until = capture
        tx.p4_probe.received = []
        # The flight's receive buffer reached back past the long's pre-roll.
        held = opening['audio_end'] - FS
        tx.p4_probe.handoff_audio = held, stream.audio[held:opening['audio_end']].copy()
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = 3.94

        def charged(method, cost, cache=None):
            def call(*args, **kwargs):
                key = None if rx.clock is None else (rx.clock.next_due, rx.clock.cfo_hz)
                fresh = cache is None or key not in getattr(rx, cache)
                result = method(*args, **kwargs)
                if fresh:
                    stream.wall = stream.sample_now()+round(cost*FS)
                return result
            return call

        rx.read_repeat_short = charged(rx.read_repeat_short, COSTS['read_repeat_short'])
        rx.prepare_long = charged(rx.prepare_long, COSTS['long'], '_long_prepared')
        rx.prepare_sf8 = charged(rx.prepare_sf8, COSTS['sf8'], '_sf8_prepared')
        init = P4Turn.__init__

        def initialize(turn, *args, **kwargs):
            init(turn, *args, **kwargs)
            turn._next = Proposal(Kind.WORD, opening['audio_start'], word='U27',
                state=State.IRS_ANSWER, accepted_target=SHORT, current_slot=SHORT,
                peer_control=49)
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, opening['audio_start'], .242,
                accepted_target=SHORT, current_slot=SHORT, word='U27'))
            rx._announced_short = 49, SHORT
            rx.clock = Clock(Expect.PACKET, LONG, .33, 3.75, 3.94)

        with patch.object(P4Turn, '__init__', initialize):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'p4ackfast': str(tmp_path)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args:
                [(e['ptt_start_sample'], e['audio_end_sample']+1200) for e in events]), \
            patch.object(onair, '_run_p4_link', suffix):
        return flights.replay('p4ackfast', queue=(), p4_breakin='stock', p4_data='long',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)


def test_flight_c1_long_is_answered_x27_in_its_own_slot(tmp_path):
    probe = replay(tmp_path)
    heard = [h for h in probe.heard if abs(h['onset_sample']-LONG) < FS//10 and h.get('crc_ok')]
    assert heard and heard[0]['data'] == C1
    keyed = [e for e in probe.link_events if e['event'] == 'Keyed']
    answer, = [e for e in keyed if abs(e['at']-DUE) < round(.01*FS)]
    assert answer['word'] == 'X27'
    assert not any(e['event'] == 'answer-deferred' and abs(e['at']-LONG) < FS//10
                   for e in probe.link_events)


@cache
def c1():
    audio, _ = flight()
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=3.94)
    rx.expected = True
    rx.clock = Clock(Expect.PACKET, LONG, .33, 3.75, 3.94)
    origin = LONG - round(.1*FS)
    obs, = [r.observation for r in rx.read_window(audio[origin:LONG+round(3.6*FS)],
        origin, whole=True, reacquire=False, long_fallback=True)
        if r.observation.frame is not None]
    assert (obs.kind, obs.frame.status.byte, obs.frame.data.hex()) == (Kind.LONG, 0x61, C1)
    return obs


def test_timely_c1_opens_the_clean_long_run_that_asks_t27():
    # Row 39 asks up on the second distinct clean long of a form. The flight's
    # late c1 could not open that run; the c2 that would follow is synthetic.
    first = c1()
    c2 = replace(first, stream_sample=first.stream_sample+round(3.75*FS),
                 frame=replace(first.frame, data=bytes(reversed(first.frame.data))))
    turn, _ = machine(data='long', long_level=3, normal_long=True)
    assert not turn._clean_long_up(first)
    assert turn._clean_long_up(c2)
    turn, _ = machine(data='long', long_level=3, normal_long=True)
    assert not turn._clean_long_up(replace(first, late_decode=True))
    assert not turn._clean_long_up(c2)
