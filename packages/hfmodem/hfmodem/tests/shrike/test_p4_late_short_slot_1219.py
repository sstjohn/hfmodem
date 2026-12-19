# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU-40 12-19 15:32Z: a short read late for planning keeps its own slot.

K4MSU repeated v5/B every 1.25 s from 132.8 s. Each read completed about
0.853 s after the short's onset, 7 ms past the planning instant of its
+0.925 answer and 11 ms before that key's admission. With our turn wanted,
the answer slot came from the break-in phase, which floors at the planning
instant, so the decision rolled to +2.175. That slot answered no packet of
its own and held the register V27; the short between went unread, and the
read 0.325 s after that key rolled again. V27 went out every 2.5 s, every
other slot was silent, and K4MSU repeated v5/B for 40 s because no changed
word ever took it.

The suffix replays the tape from our 147.482 V27 with each partial read
charged 50 ms, which reproduces the flight's keys exactly before the fix.
"""
from functools import cache
import json
from unittest.mock import patch

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4turn import FS

CAPTURE = OPERATOR_DATA / 'captures' / 'onair-20261219T153244545045Z-ae08bf64-b39b-4924-9f93-82116d67922e'
SEED, END = 147.482, 160.


@cache
def recording():
    probe = json.loads(require_input(CAPTURE / 'p4-probe.json').read_text())
    return probe, arms.tape(CAPTURE)


def replay(read_partial):
    probe, audio = recording()
    entry = min(probe['emissions'], key=lambda e: abs(e['audio_start'] - round(SEED * FS)))
    following = min(h['onset_sample'] for h in probe['heard']
                    if h['onset_sample'] > entry['audio_start'])
    plan = TxTimingPlan('ftdx10', 'replay', 7.0, 'rig-profile', 'replay', 'generic', 336, 0,
                        False, 30.0, 1440, 'replay lead', '', '', 7.0)
    run = onair._run_p4_link

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:round(END * FS)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = .11
        init = P4Turn.__init__

        def seeded(turn, *a, **kw):
            init(turn, *a, **{**kw, 'prekey_lead': .079})
            turn._opening = turn._opening_source = turn._first_data = False
            turn.state = State.IRS_ANSWER
            turn._register = entry['word']
            turn._next = Proposal(Kind.WORD, entry['audio_start'], word=entry['word'],
                                  state=State.IRS_ANSWER)
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244,
                                      word=entry['word']))
            rx.clock = Clock(Expect.PACKET, following, .33, 1.25, rx.cfo_hz)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    def own(*a):
        return [(e['audio_start'] - 2532, e['audio_end']) for e in probe['emissions']]

    with (patch.dict(flights.CAPTURES, {'k4msu-40-1219': str(CAPTURE)}),
          patch.dict(flights._cache, clear=True),
          patch.object(flights, 'tape', lambda *a: audio.copy()),
          patch.object(flights, 'own_transmissions', own),
          patch.object(onair, '_run_p4_link', suffix)):
        # Mail waits behind the gateway's turn, so our break-in phase is live.
        return flights.replay('k4msu-40-1219', queue=((0., b'FC EM 12345 678 0\r'),),
                              read_partial=read_partial, p4_breakin='stock',
                              p4_answer_offset=.925, p4_long_answer_offset=3.425,
                              tx_timing_plan=plan)


def test_k4msu_late_reads_of_repeated_v5_key_every_short_slot():
    probe = replay(.050)
    keys = [(e['at'], e['word']) for e in probe.link_events if e['event'] == 'Keyed']
    shorts = [h['onset_sample'] for h in probe.heard
              if not h['provisional'] and h['kind'] == Kind.SHORT and h.get('value') == 5]
    # The tape's v5/B every 1.25 s, the ones between the flight's reads included.
    assert [round(at / FS, 2) for at in shorts] == [
        147.81, 149.06, 150.31, 151.56, 152.81, 154.06, 155.31, 156.56, 157.81, 159.06]
    assert [at for at, _ in keys] == [at + round(.925 * FS) for at in shorts]
    # Each read short is this slot's packet: a changed word takes it (rule 3).
    assert {word for _, word in keys} == {'X27'}
    assert owed.holes(probe) == []
    decisions = [e for e in probe.link_events if e['event'] == 'Decision']
    assert all(e['owned_due'] - e['at'] == round(.925 * FS) for e in decisions)
