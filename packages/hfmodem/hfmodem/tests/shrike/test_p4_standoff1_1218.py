# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_announced_long_1213 import announcement, key, n, receiving
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4turn import FS, body
from hfmodem.tests.evidence import OPERATOR_DATA, require_input


RECORD = 'onair-20261218T053349623384Z-679e95bd-b0ae-4f35-9473-41691fd7d2e3'
P = OPERATOR_DATA / 'captures' / RECORD
PLAN = TxTimingPlan('ftdx10', 'replay', 7.0, 'rig-profile', 'replay', 'generic', 336, 0,
                    False, 30.0, 1440, 'replay lead', '', '', 7.0)


@cache
def recording():
    return json.loads(require_input(P / 'p4-probe.json').read_text()), arms.tape(P)


def replay(after, register, expect, cycle, end, **costs):
    """Replay the flight from the emission keyed at ``after`` with its taking
    word already committed and the receive clock it left."""
    probe, audio = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == after)
    run = onair._run_p4_link

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:round(end*FS)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = 0.20787867955044192
        init = P4Turn.__init__

        def seeded(turn, *a, **kw):
            init(turn, *a, **{**kw, 'prekey_lead': 0.079})
            turn._next = Proposal(Kind.WORD, after, word=register, state=State.IRS_ANSWER)
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, after, 0.244, word=register))
            rx.clock = Clock(Expect.PACKET, expect, (expect-after)/FS, cycle, rx.cfo_hz)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    def own(*a):
        return [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]

    with (patch.dict(flights.CAPTURES, {'standoff1': str(P)}),
          patch.dict(flights._cache, clear=True),
          patch.object(flights, 'tape', lambda *a: audio.copy()),
          patch.object(flights, 'own_transmissions', own),
          patch.object(onair, '_run_p4_link', suffix)):
        return flights.replay('standoff1', queue=(), p4_breakin='stock',
                              p4_answer_offset=0.925, p4_long_answer_offset=3.425,
                              tx_timing_plan=PLAN, **costs)


def keys(replay):
    return [(e['at'], e['word']) for e in replay.link_events if e['event'] == 'Keyed']


def test_record_v55_keys_u27_in_its_own_answer_slot_and_owns_the_announced_clock():
    # Rows 4/36: F's v55/A at 79.764 draws U27 at +0.925 (80.689); the
    # flight refused that slot and first keyed U27 at 81.939. The repeat
    # then rides the announced chirp at 79.764 + 1.256 + 3.425.
    result = replay(3633387, 'X27', 3648988, 3.75, 86.5,
                    read_partial=.0306, read_window=.0028)
    assert not [e for e in result.link_events if e['event'] == 'Refused']
    assert keys(result)[1:3] == [(3873088, 'U27'), (4053376, 'U27')]


@pytest.mark.parametrize('provisional', [False, True])
def test_unpublished_checked_short_ends_a_stale_chirp_guess(provisional):
    # Rule 1, F 80.689: the fallback armed before v55/A read was refused for
    # the c1 chirp guessed at 79.771; the checked v55/A at 79.764 that
    # missed publication had already ended that raster. An unchecked read
    # proves nothing and leaves the guess protected.
    m, rx = receiving()
    announcement(m, rx, n(10), 53)
    key(m, rx)
    chirp = rx.clock.next_due
    result = []
    rx._emit(replace(body(chirp).observation, kind=Kind.CHIRP), result)
    for reg in result:
        m.observe(reg, now=chirp + n(3.3))
    due = chirp + n(3.425)
    m.silence(due - m.lead, answer_due=due)
    m.decide(due - m.lead)
    key(m, rx)
    short = chirp + n(3.75) - 300
    slot = short + n(.925)
    fallback = m.arm(slot, now=slot - m.lead)
    assert (fallback.word, fallback.purpose) == ('X27', 'repeat-request')
    obs = Observation(Kind.SHORT, FS, 0, short, short, .76, 0., .7, value=55, header='A',
                      placed=True, walsh_peak=64, provisional=provisional)
    result = []
    rx._emit(obs, result)
    now = slot - n(.061)
    m.replace(slot, [(reg, now) for reg in result], now=now, publishable=lambda: False)
    assert m.arm(slot) is fallback
    assert m.decision_view.peer_phase.kind == Kind.CHIRP
    assert m.peer_span_fits(fallback, 11621, 4800) is not provisional


def test_same_flight_v53_draws_u27_then_its_chirp_is_taken():
    # Rows 4/36: F's own v53 at 44.764 -> U27 45.689 -> c1 chirp 46.019
    # (+1.255) -> X27 at 49.444.
    result = replay(2133120, 'V27', 2148720, 1.25, 50.0)
    assert keys(result)[:2] == [(2193088, 'U27'), (2373317, 'X27')]
    (chirp,) = [h for h in result.heard if h['kind'] == Kind.CHIRP and h.get('crc_ok')
                and not h['provisional']]
    assert (chirp['onset_sample'], chirp['status'], chirp['counter']) == (2208917, 0x61, 1)


def test_s1_v59_draws_one_u27_then_its_sf8_is_answered_at_3425ms():
    # Rows 4/36, S1 10-02: v59 94.600 -> U27 95.530 -> SF8 c3 95.849
    # -> X27 99.280.
    m, rx = receiving()
    first = announcement(m, rx, n(94.6), 59)
    assert first.word == 'U27'
    assert first.stream_sample / FS == pytest.approx(95.5298, abs=.006)
    key(m, rx)
    onset = rx.clock.next_due
    assert rx.clock.cycle_s == 3.75
    assert onset / FS == pytest.approx(95.849, abs=.002)
    result = []
    rx._emit(replace(body(onset).observation, kind=Kind.LONG), result)
    for reg in result:
        m.observe(reg, now=onset + n(3.3))
    due = onset + n(3.425)
    m.silence(due - m.lead, answer_due=due)
    taken = m.decide(due - m.lead)
    assert taken.word == 'X27'
    assert taken.stream_sample / FS == pytest.approx(99.2795, abs=.006)
