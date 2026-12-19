# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, Role
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4turn import P4Turn, Proposal, State, ack_word
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4turn import FS
from hfmodem.tests.shrike.test_p4_announced_long_1213 import (
    announcement,
    key,
    receiving,
)
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input


COPIED = FLIGHT_RECORDS / 'flights-1217a'
RECORD = 'onair-20261217T052620986096Z-616ee8e1-fb39-4cf3-ab58-145864b38a03'
P = OPERATOR_DATA / 'captures' / RECORD
if not P.exists():
    P = COPIED / RECORD


@cache
def recording():
    return json.loads(require_input(P / 'p4-probe.json').read_text()), arms.tape(P)


def test_recorded_v52_repeats_keep_u27_on_the_announced_raster_and_receive_c2():
    # Rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z, K4MSU-80
    # 12:52Z and WS8EOC-40 14:23Z keep U27 every 3.750 s.
    # WS8EOC-80 12-17 05:26Z supplies the repeated v52 and c2 chirp.
    probe, audio = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 8250496)
    run = onair._run_p4_link
    plan = TxTimingPlan(
        'ftdx10',
        'replay',
        7.0,
        'rig-profile',
        'replay',
        'generic',
        336,
        0,
        False,
        30.0,
        1440,
        'replay lead',
        '',
        '',
        7.0,
    )

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[: round(192.1 * FS)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = 15.002348252247907
        init = P4Turn.__init__

        def seeded(turn, *a, **kw):
            init(turn, *a, **{**kw, 'prekey_lead': 0.079})
            turn._next = Proposal(
                Kind.WORD, entry['audio_start'], word='X27', state=State.IRS_ANSWER
            )
            turn.keyed()
            rx.note_emission(
                Emission(Kind.WORD, Role.IRS, entry['audio_start'], 0.244, word='X27')
            )
            rx.clock = Clock(Expect.PACKET, 8266088, 0.33, 1.25, rx.cfo_hz)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    def own(*a):
        return [(e['audio_start'] - 2532, e['audio_end']) for e in probe['emissions']]

    with (
        patch.dict(flights.CAPTURES, {'annrep': str(P)}),
        patch.dict(flights._cache, clear=True),
        patch.object(flights, 'tape', lambda *a: audio.copy()),
        patch.object(flights, 'own_transmissions', own),
        patch.object(onair, '_run_p4_link', suffix),
    ):
        replay = flights.replay(
            'annrep',
            queue=(),
            p4_breakin='stock',
            p4_answer_offset=0.925,
            p4_long_answer_offset=3.425,
            tx_timing_plan=plan,
        )
    keys = [
        {k: e[k] for k in ('at', 'kind', 'word')}
        for e in replay.link_events
        if e['event'] == 'Keyed'
    ]
    heard = [h for h in replay.heard if not h['provisional']]
    assert [e['word'] for e in keys[:-1]] == ['U27'] * 5
    assert [e['at'] / FS for e in keys[:-1]] == pytest.approx(
        [173.135, 176.891, 180.641, 184.391, 188.141], abs=0.004
    )
    (chirp,) = [h for h in heard if h['kind'] == Kind.CHIRP and h.get('crc_ok')]
    assert (chirp['counter'], chirp['status'], chirp['data']) == (
        2,
        0x62,
        '3b504d3a20573953534a20563131435835465447354a',
    )
    assert not [
        e
        for e in replay.emissions
        if e['audio_start'] < chirp['onset_sample'] + round(3.28 * FS)
        and e['audio_end'] > chirp['onset_sample']
    ]
    assert chirp['onset_sample'] / FS == pytest.approx(188.465, abs=0.003)
    assert owed.holes(replay) == []
    missing = SimpleNamespace(
        heard=replay.heard,
        link_events=[
            e
            for e in replay.link_events
            if not (e['event'] == 'Keyed' and e['at'] == keys[1]['at'])
        ],
    )
    assert owed.holes(missing) == pytest.approx([176.885], abs=0.008)
    assert keys[-1]['word'] == 'X27'
    assert keys[-1]['at'] == chirp['onset_sample'] + round(3.425 * FS)


@pytest.mark.parametrize('value', range(48, 64))
def test_first_announcement_keys_u27_at_925ms(value):
    # Row 36: k0003 1463.437, S3 4.350; the 12-12 gateway
    # repeats retain that first U27 rather than taking ordinary parity.
    turn, rx = receiving()
    first = announcement(turn, rx, 10 * FS, value=value)
    assert (first.word, first.stream_sample) == ('U27', 10 * FS + round(0.925 * FS))
    key(turn, rx)
    assert rx.clock.cycle_s == 3.75
    assert rx.clock.next_due == 10 * FS + round(
        (1.256 if 52 <= value < 56 else 1.25) * FS
    )


def test_ordinary_taken_short_parity_and_repeated_short_retention():
    # Rows 2/7/35b: KB5LZK-80 12-16 05:33Z keeps the taking
    # word on copies; S1 110.800/112.050 changes it for new packets.
    assert [ack_word(word, 'taken') for word in ('U27', 'X27', 'V27')] == [
        'X27',
        'V27',
        'X27',
    ]
    turn, rx = receiving()
    for at, value, word in (
        (10.0, 13, 'X27'),
        (11.25, 13, 'X27'),
        (12.5, 8, 'V27'),
        (13.75, 8, 'V27'),
    ):
        proposal = announcement(turn, rx, round(at * FS), value=value)
        assert (proposal.word, proposal.stream_sample) == (
            word,
            round((at + 0.925) * FS),
        )
        key(turn, rx)


@pytest.mark.parametrize('register,expected', [('V27', 'X27'), ('X27', 'V27')])
def test_recorded_ordinary_v13_uses_taken_parity_and_keeps_its_word_on_repeat(
    register, expected
):
    # Rows 33/35b: S1 110.800/112.050 changes ordinary taking words;
    # KB5LZK-80 12-16 05:33Z retains them on short copies.
    probe, audio = recording()
    row = next(
        h
        for h in probe['heard']
        if h['onset_sample'] == 1308583 and not h['provisional']
    )
    at = row['onset_sample']
    origin = at - round(0.1 * FS)
    field = p4oracle.robust_at(
        audio[origin : at + round(0.85 * FS)], FS, 0.1, row['cfo_hz']
    )
    assert (field['p4_value'], field['p4_hdr'], field['p4_walsh_peak']) == (13, 'B', 64)

    obs = Observation(
        Kind.SHORT,
        FS,
        origin,
        field['first_chip'],
        origin + field['first_chip'],
        0.76,
        row['cfo_hz'],
        field['coherence'],
        value=13,
        header='B',
        walsh_peak=64,
        placed=True,
    )
    turn, rx = receiving()
    turn._register = register
    for copy in (
        obs,
        replace(
            obs,
            origin=obs.origin + round(1.25 * FS),
            stream_sample=obs.stream_sample + round(1.25 * FS),
        ),
    ):
        regs = []
        rx._emit(copy, regs)
        for reg in regs:
            turn.observe(reg, now=copy.stream_sample + round(0.81 * FS))
        due = copy.stream_sample + round(0.925 * FS)
        assert turn.decide(due - turn.lead).word == expected
        assert key(turn, rx).stream_sample == due


@pytest.mark.parametrize('value', range(48, 64))
def test_accepted_announcement_only_keys_owned_long_slots(value):
    # Rows 4/35b/36, rule 1: the 12-12 VE3KPG/K4MSU/WS8EOC
    # repeats keep U27 and leave fourteen intervening short slots unkeyed.
    turn, rx = receiving()
    assert announcement(turn, rx, 10 * FS, value=value).word == 'U27'
    key(turn, rx)
    onset = rx.clock.next_due
    for copy in range(1, 7):
        at = 10 * FS + copy * round(1.25 * FS)
        proposal = announcement(turn, rx, at, value=value, header='B')
        if copy % 3:
            assert proposal is None
        else:
            due = onset + round(3.425 * FS) + (copy // 3 - 1) * round(3.75 * FS)
            proposal = turn.decide(due - turn.lead)
            assert (proposal.word, proposal.stream_sample) == ('U27', due)
            assert key(turn, rx).word == 'U27'
        assert rx.clock.cycle_s == 3.75
    assert [e.stream_sample for e in rx.emissions] == [
        10 * FS + round(0.925 * FS),
        onset + round(3.425 * FS),
        onset + round(7.175 * FS),
    ]


def test_announced_raster_does_not_prove_peer_data_completion():
    # Row 4 reserves a form; only checked data can establish an offer.
    turn, rx = receiving()
    announcement(turn, rx, 10 * FS, value=52)
    key(turn, rx)
    assert not turn._peer_data_complete()


@pytest.mark.parametrize('partial', [False, True])
def test_unread_short_candidate_cannot_shorten_the_announced_wait(partial):
    # Rows 4/34/35b/36, rule 1: 12-12 VE3KPG/K4MSU/WS8EOC
    # retain U27 on the long raster while the expected form is unread.
    turn, rx = receiving()
    announcement(turn, rx, 10 * FS, value=48)
    key(turn, rx)
    onset = rx.clock.next_due
    unknown = Observation(
        Kind.SHORT,
        FS,
        onset,
        0,
        onset,
        0.81,
        0.0,
        0.4,
        provisional=partial,
        placed=True,
    )
    regs = []
    rx._emit(unknown, regs)
    for reg in regs:
        turn.observe(reg, now=onset + round(0.81 * FS))
    assert (rx.clock.next_due, rx.clock.cycle_s) == (onset, 3.75)
    assert turn.decide(onset + round(0.925 * FS) - turn.lead) is None
    due = onset + round(3.425 * FS)
    turn.silence(due - turn.lead, answer_due=due)
    assert (turn.decide(due - turn.lead).word, key(turn, rx).stream_sample) == (
        'U27',
        due,
    )
