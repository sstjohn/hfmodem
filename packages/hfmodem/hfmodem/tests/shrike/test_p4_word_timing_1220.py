# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An answer to a P4 packet nobody read keys on the peer's raster.

K4MSU-80 12-20 04:34Z lost its message here. The long at 38.511 was placed by
its training 17.6 ms early and never read, so the held X27 went out 17.6 ms
ahead of the gateway's raster. K4MSU read it as a changed word and went on past
the body we had not read.
"""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, Observation, Role
from hfmodem.shrike.p4turn import ANSWER_S, LONG_ANSWER_S, P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights

FS = onair.FS
LONG = round(LONG_ANSWER_S * FS)
K4MSU_0434 = 'onair-20261220T043438914382Z-08f07cb9-ad04-4034-ab81-47befdee685a'
RASTER, PLACED = 1848519, 1847672

# Raster onset and training placement of each unread packet whose held answer was
# aimed off the raster on 12-19 and 12-20. Each raster runs on from the last packet
# read in that turn. The next long or short read in the turn, where there is one
# (nine of the twelve), agrees within 1.8 ms.
SLIPS = {
    '12-19 00:23Z': (5626456, 5626031),
    '12-19 02:39Z': (6737184, 6736314),
    '12-19 04:46Z': (4128408, 4127268),
    '12-19 05:32Z 36.0': (1728837, 1727977),
    '12-19 05:32Z 81.0': (3888826, 3888081),
    '12-20 03:47Z': (2328709, 2328284),
    '12-20 04:34Z 38.5': (RASTER, PLACED),
    '12-20 04:34Z 49.8': (2388434, 2387149),
    '12-20 06:07Z': (2028787, 2028360),
    '12-20 16:06Z 53.5': (2568893, 2568473),
    '12-20 16:06Z 64.8': (3108893, 3109330),
    '12-20 16:00Z 36.0': (1728978, 1727773),
}


def held(at, slot=None, **kw):
    return Proposal(Kind.WORD, at, word='X27', state=State.IRS_ANSWER, purpose='repeat-request',
                    current_slot=slot, **{'current_slot_accepted': False, **kw})


def unread(at, kind=Kind.LONG):
    return Observation(kind, FS, at, at, at, 3.28, 0., .16, provisional=True, placed=True)


def read_long(at):
    return replace(unread(at), frame=SimpleNamespace(status=SimpleNamespace(protocol=0)),
                   provisional=False)


def keyed_at(proposal, observations=(), *, onset=RASTER, delay=LONG_ANSWER_S, earliest=0, since=0):
    before = read_long(onset - round(3.75 * FS))
    return onair._p4_unread_answer_on_raster(
        proposal, onset, delay, [before, *observations], earliest, since)


@pytest.mark.parametrize('flight', SLIPS)
def test_an_unread_packet_is_answered_on_the_raster(flight):
    raster, placed = SLIPS[flight]
    normal = flight == '12-20 16:00Z 36.0'
    kind, delay = (Kind.NORMAL, ANSWER_S) if normal else (Kind.LONG, LONG_ANSWER_S)
    answer = round(delay * FS)
    got = keyed_at(held(placed + answer, placed), [unread(placed, kind)], onset=raster, delay=delay)
    assert got == raster + answer


def test_a_held_word_with_no_slot_of_its_own_keys_on_the_raster():
    assert keyed_at(held(PLACED + LONG)) == RASTER + LONG


def test_a_read_packet_keeps_its_measured_answer():
    assert keyed_at(held(PLACED + LONG, PLACED), [read_long(PLACED)]) == PLACED + LONG


def test_a_read_short_keeps_its_measured_answer():
    at = RASTER - 600
    read = replace(unread(at, Kind.SHORT), value=49, provisional=False)
    answer = at + round(ANSWER_S * FS)
    assert keyed_at(held(answer, at), [read], delay=ANSWER_S) == answer


def test_a_taking_word_keeps_its_slot():
    take = held(PLACED + LONG, PLACED, current_slot_accepted=True)
    assert keyed_at(take, [unread(PLACED)]) == PLACED + LONG


@pytest.mark.parametrize('ms, trusted', [(-4.4, True), (4.4, True), (-4.5, False), (4.5, False)])
def test_a_placement_is_trusted_within_half_a_symbol(ms, trusted):
    at = RASTER + round(ms * FS / 1000)
    assert keyed_at(held(at + LONG, at), [unread(at)]) == (at if trusted else RASTER) + LONG


def test_no_packet_read_since_our_own_turn_leaves_the_placement():
    assert keyed_at(held(PLACED + LONG, PLACED), [unread(PLACED)], since=RASTER - FS) == PLACED + LONG


def test_a_chirp_read_last_leaves_the_placement():
    # K4MSU-80 12-20 06:07Z: the chirp at 49.773 sits 6.9 ms behind the longs' raster.
    chirp = replace(read_long(2389118), kind=Kind.CHIRP)
    onset, placed = 2569118, 2568787
    assert onair._p4_unread_answer_on_raster(
        held(placed + LONG, placed), onset, LONG_ANSWER_S,
        [read_long(2208939), chirp, unread(placed)], 0) == placed + LONG


def test_an_answer_held_for_another_cycle_is_left_there():
    at = RASTER + LONG + round(1.25 * FS)
    assert keyed_at(held(at)) == at


def test_a_raster_slot_past_keying_is_not_chosen():
    assert keyed_at(held(PLACED + LONG, PLACED), earliest=RASTER + LONG + 1) == PLACED + LONG


def test_k4msu_0434_keys_the_held_x27_on_the_gateway_raster(monkeypatch):
    capture = OPERATOR_DATA / 'captures' / K4MSU_0434
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    audio = arms.tape(capture)[:round(45.9 * FS)]
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 1832919)
    link, init = onair._run_p4_link, P4Turn.__init__

    def suffix(tx, stream, raster):
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = 3.

        def seeded(turn, *a, **kw):
            init(turn, *a, **{**kw, 'prekey_lead': .079})
            turn._opening = turn._opening_source = turn._first_data = False
            turn.state, turn._register = State.IRS_ANSWER, entry['word']
            turn._next = Proposal(Kind.WORD, entry['audio_start'], word=entry['word'],
                                  state=State.IRS_ANSWER)
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244,
                                      word=entry['word']))
            rx.observations.append(read_long(entry['audio_start'] - LONG))
            rx.clock = Clock(Expect.PACKET, RASTER, .035, 3.75, rx.cfo_hz)

        # Undone before the replay restores its own constructor.
        with patch.object(P4Turn, '__init__', seeded):
            return link(tx, stream, raster)

    monkeypatch.setitem(flights.CAPTURES, 'k4msu-80-1220-0434', K4MSU_0434)
    monkeypatch.setattr(flights, '_cache', {})
    monkeypatch.setattr(flights, 'tape', lambda *a: audio.copy())
    monkeypatch.setattr(flights, 'own_transmissions', lambda *a: [
        (e['audio_start'] - 2532, e['audio_end']) for e in probe['emissions']])
    monkeypatch.setattr(onair, '_run_p4_link', suffix)
    replayed = flights.replay(
        'k4msu-80-1220-0434', queue=(), read_partial=.050, p4_breakin='stock',
        p4_answer_offset=ANSWER_S, p4_long_answer_offset=LONG_ANSWER_S,
        tx_timing_plan=TxTimingPlan('ftdx10', 'replay', 7.0, 'rig-profile', 'replay', 'generic',
                                    336, 0, False, 30.0, 1440, 'replay lead', '', '', 7.0))
    keys = [(e['at'], e['word']) for e in replayed.link_events if e['event'] == 'Keyed']
    read = [h['onset_sample'] for h in replayed.heard if h.get('crc_ok')]
    # The next long's CRC passes at 42.259, one cycle and 76 samples from the raster.
    assert keys == [(RASTER + LONG, 'X27'), (read[0] + LONG, 'V27')]


def test_our_last_sending_turn_outlasts_the_receiver_window(monkeypatch):
    rule, calls = onair._p4_unread_answer_on_raster, []

    def spy(proposal, onset, delay, observations, earliest, since):
        calls.append((proposal.stream_sample, since))
        return rule(proposal, onset, delay, observations, earliest, since)

    monkeypatch.setattr(onair, '_p4_unread_answer_on_raster', spy)
    monkeypatch.setattr(flights, '_cache', {})
    replayed = flights.replay('k4msu')
    sent = [e['at'] for e in replayed.link_events
            if e['event'] == 'Keyed' and e['state'] != State.IRS_ANSWER]
    assert calls and all(since == max(at for at in sent if at < answer)
                         for answer, since in calls)
    # The receiver keeps an emission for under twenty seconds.
    assert max(answer - since for answer, since in calls) > 40 * FS
