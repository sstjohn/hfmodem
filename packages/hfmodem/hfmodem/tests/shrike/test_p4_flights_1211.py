# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The 2026-12-11 80 m flights replayed: K4MSU 04:26Z, WS8EOC 04:29Z,
WS8EOC 06:02Z and K4MSU 06:37Z. Nothing decoded draws the register again;
ordinary taking words change it, while announcements keep U27."""

from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Role, NO_DECODE_REASON
from hfmodem.shrike.p4turn import Kind, P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import BASE, FS

pytestmark = pytest.mark.slow


SECONDS = {'k4msu-80-1211': 125, 'ws8eoc-80-1211': 250, 'ws8eoc-80-1211-0602': 112,
           'k4msu-80-1211-0637': 39}
LATE = {'k4msu-80-1211-2326': 50, 'ws8eoc-80-1211-2328': 60}


@cache
def replay(name, cost):
    with patch.dict(owed.FLIGHTS, SECONDS):
        return owed.replay(name, cost)


@cache
def late(name):
    with patch.dict(SECONDS, LATE):
        return led.__wrapped__(name, 30)


@cache
def led(name, lead_ms):
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        float(lead_ms), round(lead_ms * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        return replay.__wrapped__(name, BASE)


def keyed(probe, kind=None):
    return [(round(e['at'] / FS, 3), e) for e in probe.link_events
            if e['event'] == 'Keyed' and (kind is None or e['kind'] == kind)]


def at(probe, second):
    return next(e for s, e in keyed(probe) if abs(s - second) < .02)


def test_k4msu_v38_repeats_on_b():
    shorts = [e['header'] for _, e in keyed(replay('k4msu-80-1211', BASE), Kind.SHORT)
              if e['value'] == 38]
    assert shorts[:3] == ['A', 'B', 'B']


def test_ws8eoc_a_decoded_v5_draws_the_word_the_register_is_not():
    # 11.938 on air: V27 to the decoded v5 with the register at V27.
    probe = replay('ws8eoc-80-1211', BASE)
    assert (at(probe, 10.688)['word'], at(probe, 11.938)['word']) == ('V27', 'X27')


def test_ws8eoc_0602_announcing_shorts_keep_u27_on_the_announced_raster():
    # The 12-11 tape cannot assign the failure to advance to U27 selection.
    probe = replay('ws8eoc-80-1211-0602', BASE)
    # Class B, row 46 / WS8EOC 06:02Z 20.361/21.611 V27s:
    # the former full-tape receive-role assumption has no authority after
    # this sender recovery. Row 37 still owns the flown v53 window below.
    first = next(e for s, e in keyed(probe, Kind.SHORT) if s > 20)
    announce = min(h['onset_sample'] for h in probe.heard
                   if h['kind'] == Kind.SHORT and h.get('value') == 49 and not h['provisional'])
    assert (first['at'], first['value'], first['header']) == (
        announce+round((1.25+3.425)*FS), 13, 'A')
    probe = announcing_window(probe)
    words = [(s, e['word']) for s, e in keyed(probe, Kind.WORD) if 79 < s < 109]
    # Class B, rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
    # K4MSU-80 12:52Z and WS8EOC-40 14:23Z retain U27 at 3.750 s.
    assert [word for _, word in words] == ['U27'] * 8
    assert [s for s, _ in words] == pytest.approx(
        [80.038, 83.794, 87.544, 91.294, 95.044, 98.794, 102.544, 106.294], abs=.006)


def announcing_window(probe):
    name = 'ws8eoc-80-1211-0602'
    entry = max((e for e in probe.flight_emissions if e['audio_start'] < 79*FS),
                key=lambda e: e['audio_start'])
    assert (entry['kind'], entry['word'], entry['audio_start']) == (Kind.WORD, 'U27', 3781811)
    capture = OPERATOR_DATA/'captures'/flights.CAPTURES[name]
    recorded = json.loads(require_input(capture/'p4-probe.json').read_text())
    cfo = next(h['cfo_hz'] for h in recorded['heard'] if h.get('value') == 53)
    run, init = onair._run_p4_link, P4Turn.__init__
    def suffix(tx, stream, raster):
        stream.pos = stream.wall = entry['audio_end']
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        def seeded(turn, *args, **kwargs):
            init(turn, *args, **kwargs)
            # Row 37 / WS8EOC 06:02Z: the submitted U27 immediately
            # precedes the first taped v53; its receiver turn owns this window.
            turn._open_receive_epoch(entry['audio_start'])
            turn._next = Proposal(Kind.WORD, entry['audio_start'], word='U27', state=State.IRS_ANSWER)
            turn.keyed()
            rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244, word='U27'))
            rx.cfo_hz = cfo
            rx.clock = Clock(Expect.PACKET, entry['audio_start']+round(.325*FS), .33, 1.25, cfo)
        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)
    with patch.object(onair, '_run_p4_link', suffix):
        return replay.__wrapped__(name, BASE)


@pytest.mark.parametrize('data', ['long', 'chirp'])
def test_row18_empty_short_hold_does_not_start_the_configured_long_class_form(data):
    from hfmodem.tests.shrike.test_p4turn import machine, word

    # Row 18 keeps an empty sender in short-class idle; row 23 fill continues
    # a long-class run only after that form has actually been keyed.
    m, _ = machine(data=data, breakin='stock', answer_offset=.925)
    m._idle(0, offer=True)
    idle = m.keyed()
    # Rule 1: the whole word is ready before the next slot's 74 ms prekey lead.
    m.observe(word('X27', round(.925 * FS), responds_to=idle.stream_sample),
              now=round((.925 + .240) * FS))
    p = m.keyed()
    assert (p.kind, p.status, p.payload, p.state) == (Kind.NORMAL, 0x41, b'', State.ISS_HOLD)
    assert p.stream_sample == round(1.25 * FS)


def test_k4msu_0637_v7_goes_again_until_x27_then_v38_with_header_a():
    # On air v38 went on the first T27 and drew Z27 ten times and no greeting.
    # K4MSU answered T27 to every v7 and keyed X27 at 21.01, 8.45 s after it.
    probe = replay('k4msu-80-1211-0637', BASE)
    shorts = [(s, e['value'], e['header']) for s, e in keyed(probe, Kind.SHORT)]
    assert len(shorts) == 21
    assert all(abs(s - 13.808 - 1.25 * i) < .002 for i, (s, _, _) in enumerate(shorts))
    assert [(v, h) for _, v, h in shorts] == (
        [(7, 'B')] * 6 + [(38, 'A')] + [(38, 'B')] * 14)


@pytest.mark.parametrize('lead_ms', [0, 30])
def test_k4msu_v60_behind_our_request_is_heard_at_either_placement_lead(lead_ms):
    # K4MSU keyed v60 at 79.759 on the raster we watched after our request at
    # 73.185. The lead moves only when our keys leave; what is heard and every
    # slot keyed after it stay as at no lead.
    probe = led('k4msu-80-1211', lead_ms)
    assert any(row['kind'] == Kind.SHORT and row.get('value') == 60 and not row['provisional']
               and abs(row['onset_sample'] / FS - 79.759) < .005 for row in probe.heard)
    slots = [s for s, _ in keyed(probe)]
    # Class B, rows 4/35b/36, rule 1: the 12-12 VE3KPG/K4MSU/WS8EOC
    # repeats retain U27 on the announced raster, not every short copy.
    assert at(probe, 80.685)['word'] == 'U27'
    announced_answers = [e for s, e in keyed(probe) if 80 < s < 123]
    assert announced_answers and all(e['word'] == 'U27' for e in announced_answers)
    assert not [s for s in slots if 123.518 <= s < 126.8]
    assert probe.reason != NO_DECODE_REASON


def requests(probe):
    return [s for s, e in keyed(probe)
            if e['kind'] == Kind.BODY and e['status'] == 0x40 and e['state'].name.startswith('IRS')
            or e['kind'] == Kind.WORD and e['word'] == 'Y27']


def test_k4msu_announcing_shorts_draw_the_register_rule_and_no_request():
    # On air the gateway kept sending v60 and v52 under requests keyed in
    # these slots, waiting for U27.
    probe = led('k4msu-80-1211', 30)
    assert at(probe, 80.685)['word'] == 'U27'
    # Class B, rows 4/35b/36: stock 12-12 repeat sequences keep U27
    # and leave the two intervening short answer slots empty.
    words = [(s, e['word']) for s, e in keyed(probe) if 102 < s < 123]
    assert words and all(word == 'U27' for _, word in words)
    assert all(b-a == pytest.approx(3.75, abs=.008)
               for (a, _), (b, _) in zip(words, words[1:]))
    assert not [s for s in requests(probe) if 80 < s < 125]


@pytest.mark.parametrize('name', [*owed.FLIGHTS, *SECONDS])
def test_no_request_answers_a_short_announcing_a_long(name):
    probe = led(name, 30) if name in SECONDS else replay(name, BASE)
    announced = [row['onset_sample'] / FS for row in probe.heard
                 if row['kind'] == Kind.SHORT and not row['provisional']
                 and 48 <= (row.get('value') or 0) < 64]
    assert not [s for s in requests(probe) if any(abs(s - .925 - a) < .02 for a in announced)]


# Open, and pinned so no other slot joins them. 38.185 and 39.435: after an
# unread normal at 36.010 the clock stays on the gateway's long cycle and no
# decision meets them. The rest: our request unanswered after its fourth copy,
# the next word slot carries energy, is read as a packet on the word raster,
# and the request comes due after that read's decision.
# Class B, rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
# K4MSU-80 12:52Z and WS8EOC-40 14:23Z leave intervening short slots
# unowned after U27; they are not holes in the announced raster.
UNKEYED = {'k4msu-80-1211': [38.185, 39.435, 74.435, 75.685, 76.935, 78.185, 79.435,
                           ],
           # Class B, rule 1 / WS8EOC-80 12-11 04:29Z: the
           # continued packet raster owns each of these long answer slots.
           'ws8eoc-80-1211': []}


@pytest.mark.parametrize('name', SECONDS)
def test_no_slot_we_owe_goes_unkeyed_at_a_30_ms_lead_but_the_open_ones(name):
    assert owed.holes(led(name, 30)) == UNKEYED.get(name, [])


def test_k4msu_2326_a_standing_v27_behind_our_words_hands_us_the_turn():
    # K4MSU-80 23:26Z: after v38 the gateway sent Y27 + its opening body, which
    # we did not read, and we keyed V27 0.925 s later. It then keyed bare V27
    # every 1.250 s for 34 s and we answered each with V27. Two V27s decoded a
    # cycle apart behind words of ours are a grant: v13 0.325 s after the
    # second, idle rungs after it, and no V27 of ours while the gateway keeps
    # V27. Its V27 at 39.109 is not decoded, and the whole 41.607 read
    # arrives after the 41.934 decision: v13 belongs to the next slot of our
    # own raster, 43.184, one cycle after our last word (0.327 s after the
    # 42.857 V27; stock spacing is 0.317-0.331, row 26).
    probe = late('k4msu-80-1211-2326')
    assert at(probe, 36.934)['word'] == 'V27'
    turn = next(e for e in probe.link_events if e['event'] == 'turn')
    assert (round(turn['first'] / FS, 3), round(turn['at'] / FS, 3)) == (40.357, 41.607)
    shorts = [(s, e) for s, e in keyed(probe, Kind.SHORT) if s > 36.934]
    first, v13 = shorts[0]
    assert v13['value'] == 13
    assert first == pytest.approx(43.184, abs=.002)
    whole = next(h for h in probe.heard if h.get('word') == 'V27' and not h['provisional']
                 and abs(h['onset_sample']/FS-41.607) < .003)
    previous = next(e for e in probe.link_events if e['event'] == 'Decision'
                    and abs(e['nominal_due']/FS-41.934) < .003)
    assert previous['decision_at'] < whole['received_at_sample'] <= round((first-.030)*FS)
    assert not [s for s, e in keyed(probe, Kind.WORD) if s > first]
    # VE3KPG-80 12-24 06:18Z: the standing word leaves the idle short untaken.
    assert [(e['value'], e['header']) for _, e in shorts] == [(13, 'A')] + [(13, 'B')]*5
    assert [s for s, _ in shorts] == pytest.approx([43.184 + 1.25*i for i in range(6)], abs=.002)
    copy = at(probe, 46.934)
    assert (copy['kind'], copy['value'], copy['header']) == (Kind.SHORT, 13, 'B')


def test_ws8eoc_2328_a_repeated_idle_rung_is_answered_where_its_long_was_due():
    # WS8EOC-80 23:28Z: v13/A at 21.01 announced SL3; the gateway, not taking
    # our word, repeated v13/B at 22.26, 23.51 and 24.76 (witness correlation
    # 0.89-0.91 for B). We logged the first as a long with a failed CRC and
    # keyed nothing at 23.18 and 24.43. Each repeat draws its 0.925 s word by
    # the register rule.
    probe = late('ws8eoc-80-1211-2328')
    assert any(row['kind'] == Kind.SHORT and row.get('value') == 13 and not row['provisional']
               and abs(row['onset_sample'] / FS - 22.26) < .01 for row in probe.heard)
    words = [at(probe, s)['word'] for s in (21.935, 23.185, 24.434)]
    # Class B, row 35b / W05 v45/B and KB5LZK 05:33Z: WS8EOC
    # 23:28Z's repeated v13 retains V27; the old alternation had no authority.
    assert words == ['V27', 'V27', 'V27']
