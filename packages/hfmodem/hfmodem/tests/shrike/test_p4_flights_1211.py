# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The 2026-12-11 80 m flights replayed: K4MSU 04:26Z, WS8EOC 04:29Z,
WS8EOC 06:02Z and K4MSU 06:37Z. Each word follows the register rule: nothing decoded draws the
register again, a decoded packet a word different from it."""

from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike.p4turn import Kind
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


def test_k4msu_repeats_of_v38_alternate_their_header():
    shorts = [e['header'] for _, e in keyed(replay('k4msu-80-1211', BASE), Kind.SHORT)
              if e['value'] == 38]
    assert shorts[:3] == ['A', 'B', 'A']


def test_ws8eoc_a_decoded_v5_draws_the_word_the_register_is_not():
    # 11.938 on air: V27 to the decoded v5 with the register at V27.
    probe = replay('ws8eoc-80-1211', BASE)
    assert (at(probe, 10.688)['word'], at(probe, 11.938)['word']) == ('V27', 'X27')


def test_ws8eoc_0602_announcing_shorts_never_draw_the_same_word_twice_running():
    # On air v53/B drew U27 twenty-four times running and came again each time.
    probe = replay('ws8eoc-80-1211-0602', BASE)
    words = [(s, e['word']) for s, e in keyed(probe, Kind.WORD) if 79 < s < 109]
    announced = {round(row['onset_sample'] / FS, 3) for row in probe.heard
                 if row['kind'] == Kind.SHORT and row.get('value') == 53
                 and not row['provisional']}
    answers = [(word, before) for (s, word), (_, before) in zip(words[1:], words)
               if any(abs(s - .925 - onset) < .05 for onset in announced)]
    assert len(answers) > 20
    assert all(word != before for word, before in answers)


def test_k4msu_0637_v7_goes_again_until_x27_then_v38_with_header_a():
    # On air v38 went on the first T27 and drew Z27 ten times and no greeting.
    # K4MSU answered T27 to every v7 and keyed X27 at 21.01, 8.45 s after it.
    probe = replay('k4msu-80-1211-0637', BASE)
    shorts = [(s, e['value'], e['header']) for s, e in keyed(probe, Kind.SHORT)]
    assert len(shorts) == 21
    assert all(abs(s - 13.808 - 1.25 * i) < .002 for i, (s, _, _) in enumerate(shorts))
    assert [(v, h) for _, v, h in shorts] == (
        [(7, 'BA'[i % 2]) for i in range(6)] + [(38, 'AB'[i % 2]) for i in range(15)])


@pytest.mark.parametrize('lead_ms', [0, 30])
def test_k4msu_v60_behind_our_request_is_heard_at_either_placement_lead(lead_ms):
    # K4MSU keyed v60 at 79.759 on the raster we watched after our request at
    # 73.185. The lead moves only when our keys leave; what is heard and every
    # slot keyed after it stay as at no lead.
    probe = led('k4msu-80-1211', lead_ms)
    assert any(row['kind'] == Kind.SHORT and row.get('value') == 60 and not row['provisional']
               and abs(row['onset_sample'] / FS - 79.759) < .005 for row in probe.heard)
    slots = [s for s, _ in keyed(probe)]
    # 124.435 lies under the gateway's chirp from 123.518, its answer to our U27.
    owed = [80.685 + 1.25 * i for i in range(35) if i not in (17, 19)]
    assert all(any(abs(s - o) < .002 for s in slots) for o in owed)
    assert probe.reason != 'peer silent'


def requests(probe):
    return [s for s, e in keyed(probe)
            if e['kind'] == Kind.BODY and e['status'] == 0x40 and e['state'].name.startswith('IRS')
            or e['kind'] == Kind.WORD and e['word'] == 'Y27']


def test_k4msu_announcing_shorts_draw_the_register_rule_and_no_request():
    # On air the gateway kept sending v60 and v52 under requests keyed in
    # these slots, waiting for U27.
    probe = led('k4msu-80-1211', 30)
    assert at(probe, 80.685)['word'] == 'U27'
    assert [at(probe, s)['word'] for s in (103.185, 104.435, 105.685)] == ['X27', 'U27', 'X27']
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
UNKEYED = {'k4msu-80-1211': [38.185, 39.435, 74.435, 75.685, 76.935, 78.185, 79.435],
           'ws8eoc-80-1211': [230.692, 234.442, 238.192, 241.942, 245.692]}


@pytest.mark.parametrize('name', SECONDS)
def test_no_slot_we_owe_goes_unkeyed_at_a_30_ms_lead_but_the_open_ones(name):
    assert owed.holes(led(name, 30)) == UNKEYED.get(name, [])


def test_k4msu_2326_a_standing_v27_behind_our_words_hands_us_the_turn():
    # K4MSU-80 23:26Z: after v38 the gateway sent Y27 + its opening body, which
    # we did not read, and we keyed V27 0.925 s later. It then keyed bare V27
    # every 1.250 s for 34 s and we answered each with V27. Two V27s decoded a
    # cycle apart behind words of ours are a grant: v13 0.325 s after the
    # second, idle rungs after it, and no V27 of ours while the gateway keeps
    # V27. Its V27 at 39.109 is not decoded, and 41.607 completes the pair
    # only after the 41.934 slot has keyed: the receiver holds the gateway's
    # packet clock behind a repeat word, so v13 goes a cycle later, 0.325 s
    # after the gateway's V27 at 42.857.
    probe = late('k4msu-80-1211-2326')
    assert at(probe, 36.934)['word'] == 'V27'
    turn = next(e for e in probe.link_events if e['event'] == 'turn')
    assert (round(turn['first'] / FS, 3), round(turn['at'] / FS, 3)) == (40.357, 41.607)
    shorts = [(s, e) for s, e in keyed(probe, Kind.SHORT) if s > 36.934]
    first, v13 = shorts[0]
    assert v13['value'] == 13
    # The gateway's next V27 is at 42.857 on the witness.
    assert first == pytest.approx(43.184, abs=.002)
    assert not [s for s, e in keyed(probe, Kind.WORD) if s > first]
    assert [e['value'] for _, e in shorts[:2]] == [13, 12]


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
    assert words == ['X27', 'V27', 'X27']
