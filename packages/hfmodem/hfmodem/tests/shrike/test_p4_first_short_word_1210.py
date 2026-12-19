# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 40 m 12-10 22:20Z and WS8EOC 80 m 22:22Z: the word to the first short.

Both gateways keyed their opening body more than once (K4MSU 21.012, 22.261,
23.511; WS8EOC 22.261, 23.512) and then a first short at 24.761, v13/A from
K4MSU and v5/A from WS8EOC. We answered every body copy X27 and the short T27,
and each gateway stood on V27 from there.

The tapes follow the words we keyed that day, so past our first changed word
they say only that the slots we own are keyed: every one from the first word,
through our own ladder and data and the unanswered hold, until sixteen silent
cycles end the link. Bursts on the dead channel filled a word slot as a
packet would and left the hold slot behind them empty (K4MSU 73.186; WS8EOC
74.436, 76.936, 85.686, 95.686)."""

from contextlib import ExitStack
from unittest.mock import patch

import pytest

from hfmodem.shrike.p4receiver import Kind
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset
from hfmodem.tests.shrike.test_p4turn import LINK_1125
from hfmodem.tests.shrike.test_p4_ws8eoc_1209 import keyed_spans

FS = 48000
CYCLE = round(1.25 * FS)
# name: (answers to the opening body's copies, the first short's value, its answer)
FLIGHTS = {
    # Rule 3 / rows 1–2, KB5LZK 12-16 05:33Z: repeated c0 bodies keep
    # X27; each 12-10 recording's distinct first control changes to V27.
    # mon 4068.219's long-class chirp does not establish body-copy parity.
    # Row 33: K4MSU's first CRC read at 1048329 is before its 1050679
    # decision. Refining the head two samples earlier must retain ownership;
    # this is a timely take, not an unread/deferred V27 (Class B correction).
    'k4msu-40-1210-2220': ((21.937, 'X27'), (23.186, 'X27'), (24.436, 'X27'), (25.686, 13, 'V27')),
    'ws8eoc-80-1210-2222': ((23.186, 'X27'), (24.437, 'X27'), (25.686, 5, 'V27')),
}
# Class B: these are our replay's counts, not stock-SCS observations. Rows
# 3/34/46 retain every owned slot after the first changed answer. The 12-10
# captures 3047309f (K4MSU) / 70611d31 (WS8EOC) give 5/4 receiver words,
# then 6 robust shorts, 3 NORMALs, 9/10 LONGs and 6/7 chirps to the ceiling.
# The old 28/29 totals missed one owned slot; see the 12-17 P4 stack notes.
SLOTS = {'k4msu-40-1210-2220': 29, 'ws8eoc-80-1210-2222': 30}
OWNED_PHASES = {
    'k4msu-40-1210-2220': ((Kind.WORD, 5), (Kind.SHORT, 6), (Kind.NORMAL, 3),
                          (Kind.LONG, 9), (Kind.CHIRP, 6)),
    'ws8eoc-80-1210-2222': ((Kind.WORD, 4), (Kind.SHORT, 6), (Kind.NORMAL, 3),
                          (Kind.LONG, 10), (Kind.CHIRP, 7)),
}


def replay(name):
    flying = {option: value for option, value in preset().items() if option in LINK_1125}
    with ExitStack() as stack:
        stack.enter_context(patch.object(flights, 'own_transmissions', keyed_spans))
        return flights.replay(name, read_window=.011, **flying)


@pytest.fixture(scope='module', params=FLIGHTS)
def flight(request):
    return request.param, replay(request.param)


def keys(probe):
    return [e for e in probe.link_events if e['event'] == 'Keyed']


def test_body_copies_keep_their_word_and_the_first_short_changes_it(flight):
    name, probe = flight
    *copies, (at, value, word) = FLIGHTS[name]
    words = [e for e in keys(probe) if e['kind'] == Kind.WORD]
    for (due, expected), key in zip(copies, words):
        assert key['at'] / FS == pytest.approx(due, abs=.003) and key['word'] == expected
    short = words[len(copies)]
    assert short['at'] / FS == pytest.approx(at, abs=.003) and short['word'] == word
    heard = [h['value'] for h in probe.heard if h['kind'] == Kind.SHORT and not h['provisional']
             and abs(h['onset_sample'] / FS - at + .925) < .02]
    assert heard == [value]
    assert [e['word'] for e in words[:len(copies) + 1]] == [c[1] for c in copies] + [word]
    if name == 'k4msu-40-1210-2220':
        assert words[0]['ack_identity'] is not None and words[0]['current_slot_accepted']
        assert all(w['ack_identity'] == words[0]['ack_identity']
                   and w['current_slot_accepted'] for w in words[1:len(copies)])


def test_t27_is_not_keyed_to_either_first_short(flight):
    _, probe = flight
    assert not [e for e in keys(probe) if e.get('word') == 'T27']


def test_every_owned_slot_is_keyed_from_the_first_word_until_the_link_ends(flight):
    name, probe = flight
    first = round(FLIGHTS[name][0][0] * FS)
    sent = [e for e in keys(probe) if e['at'] > first - CYCLE // 2]
    at = [e['at'] for e in sent]
    assert len(at) == SLOTS[name] and probe.reason == 'session ceiling'
    assert [e['kind'] for e in sent] == [
        kind for kind, count in OWNED_PHASES[name] for _ in range(count)]
    word_count = OWNED_PHASES[name][0][1]
    assert all(e['state'] == 'IRS_ANSWER' for e in sent[:word_count])
    assert all(e['state'].startswith('ISS_') for e in sent[word_count:])
    assert all(abs(b['at'] - a['at'] - CYCLE * (3 if a['kind'] in (Kind.CHIRP, Kind.LONG) else 1))
               <= round(.006 * FS) for a, b in zip(sent, sent[1:]))
    assert at[-1] > max(e['at'] for e in probe.link_events if e['event'] == 'Decision')
