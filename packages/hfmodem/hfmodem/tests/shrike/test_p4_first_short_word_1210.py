# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 40 m 12-10 22:20Z and WS8EOC 80 m 22:22Z: the word to the first short.

Both gateways keyed their opening body more than once (K4MSU 21.012, 22.261,
23.511; WS8EOC 22.261, 23.512) and then a first short at 24.761, v13/A from
K4MSU and v5/A from WS8EOC. We answered every body copy X27 and the short T27,
and each gateway stood on V27 from there.

Each decoded copy now draws a word we did not key last, and so does the
short: a receiver that keys the same word twice says it decoded nothing
(k0003 1526.161 V27, 1527.411 X27 to v13; mon 4064.474 X27, 4068.219 V27 to
one chirp). T27 asks the sender on to its next form and is keyed to the idle
rungs v12 and v10 alone (k0003 1484.310, 1486.810).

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
    'k4msu-40-1210-2220': ((21.937, 'X27'), (23.186, 'V27'), (24.436, 'X27'), (25.686, 13, 'V27')),
    'ws8eoc-80-1210-2222': ((23.186, 'X27'), (24.437, 'V27'), (25.686, 5, 'X27')),
}
# Slots we own from the first word until sixteen silent cycles end the link.
SLOTS = {'k4msu-40-1210-2220': 55, 'ws8eoc-80-1210-2222': 56}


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


def test_each_decoded_copy_and_the_first_short_draw_a_word_not_keyed_last(flight):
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
    assert all(a['word'] != b['word'] for a, b in zip(words, words[1:len(copies) + 1]))


def test_t27_is_not_keyed_to_either_first_short(flight):
    _, probe = flight
    assert not [e for e in keys(probe) if e.get('word') == 'T27']


def test_every_owned_slot_is_keyed_from_the_first_word_until_the_link_ends(flight):
    name, probe = flight
    first = round(FLIGHTS[name][0][0] * FS)
    at = [e['at'] for e in keys(probe) if e['at'] > first - CYCLE // 2]
    assert len(at) == SLOTS[name] and probe.reason == 'peer silent'
    assert all(abs(b - a - CYCLE) <= round(.006 * FS) for a, b in zip(at, at[1:]))
    assert at[-1] > max(e['at'] for e in probe.link_events if e['event'] == 'Decision')
