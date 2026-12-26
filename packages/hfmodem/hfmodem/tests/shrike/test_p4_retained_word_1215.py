# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from unittest.mock import patch

import pytest

from hfmodem.shrike.p4turn import Kind, P4Turn
from hfmodem.tests.shrike.test_p4_flights_1912 import FS, Station, flown, n


@pytest.mark.slow
def test_rows33_38_unserved_rung_keeps_its_physically_keyable_answer():
    decide = P4Turn._decide
    retained = []

    def deciding(turn, now, **kwargs):
        before = turn._next
        owed = turn._read_unacknowledged()
        result = decide(turn, now, **kwargs)
        if (before is not None and before.kind == Kind.WORD
                and before.peer_control == 13 and turn._past(now, before.stream_sample)):
            retained.append((now, before, owed, turn._next))
        return result

    with patch.object(P4Turn, '_decide', deciding):
        probe = flown.__wrapped__('ws8eoc-40-1212-2111', 30, Station())
    now, answer, owed, selected = retained[0]
    # Rule 1 / rows 33,38: 18.510's v13 owns 19.435 even when the
    # driver's old sender raster plans beyond it; admission owns keyability.
    assert now > answer.stream_sample and owed
    assert selected is answer
    # The slot follows the measured onset of the peer's short, to a few samples.
    assert (answer.word, answer.peer_control) == ('X27', 13)
    assert answer.stream_sample == pytest.approx(932882, abs=5)
    keyed = [e for e in probe.link_events if e['event'] == 'Keyed']
    first, = [e for e in keyed if e['at'] == answer.stream_sample]
    assert (first['kind'], first['word']) == (Kind.WORD, 'X27')
    assert first['accepted_target'] == pytest.approx(888482, abs=5)
    admission, = [e for e in probe.link_events
                  if e['event'] == 'KeyAdmission' and e['at'] == first['at']]
    assert admission['now_sample'] <= admission['admission_at']
    following = [e for e in keyed if n(20) < e['at'] < n(22)]
    # Class B, row 35b / W05 v45/B, WS8EOC 21:11Z v13/B:
    # both short copies retain X27; the old alternation had no authority.
    assert [(e['kind'], e['word']) for e in following] == [
        (Kind.WORD, 'X27'), (Kind.WORD, 'X27')]
    for e in following:
        assert e['at'] == e['current_slot'] + n(.925)
    assert (following[0]['at'] - first['at']) / FS == pytest.approx(1.25, abs=.005)
    assert (following[1]['at'] - following[0]['at']) / FS == pytest.approx(1.25, abs=.005)


@pytest.mark.slow
def test_rule1_spent_register_word_still_yields_to_the_current_captured_slot():
    probe = flown('ws8eoc-40-1212-1901', 46, Station())
    # Rule 1 / row 28: the register's spent word has no unserved read; it must
    # leave the slot of the counter repeated at 40.962 to our data body, which
    # on air went at 43.137 and drew X27.
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    current, = [e for e in keys if abs(e['at'] - n(40.962 + .925)) < n(.002)]
    assert (current['kind'], current['word'], current['status']) == (Kind.BODY, None, 0)
    previous, = [e for e in keys if abs(e['at'] - n(26.938188)) < n(.002)]
    # Rule 3 / rows 1-2, WS8EOC 19:01Z: c1's repeated V27 precedes
    # the new c2 at 26.013; that packet's taking word is X27.
    assert (previous['kind'], previous['word']) == (Kind.WORD, 'X27')
    assert not [e for e in probe.link_events
                if e['event'] == 'Refused' and e['reason'] == 'deadline']
