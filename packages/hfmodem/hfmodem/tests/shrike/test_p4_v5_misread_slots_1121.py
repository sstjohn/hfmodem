# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 2026-11-21 04:32Z on 80 m: the gateway repeated v5/B every cycle at
coherence .25-.5 while we held X27. Weak copies registered as a provisional
NORMAL (53.508) and provisional LONGs (59.758, 66.008); offline every one
reads as v5. Each LONG moved our key 3.4 s past onset and the NORMAL's read
made 54.428 late, so five answer slots went unkeyed while every decision
logged missed_slots=0.

The words asserted here are the ones the changed-word rule keys in that
flight's slots, not the X27 run we sent."""

import pytest

from hfhost.testing.clock_steps import waits_keep_time
from hfmodem.shrike import onair, p4turn
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_link_0927 import FS

K4MSU = 'onair-20261121T043244013962Z-5cd13a78-fa98-4068-b228-af3467455adf'
tapes.CAPTURES['k4msu-1121'] = K4MSU


def keyed_at(probe, start, end):
    return [round(e['at'] / FS, 3) for e in tapes.keyed(probe, start, end)]


def test_v5_copies_misread_as_packets_keep_every_answer_slot():
    probe = tapes.replay('k4msu-1121')
    keys = {e['at'] for e in tapes.keyed(probe)}
    decisions = [e for e in probe.link_events if e['event'] == 'Decision' and 52. < e['at'] / FS < 70.]
    assert len(decisions) == 15
    for decision in decisions:
        assert decision['proposed_at'] in keys, decision
        assert abs(decision['proposed_at'] - decision['at'] - round(.920 * FS)) <= 48, decision
    assert keyed_at(probe, 53., 71.) == [round(53.178 + 1.25 * k, 3) for k in range(15)]
    # Row 35b: every copy of the taken v5 keeps its V27, and a slot with
    # nothing read keys it again (row 34, mon 4001.97).
    assert [e['word'] for e in tapes.keyed(probe, 53., 71.)] == ['V27'] * 15


def test_unmeasured_normal_read_does_not_cost_the_held_answer():
    # On air the 53.508 decision spent 73 ms in read_window and keyed nothing.
    probe = tapes.replay('k4msu-1121', read_window=.040, read_partial=.020)
    assert 54.428 in keyed_at(probe, 54., 55.)


def test_missed_slots_counts_answer_slots_a_held_long_span_skips(monkeypatch):
    monkeypatch.setitem(tapes.CAPTURES, 'k4msu-1121-long-hold', K4MSU)
    monkeypatch.setattr(p4turn.P4Turn, 'chirp_follows', lambda self, obs: False, raising=False)
    probe = tapes.replay('k4msu-1121-long-hold')
    held = {round(e['at'] / FS, 3): (round(e['proposed_at'] / FS, 3), e['missed_slots'])
            for e in probe.link_events if e['event'] == 'Decision' and 59. < e['at'] / FS < 67.}
    assert held[59.758] == (63.158, 2)
    # Read a whole symbol late, 66.008 is the v5 it is and draws its answer on time.
    assert held[66.008] == (66.928, 0)
    assert all(missed == 0 for at, (_, missed) in held.items() if at != 59.758)


def test_real_chirp_after_held_v5_is_answered_at_its_span_end(monkeypatch):
    # K4MSU 11-16 22:11Z: v5/B to 74.757, then the gateway's chirp 0x61 at
    # 76.015. On a slow host the held v5's budget-gated reads must not answer
    # it at onset +0.920, inside the chirp.
    waits_keep_time(monkeypatch)
    monkeypatch.setitem(tapes.CAPTURES, 'k4msu-1116-chirp',
                        'onair-20261116T221102981815Z-7f4574c0-1e24-4f9b-bd51-7a09c45b7646')
    probe = tapes.replay('k4msu-1116-chirp', read_window=.040)
    chirp = next(h for h in probe.heard if h['kind'] == 'chirp' and not h.get('provisional')
                 and 75.9 < h['onset_sample'] / FS < 76.1)
    assert chirp['status'] == 0x61
    answer, = tapes.keyed(probe, 75.9, 79.6)
    assert abs(answer['at'] - chirp['onset_sample'] - round(3.400 * FS)) <= 48
    assert answer['word'] == 'X27'  # Row 33: new c1 behind the V27 v5 kept.


def test_missed_slots_stays_zero_on_genuine_long_traffic():
    # K4SPB 1114 sent fill LONGs on a 3.75 s cadence; each answer at onset +3.4
    # is on time, though the LONG is still provisional when it is decided.
    probe = tapes.replay('k4spb')
    decisions = {round(e['at'] / FS, 3): e for e in probe.link_events if e['event'] == 'Decision'}
    assert (round(decisions[52.264]['proposed_at'] / FS, 3), decisions[52.264]['missed_slots']) \
        == (55.664, 0)
    assert not [at for at, e in decisions.items() if e['missed_slots']]


def at(seconds):
    return round(seconds * FS)


def slot(kind, onset, provisional):
    return Observation(kind, FS, 0, at(onset), at(onset), .8, 0., .3, provisional=provisional)


# The two late-decision rows are read from the arms' logs; their replays do not
# reproduce the read cost that made the decisions late, so only the counter is
# pinned for them.
@pytest.mark.parametrize('onset, due, keyed, observations, chirp_step, missed', [
    # VE3KPG 11-21 04:40Z: a 24.6 ms read_partial left the 34.766 decision
    # 5.8 ms late; its answer due 35.686 keyed at 36.936.
    (34.766, 35.686, 36.936, [], False, 1),
    # K4MSU 11-21 05:01Z: a 29.5 ms read_partial, 4.1 ms late; 49.427 keyed at 50.677.
    (48.507, 49.427, 50.677, [], False, 1),
    # K4MSU 11-21 04:32Z: a provisional LONG under a held v5 kept the key to its span end.
    (59.758, 63.158, 63.158, [(Kind.LONG, True)], True, 2),
    (59.758, 60.678, 60.678, [(Kind.LONG, True)], True, 0),
    # The same held span chosen before any reader had registered the slot.
    (66.008, 69.408, 69.408, [], True, 2),
    # Without that hold, or once the LONG is confirmed, its span sets the due.
    (59.758, 63.158, 63.158, [(Kind.LONG, True)], False, 0),
    (59.758, 63.158, 63.158, [(Kind.LONG, False)], True, 0),
    (59.758, 63.158, 63.158, [(Kind.CHIRP, True)], True, 0),
])
def test_missed_answer_slots(onset, due, keyed, observations, chirp_step, missed):
    observations = [slot(kind, onset, provisional) for kind, provisional in observations]
    assert onair._p4_missed_answer_slots(
        at(onset), at(due), at(keyed), observations, chirp_step) == missed
