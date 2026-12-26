# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike import test_p4_k4msu_40_1210_1728 as flight


def test_row26_first_granted_short_keeps_the_still_keyable_slot():
    # Class B, row 46 / W05 05:24Z and K4MSU 12-10 17:28Z:
    # the recorded V27 run establishes reception; the old 39.435
    # empty request had no stock authority. 40.360 leaves v13 keyable.
    probe = flight.replay()
    requests = [e for e in flight.keys(probe) if e['kind'] == Kind.BODY]
    assert requests == []
    shorts = [e for e in flight.keys(probe, 39.5) if e['kind'] == Kind.SHORT]
    assert [(e['at'], e['value'], e['header']) for e in shorts[:2]] == [
        (1952898, 13, 'A'), (2012898, 13, 'B')]
    # VE3KPG-80 12-24 06:18Z holds the idle short. K4MSU-80 12-11 05:57Z keeps B.
    assert [(e['at'], e['value'], e['header']) for e in shorts] == [
        (1952898 + i*flight.CYCLE, 13, 'B' if i else 'A') for i in range(30)]
    assert not flight.empty_slots(probe)
    assert not [e for e in probe.link_events if e['event'] == 'Refused']
