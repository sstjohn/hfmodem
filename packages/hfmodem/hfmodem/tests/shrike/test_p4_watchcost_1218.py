# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Optional peer-watch reads never spend an owned key (WS8EOC-80 12-18 16:45Z,
VE3KPG-40 12-18 16:42Z).

On IRS_BREAKIN request slots a watch read was admitted against a planning due
already rolled a cycle or more past our unarmed request slot, and without the
word read the slot still owed. 65.686 published past admission; 80.961 waited
for audio past 81.286 and missed two slots; 76.842 (16:42Z) published 11 ms
past its cutoff."""
from types import SimpleNamespace

import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4budget import watch_read_admission
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_cutcount_1218 import recording

FS = 48000
LEAD = 3792


def ms(value):
    return round(value*FS/1000)


def test_owed_read_charges_partial_reads_by_expectation():
    read_n = {('read_partial', 'word'): ms(7.658), ('read_partial', 'packet'): ms(30.),
              'read_window': ms(20.)}
    # The flat key never existed: the watch's charge was always zero.
    assert read_n.get('read_partial', 0) == 0
    assert onair._p4_owed_read_n(read_n, 'word') == ms(7.658)
    assert onair._p4_owed_read_n(read_n, 'word', word_read_n=ms(9.)) == ms(9.)
    assert onair._p4_owed_read_n(read_n, 'packet') == ms(30.)


def test_admission_charges_the_owed_read_and_capture_lag():
    support, decision = 0, 1728
    assert watch_read_admission(2, support, 0, decision, FS)[0]
    assert not watch_read_admission(2, support, 0, decision, FS, owed=ms(7.658))[0]
    assert not watch_read_admission(2, support, 0, decision, FS, lag=ms(7.))[0]


def breakin(slot, *, armed=None, staged=None):
    return SimpleNamespace(state=State.IRS_BREAKIN, armed_slot=armed, last=object(),
        _next=staged, next_raster=lambda now: slot, owns_data_slot=lambda: False)


def test_unarmed_request_slot_is_owned():
    slot = 3152934
    staged = Proposal(Kind.BODY, slot, status=0x40, state=State.IRS_BREAKIN)
    assert onair._p4_owned_key(breakin(slot+60000, staged=staged), slot-LEAD-100) == slot
    assert onair._p4_owned_key(breakin(slot), slot-LEAD-100) == slot
    assert onair._p4_owned_key(breakin(slot+60000, armed=slot), slot+1) == slot+60000


# (record, decision peer onset s, owned request slot): the watch's support end
# is the decision's capture end, its cost history the earlier watch_window
# rows, and the owed read the slowest of the last 8 word partial reads.
CASES = [('20261218T164550', 65.361, 3152934),
         ('20261218T164550', 80.961, 3901717),
         ('20261218T164206', 75.267, 3688402)]


@pytest.mark.parametrize('prefix,onset_s,slot', CASES)
def test_recorded_watch_defers_behind_the_owned_request(prefix, onset_s, slot):
    decisions = [e for e in recording(prefix)[1]['link_events'] if e['event'] == 'Decision']
    row = next(e for e in decisions if abs(e['at']-onset_s*FS) < FS//500)
    earlier = [e for e in decisions if e['at'] < row['at']]
    watch = [ms(e['work_ms']['watch_window']) for e in earlier if 'watch_window' in e['work_ms']][-8:]
    owed = max(ms(e['work_ms']['read_partial']) for e in
               [e for e in earlier if e.get('expected') == 'word' and 'read_partial' in e['work_ms']][-8:])
    support = row['capture_end_sample']
    assert row['state'] == 'IRS_BREAKIN' and row['work_ms']['watch_window'] > 20
    # The flight planned against a due rolled past our request slot.
    assert row['planning_at'] - (slot - LEAD) >= 60000
    assert watch_read_admission(2, support, support, row['planning_at'], FS, watch)[0]
    assert not watch_read_admission(2, support, support, slot-LEAD, FS, watch, owed=owed)[0]
    # The request slot stays owned from the peer onset the watch was admitted at.
    owned = onair._p4_owned_key(breakin(slot), row['at'])
    assert owned == slot
