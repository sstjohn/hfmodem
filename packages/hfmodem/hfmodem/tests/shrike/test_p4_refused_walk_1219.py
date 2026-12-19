# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Rule 4 / row 12: refused bytes come back behind robust shorts.

K4MSU-80 12-19 04:46Z, after the gateway took the turn back: c1 0x01 taken
at 217.856, c2 unread and refused with Z27 at 222.531, v43 (c3) at 222.856,
v42 (c0) from 227.855, then c0 0x00 at 240.356. The mail session failed
"c2, c3 missing between c1 and c0" although the shorts account for both.
"""
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.tests.shrike.test_p4_greeting_resegment_1010 import receive, recording, stream
from hfmodem.tests.shrike.test_p4turn import FS


def short(m, seconds, value, header='A'):
    at = round(seconds*FS)
    obs = Observation(Kind.SHORT, FS, 0, at, at, .756, 0., .9, header=header,
                      value=value, walsh_peak=64, placed=True, form='robust-short')
    m.observe(RegisteredObservation(obs, Registered.NEW), now=at)
    if m.decide(at+round(m.t[Kind.SHORT]*FS)-m.lead) is not None:
        m.keyed()


def test_k4msu_0446_fill_behind_v43_v42_is_no_gap():
    m, events = recording()
    receive(m, Kind.NORMAL, 216.607, 0x01, b'', 40)
    short(m, 222.856, 43)
    for at in (227.855, 232.855, 234.105):
        short(m, at, 42, 'B')
    receive(m, Kind.NORMAL, 240.356, 0x00, b'', 40)
    assert m.adapter.failure is None and m.application_failure is None
    assert stream(events) == b''


def test_refused_new_bytes_behind_shorts_deliver_once():
    m, events = recording()
    receive(m, Kind.NORMAL, 216.607, 0x01, b'CMS via', 40)
    short(m, 222.856, 43)
    short(m, 227.855, 42, 'B')
    receive(m, Kind.NORMAL, 240.356, 0x00, b' K4MSU >\r', 40)
    assert m.adapter.failure is None
    assert stream(events) == b'CMS via K4MSU >\r'


def test_refused_replay_behind_shorts_is_credited_not_delivered_again():
    # S1 92.100 -> 95.849: c1 refused, v8 (c2), v59 (c3), its bytes in an SL4
    # long at c3. Here the refused copy repeated c1, which we had taken.
    m, events = recording()
    receive(m, Kind.NORMAL, 88.600, 0x01, b'W9SSJ has 92 daily', 40)
    short(m, 93.350, 8)
    short(m, 94.600, 59)
    receive(m, Kind.LONG, 95.849, 0x03, b'W9SSJ has 92 daily minutes\r', 69)
    assert m.adapter.failure is None
    assert stream(events) == b'W9SSJ has 92 daily minutes\r'
    assert m.adapter.result.replayed_source_bytes == len(b'W9SSJ has 92 daily')


def test_taken_bytes_again_past_a_missed_first_short_fail_without_delivery():
    m, events = recording()
    receive(m, Kind.NORMAL, 216.607, 0x01, b'CMS via', 40)
    short(m, 222.856, 43)
    receive(m, Kind.NORMAL, 224.106, 0x03, b'CMS via K4MSU', 40)
    assert m.adapter.failure == 'ambiguous P4 source replay: counter gap'
    assert stream(events) == b'CMS via'


def test_a_counter_jump_without_shorts_is_still_a_gap():
    m, events = recording()
    receive(m, Kind.NORMAL, 216.607, 0x01, b'CMS via', 40)
    receive(m, Kind.NORMAL, 240.356, 0x00, b' K4MSU >\r', 40)
    assert m.adapter.failure == (
        'P4 receive gap: c2, c3 missing between c1 and c0; message incomplete')
    assert stream(events) == b'CMS via'
