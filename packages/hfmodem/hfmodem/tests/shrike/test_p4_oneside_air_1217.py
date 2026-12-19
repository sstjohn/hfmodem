# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from pathlib import Path
from unittest.mock import patch

import pytest

from hfmodem.tests.evidence import FLIGHT_RECORDS
from hfmodem.shrike.p4turn import ISS_TURN, Kind
from hfmodem.tests.shrike import test_p4_flights_1912 as december
from hfmodem.tests.shrike import test_p4_mornfix2_1217 as morning
from hfmodem.tests.shrike.test_p4turn import FS

SCRATCH = FLIGHT_RECORDS


@pytest.mark.parametrize('name,record,copied,start,end', [
    ('oneside-air-0524', 'onair-20261216T052459037329Z-04ab58a9-f352-4c85-8878-62d0e23884f4',
     'flights-0525', 30., 46.),
    ('oneside-air-0048', 'onair-20261216T004807995134Z-ff447d40-b496-464b-9a77-caa82b513855',
     'flights-0525', 116., 122.),
    ('oneside-air-0048', 'onair-20261216T004807995134Z-ff447d40-b496-464b-9a77-caa82b513855',
     'flights-0525', 72., 83.),
    ('oneside-air-0526', 'onair-20261217T052620986096Z-616ee8e1-fb39-4cf3-ab58-145864b38a03',
     'flights-1217a', 107., 115.),
])
@pytest.mark.parametrize('read_window', [.004, .060])
def test_passive_packet_capture_preserves_every_owned_sender_slot(
        name, record, copied, start, end, read_window):
    # Rule 1 / rows 2/7: optional packet listening beside the ISS word
    # clock cannot move an armed key to a later planning due. These three
    # WS8EOC tapes exposed 34.441-44.441, 118.784 and 109.437/110.687
    # refusals. This uses declared reader costs, not the latency model.
    with (patch.dict(morning.RECORDS, {name: record}),
          patch.object(morning, 'COPIED', SCRATCH / copied)):
        probe = morning.replay(name, read_window=read_window, read_partial=.015,
                               capture_lag=.008)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    window = [e for e in keys if start*FS <= e['at'] <= end*FS]
    assert window
    selected = [e for e in window if e['state'] in ISS_TURN]
    assert not [e for e in probe.link_events if e['event'] == 'Refused'
                and start*FS <= e['at'] <= end*FS]
    for first, second in zip(selected, selected[1:]):
        if any(e['event'] == 'turn' and first['at'] < e['at'] < second['at']
               for e in probe.link_events):
            continue
        cycle = round((3.75 if first['kind'] in (Kind.LONG, Kind.CHIRP) else 1.25)*FS)
        assert abs(second['at']-first['at']-cycle) <= round(.035*FS)
    if not selected:
        # A slower replay can remain IRS (rule 28 is not a grant).
        # Its checked Y27 heads still owe their +0.925 answer: in the
        # 00:48 tape the unread 120.959 body must not cost 121.884.
        heads = [h['onset_sample'] for h in probe.heard if h['kind'] == Kind.WORD
                 and h.get('word') == 'Y27' and not h['provisional']
                 and not h['weak'] and not h['unexpected']
                 and start*FS <= h['onset_sample']+round(.925*FS) <= end*FS]
        assert heads
        for at in heads:
            assert any(abs(e['at']-at-round(.925*FS)) < round(.004*FS) for e in window)


def test_late_word_capture_never_spends_the_prepared_chirps_key_notice():
    # Rule 1 / row 7, VE3KPG 12-12 19:08Z: its word's future
    # samples arrive with the capture lag; the prepared chirp keys first.
    probe = december.flown('ve3kpg-40-1212-1908', 100,
                           december.Station(lag=.040, after=62))
    chirps = [at for at, e in december.sent(probe, 60, 100) if e['kind'] == Kind.CHIRP]
    assert len(chirps) >= 5
    assert all(abs(b-a-3.75) < .003 for a, b in zip(chirps, chirps[1:]))
    assert not [e for e in probe.link_events if e['event'] == 'Refused'
                and 60*FS < e['at'] < 100*FS]
