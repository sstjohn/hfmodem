# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 40 m 12-09 17:49Z, 10-50 s, the mail client failing at 24.42 s as it
did: our 0x40 body covers the head of the gateway's next packet and the flight
left the slots behind it empty (26.92 s, 50.67 s). A requester not yet granted
asks again in every slot it owns (k0003 1533.338, 1535.188, 1537.038; mon
4128.498, 4129.747)."""

from unittest.mock import patch

import pytest

from hfmodem.shrike.p4receiver import Kind
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_ws8eoc_1209 as ws
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset
from hfmodem.tests.shrike.test_p4turn import LINK_1125

FS = 48000
CYCLE = round(1.25 * FS)


def delivered(capture, lane='stream.json'):
    with patch.object(ws, 'END', round(50 * FS)):
        return ws.delivered(capture, lane)


@pytest.fixture(scope='module')
def probe():
    flying = {name: value for name, value in preset().items() if name in LINK_1125}
    with patch.object(flights, 'tape', delivered), \
            patch.object(flights, 'own_transmissions', ws.keyed_spans), \
            patch.object(flights, 'Stream', ws.Flown):
        return flights.replay('ws8eoc-1209', fail_at=24.42, **flying)


def test_the_slot_behind_our_request_body_carries_the_request(probe):
    body = next(e for e in flights.keyed(probe) if e['kind'] == Kind.BODY and e['status'] == 0x40)
    behind = [e for e in flights.keyed(probe) if e['at'] > body['at']]
    assert abs(behind[0]['at'] - body['at'] - CYCLE) <= FS // 100
    assert all((e['kind'], e['status']) == (Kind.BODY, 0x40) for e in behind)


def test_every_slot_is_keyed_from_the_opening_body_to_the_end(probe):
    keys = [e['at'] for e in flights.keyed(probe)]
    assert round(keys[0] / FS, 2) == 11.94 and round(keys[-1] / FS, 2) == 49.44
    assert all(abs(b - a - CYCLE) <= round(.006 * FS) for a, b in zip(keys, keys[1:]))
