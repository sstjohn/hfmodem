# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 40 m 12-09 17:49Z, 34-84 s, the mail client failing at 24.42 s as
it did. The flight's request cooldown refused the bodies its offers drew at
35.67-46.92 s, acked the v10 and v57 shorts that followed, and went out with
X27 blind. An offer read is answered with the request in its own slot whatever
the spacing (k0003 1458.161, 1468.437; S2 108.380), and a requester not yet
granted asks again in every slot it owns (k0003 1533.338, 1535.188, 1537.038;
mon 4128.498, 4129.747). The gateway's shorts on its own raster start under
those bodies: it did not hear the request, and they draw no ack word."""

from unittest.mock import patch

import pytest

from hfmodem.shrike.p4receiver import Kind
from hfmodem.shrike.p4turn import ANSWER_S
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_ws8eoc_1209 as ws
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset
from hfmodem.tests.shrike.test_p4turn import LINK_1125

FS = 48000
CYCLE = round(1.25 * FS)


def delivered(capture, lane='stream.json'):
    with patch.object(ws, 'END', round(84 * FS)):
        return ws.delivered(capture, lane)


@pytest.fixture(scope='module')
def probe():
    flying = {name: value for name, value in preset().items() if name in LINK_1125}
    with patch.object(flights, 'tape', delivered), \
            patch.object(flights, 'own_transmissions', ws.keyed_spans), \
            patch.object(flights, 'Stream', ws.Flown):
        return flights.replay('ws8eoc-1209', fail_at=24.42, **flying)


def offers(probe):
    return sorted({h['onset_sample'] for h in probe.heard
                   if h['kind'] == Kind.NORMAL and h.get('status') == 0x42
                   and not h['provisional']})


def test_the_request_body_answers_the_first_offer_read_in_its_slot(probe):
    offer = offers(probe)[0]
    body = next(e for e in flights.keyed(probe) if e['kind'] == Kind.BODY)
    assert round(offer / FS, 2) == 34.76
    assert abs(body['at'] - offer - round(ANSWER_S * FS)) <= FS // 100
    assert body['status'] == 0x40


def test_every_offer_read_draws_the_request_and_no_ack_word(probe):
    keys = flights.keyed(probe)
    drawn = [next(e for e in keys if abs(e['at'] - onset - round(ANSWER_S * FS)) <= FS // 100)
             for onset in offers(probe)]
    # Class B, row 43 / WS8EOC 12-09 17:49Z: each completed 0x42
    # copy takes its request. The later copies start under our own bodies, so
    # which of them combine to a CRC follows from the spans those bodies mask.
    assert [round(onset / FS, 2) for onset in offers(probe)] == [34.76, 37.26, 41.01]
    assert all((e['kind'], e['status']) == (Kind.BODY, 0x40) for e in drawn)


def test_the_request_goes_out_in_every_slot_until_the_end(probe):
    first = next(e['at'] for e in flights.keyed(probe) if e['kind'] == Kind.BODY)
    asked = [e for e in flights.keyed(probe) if e['at'] >= first]
    assert all((e['kind'], e['status']) == (Kind.BODY, 0x40) for e in asked)
    assert round(asked[-1]['at'] / FS, 2) == 83.19
    assert probe.reason == 'session ceiling'


def test_every_slot_is_keyed_from_the_offers_to_the_end(probe):
    keys = [e['at'] for e in flights.keyed(probe, 34.)]
    assert round(keys[0] / FS, 2) == 34.43 and round(keys[-1] / FS, 2) == 83.19
    assert all(abs(b - a - CYCLE) <= round(.006 * FS) for a, b in zip(keys, keys[1:]))
