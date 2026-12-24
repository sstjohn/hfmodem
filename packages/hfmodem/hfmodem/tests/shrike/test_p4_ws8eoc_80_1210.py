# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 80 m 12-10 01:48Z, the first 24 s as the modem was handed them.

Live, the gateway's Y27 + greeting body at 17.262 read weak and its body only
after the decision, and the 18.187 slot went unkeyed. From 21.611 it keyed V27
to each of our T27s, 35 times, while we waited for the mail client's bytes, and
then fell silent. The replay ends at our request: the V27s after it answered
T27s on air."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike.p4receiver import Kind
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset, tape
from hfmodem.tests.shrike.test_p4turn import LINK_1125
from hfmodem.tests.shrike.test_p4_ws8eoc_1209 import keyed_spans

FS = 48000
END = round(24 * FS)
CAPTURE = OPERATOR_DATA / 'captures' / flights.CAPTURES['ws8eoc-80-1210']


def steps():
    gaps = json.loads(require_input(CAPTURE / 'recording.json').read_text())['lanes']['rx']['gaps']
    lost, journal = 0, []
    for start, end in gaps:
        journal.append((start - lost, end - start, .0028))
        lost += end - start
    return gaps, journal


def delivered(capture, lane='stream.json'):
    audio = tape(capture, lane)
    keep = np.ones(len(audio), bool)
    for start, end in steps()[0]:
        keep[start:end] = False
    return audio[keep][:END]


class Flown(flights.Stream):
    def __init__(self, audio):
        super().__init__(audio)
        self.journal = steps()[1]

    @property
    def air_at(self):
        return [step[:2] for step in self.journal if step[0] <= self.pos + FS // 4]

    @property
    def air_lost(self):
        return sum(step for _, step in self.air_at)


@pytest.fixture(scope='module')
def probe():
    flying = {name: value for name, value in preset().items() if name in LINK_1125}
    with patch.object(flights, 'tape', delivered), \
            patch.object(flights, 'own_transmissions', keyed_spans), \
            patch.object(flights, 'Stream', Flown):
        return flights.replay('ws8eoc-80-1210', **flying)


def keys(probe, after=0.):
    return [e for e in probe.link_events if e['event'] == 'Keyed' and e['at'] >= after * FS]


def test_the_weak_head_of_the_unread_greeting_draws_a_repeat_request_in_its_slot(probe):
    head = next(h for h in probe.heard if h['kind'] == Kind.WORD and h.get('word') == 'Y27'
                and abs(h['onset_sample'] / FS - 17.262) < .02)
    answer = keys(probe, 17.3)[0]
    assert (answer['word'], answer['purpose']) == ('V27', 'repeat-request')
    assert abs(answer['at'] - head['onset_sample'] - round(.925 * FS)) <= round(.006 * FS)


def test_the_body_read_on_its_repeat_is_acked_and_the_greeting_delivered(probe):
    body = next(h for h in probe.heard if h['kind'] == Kind.BODY and h.get('crc_ok'))
    assert bytes.fromhex(body['data']).startswith(b'RMS Trimode 1.4.4.0\r\nW9SSJ has ')
    # The repeat at 18.511 gave only its Y27 by the decision, and a take
    # deferred from the first copy never keys into an unread slot (row 34,
    # WS8EOC-80 12-17 14:14:47Z). v13 then draws X27 (row 33); the gateway's
    # V27 after it is no packet, so X27 is keyed again (k0055 16.72).
    assert [(round(e['at'] / FS, 2), e['word']) for e in keys(probe, 19)[:3]] == [
        (19.44, 'V27'), (20.69, 'X27'), (21.94, 'X27')]


def test_a_standing_v27_hands_us_an_idle_turn_with_nothing_queued(probe):
    assert not any(e['event'] == 'standing-v27-blocked' for e in probe.link_events)
    # Row 46 / W05 05:24Z (2d6917fd8): the run hands us the turn; with
    # nothing queued we start idle v13, not the empty request.
    turn = keys(probe, 23)[0]
    assert (turn['kind'], turn['value'], turn['state']) == (Kind.SHORT, 13, 'ISS_LADDER')
    assert round(turn['at'] / FS, 2) == 23.19


def test_every_slot_is_keyed_from_the_greeting_to_the_request(probe):
    at = [e['at'] for e in keys(probe, 18)]
    assert len(at) == 5
    assert all(abs(b - a - 60000) <= round(.006 * FS) for a, b in zip(at, at[1:]))
