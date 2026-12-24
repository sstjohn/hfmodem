# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 80 m 12-10 09:17Z, the first 27 s as the modem was handed them.

After the greeting the gateway keyed V27 to each of our T27s, 17 times from
22.861. Live, every copy was confirmed 276 to 280 ms after its onset, 15 to
19 ms past the decision for the slot that follows it, so the standing run's
empty request never found a slot and we held T27 to the end. The replay hands
each word to the machine that much later than its own reads finish."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import p4chirprx, p4turn
from hfmodem.shrike.p4receiver import Kind
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset, tape
from hfmodem.tests.shrike.test_p4turn import LINK_1125
from hfmodem.tests.shrike.test_p4_ws8eoc_1209 import keyed_spans

FS = 48000
END = round(27 * FS)
CAPTURE = OPERATOR_DATA / 'captures' / flights.CAPTURES['ws8eoc-80-1210-0917']
READ_LAG = round(.015 * FS)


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


observe = p4turn.P4Turn.observe


def observed_late(self, reg, *, now=None):
    return observe(self, reg, now=None if now is None else now + READ_LAG)


@pytest.fixture(scope='module')
def probe():
    flying = {name: value for name, value in preset().items() if name in LINK_1125}
    with patch.object(flights, 'tape', delivered), \
            patch.object(flights, 'own_transmissions', keyed_spans), \
            patch.object(flights, 'Stream', Flown), \
            patch.object(p4turn.P4Turn, 'observe', observed_late):
        return flights.replay('ws8eoc-80-1210-0917', **flying)


def keys(probe, after=0.):
    return [e for e in probe.link_events if e['event'] == 'Keyed' and e['at'] >= after * FS]


def test_a_standing_run_confirmed_past_its_decision_takes_the_next_slot(probe):
    held, idle = keys(probe, 23)[:2]
    # The gateway's V27 is no packet, so the X27 its v5 copies kept (row 35b)
    # is keyed again (k0055 16.72).
    assert (round(held['at'] / FS, 2), held['word']) == (23.19, 'X27')
    # Row 46 / W05 05:24Z (2d6917fd8): the run hands us the turn; with nothing
    # queued it draws idle v13, not the empty request.
    assert (idle['kind'], idle['value'], idle['header'], idle['state']) == (
        Kind.SHORT, 13, 'A', 'ISS_LADDER')
    assert round(idle['at'] / FS, 2) == 24.44


def test_every_slot_is_keyed_from_the_greeting_acks_to_the_request(probe):
    at = [e['at'] for e in keys(probe, 19) if e['at'] <= round(24.5 * FS)]
    assert len(at) == 5
    assert all(abs(b - a - 60000) <= round(.006 * FS) for a, b in zip(at, at[1:]))


@pytest.mark.parametrize('nominal', (2088400, 2088495, 2088641))
def test_a_word_late_in_a_predicted_chirp_span_claims_no_chirp(nominal):
    # 43.513: the gateway's v5s had announced a chirp; it sent V27 at 44.115
    # instead, which the sweep took for a chirp with no burst at its onset.
    audio = np.asarray(tape(CAPTURE)[nominal - FS:nominal + 2 * FS], float)
    assert p4chirprx.acquire_sweep(audio, nominal_sample=FS, frequency_offset=4.63) is None
