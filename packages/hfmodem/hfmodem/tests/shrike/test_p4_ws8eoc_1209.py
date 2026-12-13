# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 40 m 12-09 17:49Z, 10-26 s, as the modem was handed it: the stream
spliced at each stamped step (200 samples at 537856, inside the opening body;
268 at 688384), the steps in the capture's journal.

Live, the body went unread across its splice, the first two normal shorts were
placed 17 ms late on a raster carried over it, and the SID never reached the
mail client."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike.p4receiver import Kind
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset, tape
from hfmodem.tests.shrike.test_p4turn import LINK_1125

FS = 48000
END = round(26 * FS)
CAPTURE = OPERATOR_DATA / 'captures' / flights.CAPTURES['ws8eoc-1209']
# Stream latency, without and with the P4 answer residual of this flight.
LAGS = (1092, 1812)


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


def keyed_spans(capture, recorded):
    spans = [(e['audio_start'], e['audio_end']) for e in recorded['emissions']]
    sent = np.flatnonzero(tape(capture, 'submitted-tx.json'))
    runs = np.split(sent, np.flatnonzero(np.diff(sent) > FS // 100) + 1)
    spans += [(int(run[0]) + LAGS[0], int(run[-1]) + 1 + LAGS[1]) for run in runs if run.size]
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(span) for span in merged]


class Flown(flights.Stream):
    """The journal fills as the callback reaches each step, a read's length ahead of the reader."""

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
        return flights.replay('ws8eoc-1209', **flying)


def packets(probe):
    return [h for h in probe.heard if h.get('crc_ok')]


def test_the_opening_body_reads_across_the_200_samples_lost_inside_it(probe):
    body = next(h for h in packets(probe) if h['kind'] == Kind.BODY)
    assert body['status'] == 0
    assert bytes.fromhex(body['data']).startswith(b'RMS Trimode 1.4.4.0\r\nW9SSJ has ')


def test_c1_is_read_on_its_first_copy_behind_the_late_body(probe):
    # The body read only after our held V27 went out, and the gateway had taken
    # that V27 for its answer: c1 followed at 12.2475 s into a slot kept for a word.
    first = next(h for h in packets(probe) if h['kind'] == Kind.NORMAL)
    assert first['counter'] == 1 and abs(first['onset_sample'] / FS - 12.2475) < .020
    answer = next(e for e in probe.link_events
                  if e['event'] == 'Keyed' and e['at'] > first['onset_sample'])
    assert answer['word'] == 'X27' and round(answer['at'] / FS, 2) == 13.18


def test_c1_c2_and_c3_reach_the_mail_layer_with_the_sid_and_its_challenge(probe):
    accepted = [(e['counter'], e['new_source_bytes']) for e in probe.link_events
                if e['event'] == 'source-accept']
    assert accepted[:3] == [(1, 40), (2, 40), (3, 37)]
    text = b''.join(bytes.fromhex(h['data']) for h in packets(probe) if h['kind'] == Kind.NORMAL)
    assert b'[WL2K-5.0-B2FWIHJM$]\r;PQ: ' in text


def test_the_gateways_raster_holds_across_the_268_sample_step(probe):
    # c1 either side of 688384: 268 samples closer in the stream, a cycle apart on air.
    first, second = [h for h in packets(probe) if h['kind'] == Kind.NORMAL][:2]
    assert first['counter'] == second['counter'] == 1
    assert abs(second['onset_sample'] - first['onset_sample'] - 60000) <= round(.002 * FS)


def test_every_slot_is_keyed_through_both_steps(probe):
    keys = [e['at'] for e in probe.link_events if e['event'] == 'Keyed']
    assert len(keys) == 12
    assert all(abs(b - a - 60000) <= round(.006 * FS) for a, b in zip(keys, keys[1:]))
