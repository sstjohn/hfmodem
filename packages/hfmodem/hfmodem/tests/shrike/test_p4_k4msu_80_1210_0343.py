# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 80 m 12-10 03:43Z, the first 40 s as the modem was handed them.

The greeting body at 21.008 read only after its decision and drew V27; the
gateway repeated it at 22.258. Live, that copy's inline body decode took
62.4 ms ahead of the decision, the X27 it owed at 23.183 missed its slot, and
nothing was keyed again: the gateway sent its normal short c1 in every slot to
67.258 and the link ended "peer silent". The replay costs the two body decodes
and the reads as they were flown."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import p4host, p4oracle, p4turn
from hfmodem.shrike.p4hold import BreakinHold
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset, tape
from hfmodem.tests.shrike.test_p4turn import LINK_1125

FS = 48000
END = round(40 * FS)
CAPTURE = OPERATOR_DATA / 'captures' / flights.CAPTURES['k4msu-80-1210-0343']
REPEAT = round(22.258 * FS)
C1 = round(23.508 * FS)
ANSWER = round(.925 * FS)
BODY_DECODES = {round(21.008 * FS): .0294, REPEAT: .0624}
SLOW_READ = (round(23.0 * FS), .0827)
SID = b'[WL2K-5.0-B2FWIHJM$]'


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
    return [(e['audio_start'], e['audio_end']) for e in recorded['emissions']]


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


def fly(slow_read=None, **reads):
    """Replay the flight; returns the probe, the body decodes as (head, stream
    sample when it ran) and the payloads handed to the mail layer."""
    flown, decodes, payloads = {}, [], []
    read_window, accept = P4Receiver.read_window, p4host.P4Host.accept
    body_after, inline = p4oracle.body_after, BreakinHold.inline

    class Live(Flown):
        def __init__(self, audio):
            super().__init__(audio)
            flown['stream'] = self

    def costed(decode, head, *args, **kwargs):
        result = decode(*args, **kwargs)
        stream = flown['stream']
        cost = next((c for at, c in BODY_DECODES.items()
                     if abs(head.stream_sample - at) < FS // 20), 0.)
        decodes.append((head.stream_sample, max(stream.wall, stream.pos)))
        stream.wall = max(stream.wall, stream.pos) + round(cost * FS)
        return result

    def slowed(self, *args, **kwargs):
        result = read_window(self, *args, **kwargs)
        stream = flown['stream']
        if 'slowed' not in flown and stream.pos >= slow_read[0]:
            flown['slowed'] = stream.pos
            stream.wall = max(stream.wall, stream.pos) + round(slow_read[1] * FS)
        return result

    def accepted(self, frame, *args, **kwargs):
        payload = accept(self, frame, *args, **kwargs)
        if payload:
            payloads.append(payload)
        return payload

    flying = {name: value for name, value in preset().items() if name in LINK_1125}
    with patch.object(flights, 'tape', delivered), \
            patch.object(flights, 'own_transmissions', keyed_spans), \
            patch.object(flights, 'Stream', Live), \
            patch.object(p4oracle, 'body_after', lambda audio, fs, origin, head, **kw:
                         costed(body_after, head, audio, fs, origin, head, **kw)), \
            patch.object(BreakinHold, 'inline', lambda hold, audio, origin, head:
                         costed(inline, head, hold, audio, origin, head)), \
            patch.object(p4host.P4Host, 'accept', accepted), \
            patch.object(P4Receiver, 'read_window', slowed if slow_read else read_window):
        probe = flights.replay('k4msu-80-1210-0343', **reads, **flying)
    return probe, decodes, b''.join(payloads)


@pytest.fixture(scope='module')
def flown():
    return fly(read_window=.020, read_partial=.0124)


@pytest.fixture(scope='module')
def held():
    return fly(SLOW_READ)


def events(probe, kind, after=0.):
    return [e for e in probe.link_events if e['event'] == kind and e['at'] >= after * FS]


def first_read(probe):
    return min(h['onset_sample'] for h in probe.heard
               if h['kind'] == 'normal' and h.get('crc_ok') and h['onset_sample'] >= C1 - FS // 20)


def test_the_answer_to_the_repeated_greeting_keys_before_its_body_decodes(flown):
    probe, decodes, _ = flown
    key = events(probe, 'Keyed', 23)[0]
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z
    # 472.155 -> 479.330: this gateway flight replay has not decoded the
    # current greeting copy at admission; its slot repeats our keyed V27.
    assert (key['word'], key['state']) == ('V27', 'IRS_ANSWER')
    assert key['ack_identity'] is None and not key['current_slot_accepted']
    assert events(probe, 'deferred-answer-cancelled')
    assert abs(key['at'] - REPEAT - ANSWER) <= round(.006 * FS)
    admitted = next(e for e in events(probe, 'KeyAdmission', 23) if e['at'] == key['at'])
    assert all(ran >= admitted['now_sample'] for head, ran in decodes
               if abs(head - REPEAT) < FS // 20)
    assert not events(probe, 'Refused', 23)


def test_an_answer_refused_at_its_key_holds_the_slot_with_our_repeat_word():
    can_key = p4turn.P4Turn.can_key
    refused = []

    def refusing(machine, proposal):
        if abs(proposal.stream_sample - REPEAT - ANSWER) < FS // 20 and not refused:
            refused.append(proposal)
            return False
        return can_key(machine, proposal)

    with patch.dict(flights._cache, clear=True), \
            patch.object(p4turn.P4Turn, 'can_key', refusing):
        probe, _, _ = fly(read_window=.020, read_partial=.0124)
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z
    # 472.155 -> 479.330: refusing our gateway replay's unread slot now
    # refuses V27, because the unverified deferred X27 was cancelled.
    assert [p.word for p in refused] == ['V27']
    assert refused[0].ack_identity is None and not refused[0].current_slot_accepted
    key = events(probe, 'Keyed', 23)[0]
    assert (key['word'], key['purpose']) == ('V27', 'slot-hold')
    assert abs(key['at'] - REPEAT - ANSWER) <= round(.006 * FS)


# WHY row 34, WS8EOC-80 12-17 14:14:47Z
# 472.155 -> 479.330: the flown gateway replay's unverified greeting take
# was cancelled, so c1 follows V27 and draws X27, just like the held replay.
@pytest.mark.parametrize('flight,word', [('flown', 'X27'), ('held', 'X27')])
def test_c1_reads_by_its_second_copy_and_its_answer_carries_the_sid_up(flight, word, request):
    probe, _, payloads = request.getfixturevalue(flight)
    read = first_read(probe)
    assert read <= C1 + round(1.25 * FS) + FS // 20
    keys = [e for e in events(probe, 'Keyed', 23) if e['at'] > read]
    assert keys[0]['word'] == word
    assert abs(keys[0]['at'] - read - ANSWER) <= round(.006 * FS)
    assert SID in payloads


def test_a_slow_read_costs_neither_the_slot_nor_the_next_packet(held):
    # Rule 1, WS8EOC-80 12-17 05:26Z 21.942-25.692: the standing word is
    # armed ahead of the read and keys its slot whatever the read costs.
    probe, _, _ = held
    assert not events(probe, 'Refused', 23)
    key = events(probe, 'Keyed', 23)[0]
    assert (key['kind'], key['word'], round(key['at'] / FS, 3)) == ('word', 'V27', 23.183)
    assert first_read(probe) < round(24 * FS)


@pytest.fixture(scope='module')
def audio():
    return delivered(CAPTURE)


@pytest.mark.parametrize('at', [36.008, 37.258, 38.508])
def test_a_normal_short_heard_off_its_posture_locks_on_the_link_carrier(audio, at):
    # The greeting body read at -2.77 Hz; the open lattice grid put these
    # c1 copies on the +15 Hz alias two training periods away.
    piece = audio[round((at - .01) * FS):round((at + .84) * FS)]
    lattice, _, cfo = p4oracle.training_origin(piece, FS, -2.77)
    assert abs(cfo + 2.4) <= 1.
    assert lattice > p4oracle.training_origin(piece, FS)[0]
