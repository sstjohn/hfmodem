# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-18 16:42Z and 12-17 15:36Z: after the peer's T27 to our
first body, c1 goes up a short form, as an SL6 normal short on the peer's
1.250 s raster, not as a long the peer keys through.

Row 15 has no SCS sender tape. Every taped T27 to a short-class packet draws
the next short form up 1.250 s later (k0003 1486.810 -> 1488.061, S2 4.362 ->
5.610); none draws a long. Both flights keyed c1 as an SL5 long and the peer
kept answering on the short raster (16:42Z: 76.517, 77.767 in our stream; the
witness at 80.267, 81.517 inside our long), so c1 was never read."""
from functools import cache
import json

import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_late_answer_1215 import read_word
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire, respond
from hfmodem.tests.shrike.test_p4turn import FS, machine

FLIGHTS = {
    '20261218T164206': (74.341708, 75.268, 79.341708),
    '20261217T153631': (74.392250, 75.317, 79.392250),
}


@cache
def capture(prefix):
    probe = require_one_input(OPERATOR_DATA/'captures', f'onair-{prefix}*/p4-probe.json')
    return probe.parent, json.loads(probe.read_text())


def emission(prefix, at):
    found = [e for e in capture(prefix)[1]['emissions'] if abs(e['audio_start']/FS-at) < .001]
    assert len(found) == 1
    return found[0]


def heard_word(prefix, at):
    found = [h for h in capture(prefix)[1]['heard'] if h['kind'] == Kind.WORD
             and not h['provisional'] and abs(h['onset_sample']/FS-at) < .002]
    assert found
    return found[0]


def flown_turn(prefix):
    body_at, _, long_at = FLIGHTS[prefix]
    body, trial = emission(prefix, body_at), emission(prefix, long_at)
    # What the flight keyed in c1's place: the SL5 long this pin replaces.
    assert (body['status'], len(bytes.fromhex(body['payload']))) == (0, 31)
    assert (trial['kind'], trial['status'], len(bytes.fromhex(trial['payload']))) == (
        Kind.LONG, 0x61, 203)
    wire = bytes.fromhex(body['payload'])+bytes.fromhex(trial['payload'])+b'tail'*100
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue_wire(queue, wire)
    turn._begin_data_turn(round(body_at*FS))
    first = turn.keyed()
    assert (first.kind, first.payload) == (Kind.BODY, wire[:31])
    return turn, queue, first, wire


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('prefix', FLIGHTS)
def test_t27_to_the_first_body_keys_c1_as_an_sl6_normal_short_on_the_peer_raster(prefix, partial):
    _, t27_at, _ = FLIGHTS[prefix]
    assert heard_word(prefix, t27_at)['word'] == 'T27'
    turn, queue, first, wire = flown_turn(prefix)
    keys = p4waveforms.reachable_keys(turn)
    c1 = respond(turn, 'T27', t27_at, partial)
    assert (c1.kind, c1.level, c1.header, c1.status, c1.payload, c1.repeat) == (
        Kind.NORMAL, 6, 'A', 1, wire[31:115], False)
    # Rule 1: 0.325 s after the peer's word, on its 1.250 s raster.
    assert c1.stream_sample == first.stream_sample+round(1.25*FS)
    assert c1.stream_sample/FS == pytest.approx(t27_at+.325, abs=.003)
    assert p4waveforms.cache_key(Kind.NORMAL, payload=c1.payload, status=1, level=6) in keys
    assert queue.tx_acked_bytes == 31 and turn.counter == 1
    assert turn.outbox.inflight == wire[31:115]
    assert all(p.kind in (Kind.BODY, Kind.NORMAL) for p in turn._emissions.values())


@pytest.mark.parametrize('partial', [False, True])
def test_1642_the_peers_held_t27s_repeat_the_sl6_c1_on_b_then_announce_it_down(partial):
    # Row 2 / rule 3: the same T27 again takes nothing and the short goes
    # again on B (S2 5.610 -> 6.840). 76.517 and 77.767 are the peer's
    # recorded words on the raster our SL6 copies answer to. The T27 to
    # the B copy lowers c1, two copies a form (S1 90.850-93.350), behind
    # v8 (row 12).
    prefix = '20261218T164206'
    directory, _ = capture(prefix)
    audio = tape(directory)
    cfo = heard_word(prefix, 75.268)['cfo_hz']
    onsets = [heard_word(prefix, 75.268)['onset_sample']+round(k*1.25*FS) for k in range(3)]
    assert [read_word(audio, at, cfo).word for at in onsets] == ['T27']*3
    turn, queue, first, wire = flown_turn(prefix)
    copies = [respond(turn, 'T27', at/FS, partial) for at in onsets]
    for k, copy in enumerate(copies[:2]):
        assert (copy.kind, copy.level, copy.status, copy.payload) == (
            Kind.NORMAL, 6, 1, wire[31:115])
        assert (copy.header, copy.repeat) == (('A', False) if k == 0 else ('B', True))
        assert copy.stream_sample == first.stream_sample+round((k+1)*1.25*FS)
    lower = copies[2]
    assert (lower.kind, lower.value, lower.header) == (Kind.SHORT, 8, 'A')
    assert lower.stream_sample == first.stream_sample+round(3*1.25*FS)
    assert queue.tx_acked_bytes == 31
