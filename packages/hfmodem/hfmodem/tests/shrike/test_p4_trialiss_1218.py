# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-18 16:42Z: the peer's X27 after its T27 to our first body
refuses the c1 trial, and our sender re-cuts c1 at the same counter.

The peer keyed its previous word every 1.250 s after that T27 (76.517 and
77.767 in our receive stream while we were silent; the witness hears it at
80.267 and 81.517, inside our c1 long), so no long-class copy of c1 could be
read there. The X27 is the stock refusal (S2 74.632); the Z27 run that
follows is the form, not the verdict."""
from functools import cache
import json

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import sender_reaction
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire, respond
from hfmodem.tests.shrike.test_p4turn import FS, machine

BODY_AT = 74.341708
HEARD = (('T27', 75.268), ('T27', 79.017), ('X27', 82.767),
         ('Z27', 86.516), ('Z27', 90.267), ('Z27', 94.017))
# Flown c1 at 79.342: an SL5 long of 203 bytes, 0x61, the peer never read.
FLOWN = 79.341708


@cache
def probe():
    path = require_one_input(OPERATOR_DATA/'captures', 'onair-20261218T164206*/p4-probe.json')
    return json.loads(path.read_text())


def emission(at):
    found = [e for e in probe()['emissions'] if abs(e['audio_start']/FS-at) < .001]
    assert len(found) == 1
    return found[0]


def test_the_flight_heard_the_trial_words_on_the_short_raster():
    words = [(h['word'], round(h['onset_sample']/FS, 3)) for h in probe()['heard']
             if h['kind'] == Kind.WORD and not h['provisional']
             and BODY_AT*FS < h['onset_sample'] < 95*FS]
    assert sorted(set(words), key=lambda w: w[1]) == list(HEARD)
    # Every peer word sits on the 1.250 s raster of its T27 to our body.
    for _, at in HEARD:
        assert (at-HEARD[0][1])/1.25 == pytest.approx(round((at-HEARD[0][1])/1.25), abs=.002)


def test_first_body_trial_success_word_is_v27_so_x27_refuses():
    # Row 13/33: a first body is taken with X27, so a T27 in X27's place
    # leaves V27 as the take and X27 as the refusal (S2 V -> T -> X).
    assert sender_reaction('T27', 'X27', 'V27') == 'reform'
    assert sender_reaction('T27', 'V27', 'V27') == 'advance'
    assert sender_reaction('T27', 'T27', 'V27') == 'repeat'


@pytest.mark.parametrize('partial', [False, True])
def test_x27_after_body_t27_keeps_c1_and_announces_the_sl6_trial_down(partial):
    # Class B, row 15: the flown SL5 long c1 and its SL4/SL3/SL2/chirp
    # re-cuts drew only short-raster words. T27 to a short draws the next
    # short form (k0003 1486.810, S2 4.362): S1 88.680's SL6. X27 refuses
    # (S2 74.632) and the refused normal goes behind v8 (row 12). The
    # X27 sits on c1's answer slot; the flight's 82.767 answered the long.
    body = bytes.fromhex(emission(BODY_AT)['payload'])
    flown = emission(FLOWN)
    trial = bytes.fromhex(flown['payload'])
    assert (len(body), emission(BODY_AT)['status']) == (31, 0)
    assert (flown['kind'], flown['status'], len(trial)) == (Kind.LONG, 0x61, 203)
    wire = body+trial+b'tail'*100
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue_wire(queue, wire)
    turn._begin_data_turn(round(BODY_AT*FS))
    turn.keyed()
    name, at = HEARD[0]
    c1 = respond(turn, name, at, partial)
    assert (c1.kind, c1.level, c1.status, c1.payload) == (Kind.NORMAL, 6, 1, trial[:84])
    assert c1.stream_sample/FS == pytest.approx(at+.325, abs=.003)
    cut = respond(turn, 'X27', c1.stream_sample/FS+.925, partial)
    assert (cut.kind, cut.value, cut.header) == (Kind.SHORT, 8, 'A')
    assert cut.stream_sample == c1.stream_sample+round(1.25*FS)
    assert queue.tx_acked_bytes == 31
    assert turn.outbox.inflight+bytes(queue._outbuf) == wire[31:]
