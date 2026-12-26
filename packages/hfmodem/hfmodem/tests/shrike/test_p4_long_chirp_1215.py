# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike import compress
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_ws8eoc_0048_1216 import n, packets, source
from hfmodem.tests.shrike.test_p4turn import machine


@pytest.mark.parametrize('index,previous', [(1, 'U27'), (11, 'Z27')])
def test_ws8eoc_0048_sl2_acceptance_advances_but_refusal_keeps_source_on_the_long_raster(index, previous):
    # Rows 6/11, rule 4, S2 78.712->82.470; approved 12-16 for
    # WS8EOC-80 12-16 00:48Z. No stock refused-SL2 tape covers chirp.
    # The earlier changed X27 still takes c1 and sends c2 in SL2.
    rows = packets()
    row, _, _, word = rows[index]
    payload = bytes.fromhex(row['payload'])
    raw = source() if index == 1 else compress.Supervisor().feed(bytes.fromhex(rows[8][0]['payload']))
    turn, queue = machine(data='long', long_level=2, normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(raw)
    assert turn.outbox.transfer(40) == payload
    turn.counter, turn._first_data, turn._heard = 1, False, previous
    turn._next = Proposal(Kind.LONG, row['audio_start'], payload=payload, status=0x61,
                          state=State.ISS_DATA, level=2)
    turn._cut_word = previous
    sent = turn.keyed()
    following = heard(turn, word, False)
    assert following.stream_sample == sent.stream_sample + n(3.75)
    if word.word == 'Z27':
        assert following.repeat and following.payload == payload
        word = replace(word, stream_sample=word.stream_sample + n(3.75))
        following = heard(turn, word, False)
    assert all(p.kind in (Kind.LONG, Kind.CHIRP) for p in turn._emissions.values())
    if word.word == 'Z27':
        assert (following.kind, following.level, following.status, following.payload) == (
            Kind.CHIRP, None, 0x61, payload[:22])
        assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == payload[:22]
    else:
        assert word.word == 'X27'
        assert (following.kind, following.level, following.status, following.payload) == (
            Kind.LONG, 2, 0x62, bytes.fromhex(rows[2][0]['payload']))
        assert queue.tx_acked_bytes == len(payload)
