# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC-80 12-19 06:26Z: a changed plain word after W27 takes the
stepped-down packet, and the sender goes on to the next counter.

Row 10 / rule 3: S2 37.460 V27, W27 drew SF16 c2 0x62 at 41.220; X27 took
it and new c3 0x63 bytes followed at 44.960. W27 opens no trial. The flight
read 216.457's X27 as refusing a W27 trial and re-cut c2 at 141, 69 and 40
bytes under X27 and then Z27 to the chirp."""
import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire, respond
from hfmodem.tests.shrike.test_p4turn import FS, machine

C0, C1, C2 = b'0'*203, b'1'*514, b'2'*203
TAIL = b'tail'*100


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('plain', ['X27', 'V27'])
def test_ws8eoc_0626_changed_plain_word_after_w27_takes_c2_and_keys_c3(plain, partial):
    turn, queue = machine(data='long', long_level=3, normal_long=True,
                          breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    queue_wire(queue, C0+C1+C2+TAIL)
    turn._first_data, turn._heard, turn._plain_heard = False, 'V27', 'V27'
    turn._take_form(5)
    turn._data(round(201.783*FS))
    c0 = turn.keyed()
    assert (c0.level, c0.status, c0.payload) == (5, 0x60, C0)
    c1 = respond(turn, 'T27', 205.207, partial)
    assert (c1.level, c1.status, c1.payload) == (6, 0x61, C1)
    again = respond(turn, 'T27', 208.957, partial)
    assert again.repeat and again.payload == C1
    c2 = respond(turn, 'W27', 212.707, partial)
    assert (c2.level, c2.status, c2.payload) == (5, 0x62, C2)
    c3 = respond(turn, plain, 216.457, partial)
    assert (c3.kind, c3.level, c3.status, c3.payload, c3.repeat) == (
        Kind.LONG, 5, 0x63, TAIL[:203], False)
    assert c3.stream_sample/FS == pytest.approx(216.783, abs=.003)
    assert queue.tx_acked_bytes == len(C0+C1+C2) and turn.counter == 3
    assert turn.outbox.inflight+bytes(queue._outbuf) == TAIL
