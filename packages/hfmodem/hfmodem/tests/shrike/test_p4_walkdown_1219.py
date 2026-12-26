# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json

import pytest

from hfmodem.shrike import compress
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4turn import FS, machine

WS8EOC = 'onair-20261219T050811348324Z-b7052f25-4e72-4554-96fd-d0d469faa9ad'


def gateway_word(name, at):
    return Observation(Kind.WORD, FS, 0, round(at * FS), round(at * FS), .24, 0, .9,
                       word=name, score=.99)


@pytest.mark.parametrize('second', ['X27', 'Z27'])
def test_ws8eoc_0508_a_late_whole_z27_to_the_first_sl2_copy_keeps_the_form_for_the_repeat_answer(second):
    # WS8EOC-80 12-19 05:08Z keyed SL2 c2 at 514.381 and its repeat at 518.131;
    # the Z27 of 517.799, read whole only once the repeat was on the air,
    # lowered to chirp, and the X27 of 521.549 (0.989) that took the repeat was
    # never applied. The chirp re-sent its first 22 bytes at the taken c2, and
    # the gateway took c3 from byte 22.
    recorded = json.loads(require_input(OPERATOR_DATA / 'captures' / WS8EOC / 'p4-probe.json')
                          .read_text())
    keyed = {round(e['audio_start'] / FS, 3): e for e in recorded['emissions']}
    sl2 = keyed[514.381]
    assert (sl2['kind'], sl2['level'], sl2['status']) == ('long', 2, 0x62)
    payload = bytes.fromhex(sl2['payload'])
    after = bytes.fromhex(keyed[533.131]['payload'])
    assert after[:18] == payload[22:]
    turn, queue = machine(data='long', long_level=2, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(compress.Supervisor().feed(payload + after[18:]))
    assert turn.outbox.transfer(40) == payload
    turn.counter, turn._first_data, turn._heard = 2, False, 'V27'
    turn._next = Proposal(Kind.LONG, sl2['audio_start'], payload=payload, status=0x62,
                          state=State.ISS_DATA, level=2)
    first = turn.keyed()

    turn.silence(turn._own_slot() - turn.lead)
    repeat = turn.keyed()
    turn.observe(RegisteredObservation(gateway_word('Z27', 517.799), Registered.NEW,
                                       answered=repeat.stream_sample,
                                       responds_to=first.stream_sample),
                 now=repeat.stream_sample + round(.020 * FS))
    assert repeat.stream_sample == keyed[518.131]['audio_start']
    assert repeat.repeat and (repeat.kind, repeat.level, repeat.payload) == (Kind.LONG, 2, payload)
    assert turn._data_packet is first and queue.tx_acked_bytes == 0

    answer = gateway_word(second, 521.549)
    turn.observe(RegisteredObservation(answer, Registered.NEW, responds_to=repeat.stream_sample),
                 now=answer.stream_sample + round(.250 * FS))
    following = turn.keyed()
    if second == 'Z27':
        # A Z27 to the repeat lowers the form to the chirp that was flown.
        assert (following.kind, following.status, following.payload) == (
            Kind.CHIRP, 0x62, bytes.fromhex(keyed[521.881]['payload']))
        assert queue.tx_acked_bytes == 0
    else:
        assert queue.tx_acked_bytes == len(payload)
        assert (following.kind, following.level, following.status & 3) == (Kind.LONG, 2, 3)
        assert following.payload == after[18:]
