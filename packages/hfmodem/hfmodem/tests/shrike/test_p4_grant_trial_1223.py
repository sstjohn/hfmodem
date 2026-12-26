# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""T27 to a turn's first body starts a trial which V27 takes and X27 refuses."""
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4_client_turn_1125 import at
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import long_packet
from hfmodem.tests.shrike.test_p4turn import FS, machine, word

SOURCE = bytes(range(48, 123)) * 3


def answer(m, a, name):
    last = m.last
    onset = last.stream_sample + at(3.425 if last.kind == Kind.LONG else .925)
    m.observe(word(name, onset, extent=.245, responds_to=last.stream_sample), now=onset + at(.25))
    p = m.decide(onset + at(.26))
    if p is None:
        due = m._own_slot()
        m.silence(due - m.lead)
        p = m.decide(due - m.lead)
    assert p is not None
    return m.keyed()


@pytest.mark.parametrize('before', [None, 'X27', 'V27', 'Z27'])
@pytest.mark.parametrize('held', [1, 2, 6])
@pytest.mark.parametrize('settles', ['X27', 'V27'])
@pytest.mark.parametrize('counter_turn', [True, False])
def test_only_v27_takes_the_packet_behind_a_t27_body(before, held, settles, counter_turn):
    """Of 28 T27 holds behind our first body, 21 ended in X27 at 7.50 s, six in
    Z27 and none in V27. VE3KPG 12-19 22:24Z took the same bytes sent again
    after the X27; VE3KPG 12-15 15:32Z never had the ones counted as taken."""
    m, a = machine(data='long', breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    a.on_host_data(SOURCE)
    m._heard = before
    if before in ('X27', 'V27'):
        m._plain_heard = before
    if counter_turn:
        m.state = State.IRS_BREAKIN
        m._counter_body(FS)
    else:
        m._begin_data_turn(FS)
    body = m.keyed()
    assert (body.kind, body.payload) == (Kind.BODY, SOURCE[:31])
    trial = answer(m, a, 'T27')
    assert trial.payload and trial.payload == SOURCE[31:31 + len(trial.payload)]
    assert a.tx_acked_bytes == 31
    for _ in range(held - 1):
        answer(m, a, 'T27')
        assert a.tx_acked_bytes == 31
    lent = len(m.outbox.inflight)
    answer(m, a, settles)
    assert a.tx_acked_bytes == 31 + (lent if settles == 'V27' else 0)
    if settles == 'X27':
        assert a._buffer_raw == len(SOURCE) - 31


@pytest.mark.parametrize('held', [1, 6])
@pytest.mark.parametrize('settles', ['X27', 'V27'])
def test_a_late_read_offer_opens_the_same_trial(held, settles):
    """Our turn, its last word X27, then the peer's: its long offers the turn
    and is read a slot late, as K4MSU-80 12-16 05:34Z 279.054 was. K4SHP 12-20
    16:00Z 68.2 answered the body sent there T27, held to X27 at 7.50 s."""
    m, a = machine(role='irs', data='long', long_level=3, breakin='stock', answer_offset=.925,
                   long_answer_offset=3.425, prekey_lead=.079)
    a.on_host_data(b'earlier turn')
    m._begin_data_turn(FS)
    m.keyed()
    answer(m, a, 'X27')
    assert m._heard == 'X27' and a.tx_acked_bytes == len(b'earlier turn')

    m.state = State.IRS_ANSWER
    a.on_host_data(SOURCE)
    offer = m.last.stream_sample + round(6.*FS)
    m._open_receive_epoch(offer - round(3.75*FS))
    m.observe(RegisteredObservation(replace(long_packet(), stream_sample=offer, late_decode=True),
                                    Registered.NEW), now=offer + round(3.40*FS))
    due = offer + round(7.175*FS)
    m.decide(due - m.lead)
    body = m.keyed()
    assert (body.kind, body.payload, body.stream_sample) == (Kind.BODY, SOURCE[:31], due)
    before = a.tx_acked_bytes + 31
    for _ in range(held):
        answer(m, a, 'T27')
        assert a.tx_acked_bytes == before
    lent = len(m.outbox.inflight)
    answer(m, a, settles)
    assert a.tx_acked_bytes == before + (lent if settles == 'V27' else 0)
