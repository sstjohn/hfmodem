# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The 12-06 station defaults retain ACK budget and accept both gateway grants."""

import pytest

from hfmodem.shrike import arq, onair
from hfmodem.shrike.p4host import P4Host, P4Outbox
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.shrike.test_p4turn import FS, IO, word
from hfmodem.tests.shrike.test_p4_client_turn_1125 import SID, at
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet


def default_machine():
    link = arq.PactorArq(IO())
    link.state = arq.State.CONNECTED
    link.on_host_data(SID)
    return P4Turn(P4Outbox(link), P4Host(), role='irs', data='long'), link


def test_parser_and_turn_machine_agree_on_station_defaults():
    args = onair.build_parser().parse_args([])
    m, _ = default_machine()
    assert args.p4_answer_offset == .910
    assert args.p4_breakin == m.breakin == 'body'
    assert args.p4_long_answer_offset == 3.400
    assert args.p4_turnaround == .330
    assert {kind.value: value for kind, value in m.t.items()} == {
        'short': .910, 'body': .910, 'normal': .910, 'long': 3.400, 'chirp': 3.400,
    }
    assert m.turnaround == round(.330 * FS)


@pytest.mark.parametrize('grant', ['V27', 'Y27+0x40'], ids=['WS8EOC', 'VE3KPG'])
def test_default_entry_accepts_both_gateway_grants(grant):
    m, link = default_machine()
    m.observe(packet(at(10), Kind.LONG, 0x40), now=at(10 + 3.28))
    request = m.decide(at(10 + 3.400) - m.lead)
    assert request.stream_sample == at(10 + 3.400)
    assert request.kind == Kind.WORD and request.word == 'Y27'
    assert request.state == State.IRS_BREAKIN
    m.keyed(request.stream_sample)
    onset = request.stream_sample + at(.950)
    if grant == 'V27':
        m.observe(word('V27', onset, extent=.243, responds_to=request.stream_sample),
                  now=onset + at(.243))
        due = max(request.stream_sample + at(1.25), onset + at(.330))
    else:
        m.observe(packet(onset, Kind.BODY, 0x40, responds_to=request.stream_sample),
                  now=onset + at(.805))
        due = onset + at(.910)
    first = m.decide(due - m.lead)
    assert first is not None and first.payload == SID[:31]
    assert first.kind == Kind.BODY and first.status == 0
    assert first.state == (State.ISS_DATA if grant == 'V27' else State.ISS_DATA_ACK)
    assert first.stream_sample == due and m.can_key(first)
    assert link.tx_acked_bytes == 0
