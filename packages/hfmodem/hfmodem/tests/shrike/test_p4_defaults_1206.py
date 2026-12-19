# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station defaults key on the stock grid and accept both gateway grants."""

import pytest

from hfmodem.shrike import arq, onair
from hfmodem.shrike.p4host import P4Host, P4Outbox
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.shrike.test_p4turn import IO, word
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
    assert args.p4_answer_offset == .925
    assert args.p4_breakin == m.breakin == 'stock'
    assert args.p4_long_answer_offset == 3.425
    assert {kind.value: value for kind, value in m.t.items()} == {
        'short': .925, 'body': .925, 'normal': .925, 'long': 3.425, 'chirp': 3.425,
    }


@pytest.mark.parametrize('grant', ['V27', 'Y27+0x40'], ids=['WS8EOC', 'VE3KPG'])
def test_default_entry_distinguishes_gateway_grant_and_counter(grant):
    m, link = default_machine()
    m.observe(packet(at(10), Kind.LONG, 0x40), now=at(10 + 3.28))
    request = m.decide(at(10 + 3.425) - m.lead)
    assert request.stream_sample == at(10 + 3.425)
    # k0003 1480.887, S2 111.812: Y27 + an idle 0x40 body answers a long's offer.
    assert (request.kind, request.status, request.payload) == (Kind.BODY, 0x40, b'')
    assert request.state == State.IRS_BREAKIN
    m.keyed(request.stream_sample)
    onset = request.stream_sample + at(.925)
    if grant == 'V27':
        m.observe(word('V27', onset, extent=.243, responds_to=request.stream_sample),
                  now=onset + at(.243))
        due = request.stream_sample + at(1.25)
        first = m.decide(due - m.lead)
        # S2 112.733, 113.060: V27 draws v13 one cycle after our body.
        assert (first.kind, first.value, first.state) == (Kind.SHORT, 13, State.ISS_LADDER)
    else:
        m.observe(packet(onset, Kind.BODY, 0x40, responds_to=request.stream_sample),
                  now=onset + at(.805))
        due = onset + at(.925)
        first = m.decide(due - m.lead)
        # k0003 1460.011, 1460.937: the gateway's own 0x40 body draws our data body.
        assert (first.kind, first.status, first.payload) == (Kind.BODY, 0, SID[:31])
        # Rows 22/28: k0003 1460.011 counters; V27 at 1461.861 grants.
        assert first.state == State.IRS_BREAKIN
        assert not [event for event in m.link_events if event['event'] == 'turn']
    assert first.stream_sample == due and m.can_key(first)
    assert link.tx_acked_bytes == 0
