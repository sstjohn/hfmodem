# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""With bytes queued, a peer data packet whose field ends in padding draws our
request in its answer slot, its first copy and every repeat. Gateways granted
requests keyed to fill or part-filled packets without the offer bit (WS8EOC
09-29 23:27Z, WS8EOC 11-28, K4MSU 12-12 02:35Z, WS8EOC 12-12 04:48Z), and
WS8EOC-40 12-12 14:28Z repeated a part-filled packet while we only acked it."""

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Emission, P4Receiver, Role
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4_client_turn_1125 import SID, STOCK, at, hear
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
from hfmodem.tests.shrike.test_p4turn import FS, machine

PADDED = b'585469\rCMS via WS8EOC >\r'.ljust(128, b'\x1e')
FULL = bytes(range(32, 160))


def station(queued):
    m, a = machine(role='irs', data='body', prekey_lead=.025, **STOCK)
    if queued:
        a.on_host_data(SID)
    m.first_body = False
    return m, a, P4Receiver(FS, admitted=True, breakin=True)


def answer(m, rx, onset, field, status=0x03):
    hear(m, rx, packet(onset, Kind.NORMAL, status, field).observation)
    p = m.decide(onset + round(m.t[Kind.NORMAL] * FS) - m.lead)
    assert p is not None and p.stream_sample == onset + round(m.t[Kind.NORMAL] * FS)
    m.keyed(p.stream_sample)
    rx.note_emission(Emission(p.kind, Role.ISS if p.kind == Kind.BODY else Role.IRS,
                              p.stream_sample, .798 if p.kind == Kind.BODY else .244,
                              packet_reply=p.kind == Kind.BODY))
    return p


def test_a_padded_packet_draws_the_request_while_bytes_wait():
    m, _, rx = station(queued=True)
    p = answer(m, rx, at(18.511), PADDED)
    assert (p.kind, p.status, p.payload, p.state) == (Kind.BODY, 0x40, b'', State.IRS_BREAKIN)


def test_a_full_packet_draws_a_word_while_bytes_wait():
    m, _, rx = station(queued=True)
    p = answer(m, rx, at(18.511), FULL)
    assert p.kind == Kind.WORD and p.state == State.IRS_ANSWER


def test_with_nothing_queued_a_padded_packet_draws_a_word():
    m, _, rx = station(queued=False)
    p = answer(m, rx, at(18.511), PADDED)
    assert p.kind == Kind.WORD and p.state == State.IRS_ANSWER


def test_a_repeat_of_an_acknowledged_padded_packet_draws_the_request():
    m, a, rx = station(queued=False)
    first = answer(m, rx, at(18.511), PADDED)
    assert first.kind == Kind.WORD
    a.on_host_data(SID)
    p = answer(m, rx, at(19.761), PADDED)
    assert (p.kind, p.status, p.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)
