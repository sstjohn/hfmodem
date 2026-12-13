# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 80 m 12-10 09:12Z: the grant read 0.6 ms after its v13 decision.

Our request body at 116.933 answered the normal at 116.008. The gateway keyed
V27 at 117.859, 0.926 s after it; the provisional read landed 0.6 ms past the
decision for 118.183 and the confirmed read at 118.166. Nothing took the turn:
the gateway repeated V27 on our raster 35 times, to 160.36, and fell silent:
it was waiting for that v13.

Before it, from 76.011, the gateway offered the turn (c2 0x42, then c3 0x43)
for 40 s. We acked its copies and asked about every 5 s; a request now goes
out in every slot from the first offer read."""

import pytest

from hfmodem.shrike.p4receiver import Emission, Kind, P4Receiver, Role
from hfmodem.shrike.p4turn import ANSWER_S, LONG_ANSWER_S, State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack, word

OFFER = round(116.008 * FS)
GRANT = round(.926 * FS)
CYCLE = round(1.25 * FS)
CONFIRMED = .307
FLOWN = (.2606, .2620, .2350, .2320)
PROPOSAL = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\rFC EM 9ZJXOBCDRSUG 625 463 0\rF> 40\r'


def flight(reads):
    m, link = machine(role='irs', data='long', breakin='stock',
                      answer_offset=ANSWER_S, long_answer_offset=LONG_ANSWER_S)
    m.managed_application = True
    link.on_host_data(PROPOSAL)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    request = propose_ack(m, ack_frame(OFFER, b'', 0x43))
    assert (request.status, request.stream_sample - OFFER) == (0x40, round(ANSWER_S * FS))
    assert m.can_key(request)
    m.keyed()
    rx.note_emission(Emission(request.kind, Role.ISS, request.stream_sample, .798,
                              packet_reply=True))
    keyed = []
    for copy, provisional in enumerate(reads):
        onset = request.stream_sample + GRANT + copy * CYCLE
        target = request.stream_sample if copy == 0 else None
        for obs, read in ((word('V27', onset, partial=True, responds_to=target), provisional),
                          (word('V27', onset, extent=.243, responds_to=target), CONFIRMED)):
            now = onset + round(read * FS)
            m.observe(rx.register(obs.observation), now=now)
            m.decide(now)
        for now in range(onset + round(CONFIRMED * FS), onset + CYCLE, FS // 200):
            proposal = m.decide(now)
            if proposal is None:
                m.silence(now)
                proposal = m.decide(now)
            if proposal is None or now < proposal.stream_sample - m.lead:
                continue
            if proposal.stream_sample < now or not m.can_key(proposal):
                m.refused('deadline', now=now)
                continue
            sent = m.keyed()
            rx.note_emission(Emission(sent.kind, Role.ISS, sent.stream_sample, .76))
            keyed.append(((sent.stream_sample - request.stream_sample) / FS, sent.value))
    return m, keyed


def test_a_grant_read_in_time_draws_v13_in_the_next_cycle():
    m, keyed = flight((.2400,) + FLOWN[1:])
    assert m.state == State.ISS_LADDER
    assert keyed[0] == (1.25, 13)


def test_a_grant_read_after_its_v13_decision_owes_v13_in_the_next_slot():
    m, keyed = flight(FLOWN)
    assert m.state == State.ISS_LADDER
    assert [e['event'] for e in m.link_events].count('turn') == 1
    assert keyed[0] == (2.5, 13)
    assert all(value == 13 for _, value in keyed)


def requests(read, data=b'FC EM 1ABCDEFGHIJK 120 90 0\rF> 3A\rFC EM '):
    """A's offer sequence with our requests every slot: c1 data at 62.261 and
    its copies to 74.761, a full field, so words answer it, the c2 0x42 offer
    at 76.011, then its copies heard
    but unread under our bodies until the gateway's V27 0.926 s after the
    request at 116.936."""
    m, link = machine(role='irs', data='long', breakin='stock',
                      answer_offset=ANSWER_S, long_answer_offset=LONG_ANSWER_S)
    m.managed_application = True
    link.on_host_data(PROPOSAL)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    keyed = []

    def key(proposal):
        assert m.can_key(proposal)
        sent = m.keyed()
        rx.note_emission(Emission(sent.kind, Role.ISS if sent.kind == Kind.BODY else Role.IRS,
                                  sent.stream_sample, .798 if sent.kind == Kind.BODY else .243,
                                  packet_reply=sent.kind == Kind.BODY))
        keyed.append((round(sent.stream_sample / FS, 3), sent.kind, sent.word, sent.status))
        return sent

    for at in [62.261 + 1.25 * k for k in range(11)] + [76.011]:
        offer = at == 76.011
        key(propose_ack(m, ack_frame(round(at * FS), b'' if offer else data, 0x42 if offer else 0x01)))
    due = round(76.936 * FS)
    while due < round(116.936 * FS):
        due += CYCLE
        m.heard = lambda copy=due - round(.925 * FS): (copy, CYCLE)
        if m.decide(due - m.lead) is None:
            m.silence(due - m.lead, answer_due=due)
        key(m.decide(due - m.lead))
    request = m.last.stream_sample
    onset = request + GRANT
    for obs, at in ((word('V27', onset, partial=True, responds_to=request), read),
                    (word('V27', onset, extent=.243, responds_to=request), CONFIRMED)):
        m.observe(rx.register(obs.observation), now=onset + round(at * FS))
        m.decide(onset + round(at * FS))
    for now in range(onset + round(CONFIRMED * FS), request + 3 * CYCLE, FS // 200):
        proposal = m.decide(now)
        if proposal is None:
            m.silence(now)
            proposal = m.decide(now)
        if proposal is not None and proposal.stream_sample - m.lead <= now and m.can_key(proposal):
            key(proposal)
    return m, keyed


def test_every_slot_from_the_first_read_offer_keys_the_request():
    m, keyed = requests(.2400)
    offered = keyed.index((76.936, Kind.BODY, None, 0x40))
    assert all(kind == Kind.WORD for _, kind, _, _ in keyed[:offered])
    requests_ = [k for k in keyed[offered:] if k[1] == Kind.BODY]
    assert [at for at, *_ in requests_] == pytest.approx(
        [76.936 + 1.25 * k for k in range(len(requests_))], abs=.002)
    assert {(kind, status) for _, kind, _, status in requests_} == {(Kind.BODY, 0x40)}
    assert requests_[-1][0] == pytest.approx(116.936, abs=.002)


@pytest.mark.parametrize('read,slot', [(.2400, 1.25), (.2606, 2.5)])
def test_the_grant_to_a_standing_request_draws_v13(read, slot):
    m, keyed = requests(read)
    assert m.state == State.ISS_LADDER
    shorts = [at for at, kind, *_ in keyed if kind == Kind.SHORT]
    assert shorts[0] == pytest.approx(116.936 + slot, abs=.002)
    assert [e['event'] for e in m.link_events].count('turn') == 1
