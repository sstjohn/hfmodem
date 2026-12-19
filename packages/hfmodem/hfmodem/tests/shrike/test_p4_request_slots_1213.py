# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Request answers and historical longs, P4 turn-table rows 7, 22, 26, 30, 35, 46."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Registered, Role
from hfmodem.shrike.p4turn import Kind, PeerPhase, Proposal, State
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word


def n(seconds):
    return round(seconds * FS)


def long_phase(m):
    m.peer_phase = PeerPhase(n(38.509833), Kind.LONG, n(3.75), m._peer_generation,
                            (Kind.LONG, n(38.509833), 3, b'greeting'))
    m._peer_cycle = 3.75


@pytest.mark.parametrize('kind,role', [(Kind.WORD, Role.IRS), (Kind.WORD, Role.ISS),
                                      (Kind.BODY, Role.ISS)])
def test_row22_request_answer_is_read_925ms_after_the_request(kind, role):
    # WS8EOC 16:15Z: bare Y27 51.885 -> V27 52.810; VE3KPG
    # 16:09Z: Y27 59.389 -> V27 60.314. A close's bare request is IRS.
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.clock = Clock(Expect.PACKET, n(50.960), .330, 3.75, 0.)
    rx.note_emission(Emission(kind, role, n(51.885), .244 if kind == Kind.WORD else .796,
                              word='Y27' if kind == Kind.WORD else None,
                              packet_reply=kind == Kind.BODY))
    assert rx.clock.expects == Expect.WORD
    assert rx.clock.next_due == n(51.885) + n(.925)
    assert rx.clock.cycle_s == 1.25
    grant = rx.register(word('V27', n(52.810), extent=.244).observation)
    assert grant.responds_to == n(51.885)


def test_row26_stock_bare_request_accepts_its_v27_grant_and_keys_v13():
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425)
    queue.on_host_data(b'proposal')
    long_phase(m)
    m._next = Proposal(Kind.WORD, n(53.184833), word='Y27', state=State.IRS_BREAKIN)
    request = m.keyed()
    grant = word('V27', request.stream_sample + n(.925), extent=.244,
                 responds_to=request.stream_sample)
    assert m._breakin_granted(grant)
    m.observe(grant, now=grant.observation.stream_sample + n(.244))
    due = grant.observation.stream_sample + n(.325)
    chosen = m.decide(due - m.lead)
    assert (chosen.kind, chosen.value, chosen.header, chosen.stream_sample) == (
        Kind.SHORT, 13, 'A', due)
    assert m.peer_phase is None and m.peer_watch is None
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('bad', ['early', 'weak', 'unexpected', 'body', 'carrier'])
def test_row26_only_a_bare_grant_on_the_request_answer_slot_can_grant(bad):
    m, _ = machine(role='irs', data='long', breakin='stock')
    long_phase(m)
    m._next = Proposal(Kind.WORD, n(53.184833), word='Y27', state=State.IRS_BREAKIN)
    request = m.keyed()
    grant = word('V27', request.stream_sample + n(.325 if bad == 'early' else .925),
                 extent=.8 if bad == 'body' else .244, responds_to=request.stream_sample)
    fields = {'weak': True} if bad == 'weak' else {'unexpected': True} if bad == 'unexpected' else {}
    if bad == 'carrier':
        peer = packet(n(38.509833), Kind.LONG).observation
        m.events.append(replace(grant, observation=peer))
        fields['cfo_hz'] = 113.
    grant = replace(grant, observation=replace(grant.observation, **fields))
    assert not m._breakin_granted(grant)


@pytest.mark.parametrize('peer,key', [(57.859687, 61.284687), (61.609521, 65.034521),
                                     (65.359542, 68.784542)])
def test_rule1_row46_a_decoded_word_retires_the_contradicted_long_prediction(peer, key):
    # WS8EOC 18:21Z: the flown guard placed these keys inside predictions
    # of the 38.510 long, although the latest decoded emissions were V27.
    m, _ = machine(role='irs', breakin='stock')
    long_phase(m)
    proposal = Proposal(Kind.WORD, n(key), word='V27', state=State.IRS_ANSWER)
    assert not m.peer_span_fits(proposal, 11619, n(.100))
    m.events.append(word('V27', n(peer), extent=.244))
    assert m.peer_span_fits(proposal, 11619, n(.100))
    assert not m.peer_span_fits(replace(proposal, stream_sample=n(peer + .100)), 11619, n(.100))
    # A newer acquired packet still blocks a collision, even before its CRC.
    assert not m.peer_span_fits(proposal, 11619, n(.100),
                                packet_raster=(n(key - .100), n(3.75), True))
    heard = m.events[-1]
    m.events.append(replace(heard, outcome=Registered.EXPIRED, replaced=heard.observation))
    assert not m.peer_span_fits(proposal, 11619, n(.100))


def test_row30_requests_continue_after_four_while_the_peer_repeats():
    # Policy: unlimited requests extends row 30's mon 4128.498/4129.747
    # pair; WS8EOC 16:15Z answers beyond four, without proving infinity.
    m, queue = machine(role='irs', data='chirp', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425)
    queue.on_host_data(b'proposal')
    long_phase(m)
    m._break_in(n(41.934833))
    for k in range(10):
        expected = n(41.934833) + k * n(3.75)
        assert m._next is not None
        assert (m._next.kind, m._next.word, m._next.stream_sample) == (Kind.WORD, 'Y27', expected)
        assert m.peer_span_fits(m._next, n(.244), n(.100))
        m.keyed()
        m.peer_emitted(expected + n(.325))
        m._repeat(expected + n(3.75) - m.lead)
        assert m.state == State.IRS_BREAKIN and m.close_context is None
    assert m.peer_watch.attempts == 10
    assert m.retry_budget()[1] == float('inf')


def test_row22_a_checked_request_reply_also_retires_the_long_prediction():
    m, _ = machine(role='irs', breakin='stock')
    long_phase(m)
    request = Proposal(Kind.WORD, n(56.934833), word='Y27', state=State.IRS_BREAKIN)
    m._emissions[request.stream_sample] = request
    reply = replace(body(request.stream_sample + n(.925), b'', 0x40),
                    responds_to=request.stream_sample)
    m.events.append(reply)
    proposal = Proposal(Kind.BODY, reply.observation.stream_sample + n(.925),
                        status=0, state=State.ISS_DATA_ACK)
    assert m.peer_span_fits(proposal, n(.796), n(.100))
    assert not m.peer_span_fits(replace(proposal, stream_sample=reply.observation.stream_sample),
                                n(.796), n(.100))


@pytest.mark.parametrize('answered', [False, True])
def test_row07_row35_a_late_valid_long_updates_source_once_and_the_next_answer(answered):
    m, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425)
    delivered = []
    m.adapter.host = SimpleNamespace(deliver=delivered.append)
    m.sf8_eligible = queue.p4_sf8_eligible = lambda obs: False
    rx = P4Receiver(FS, admitted=True, breakin=True)
    obs = replace(packet(n(49.759833), Kind.LONG, 3,
                         b'CMS via WS8EOC >\r'.ljust(40, b'\x1e')).observation,
                  late_decode=True)
    if answered:
        old = replace(obs, frame=None, provisional=True, late_decode=False)
        m.observe(rx.register(old), now=n(53.1))
        rx._answered[obs.stream_sample] = n(53.184833)
    reg = queue.on_rx_p4(rx.register(obs))
    assert reg.observation.frame == obs.frame
    m.observe(reg, now=n(56.9))
    assert delivered == [b'CMS via WS8EOC >\r']
    assert m.peer_phase.onset == obs.stream_sample
    m.observe(rx.register(obs), now=n(56.91))
    repeat = replace(obs, stream_sample=obs.stream_sample + n(3.75))
    m.observe(queue.on_rx_p4(rx.register(repeat)), now=n(56.92))
    assert delivered == [b'CMS via WS8EOC >\r']
    due = m.breakin_due(n(56.92))
    m.silence(due - m.lead, answer_due=due)
    chosen = m.decide(due - m.lead)
    assert chosen is not None and chosen.stream_sample == due
    assert chosen.stream_sample > obs.stream_sample + n(3.425)
    assert m.sf8_source(chosen) is None


def test_late_long_registration_preserves_the_current_receive_clock():
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.clock = Clock(Expect.WORD, n(57.859687), .925, 1.25, 0.)
    before = replace(rx.clock)
    obs = replace(packet(n(49.759833), Kind.LONG).observation, late_decode=True)
    records = []
    rx._emit(obs, records)
    assert records[0].observation.frame == obs.frame
    assert rx.clock == before
    rx._emit(obs, records)
    assert len(records) == 1
