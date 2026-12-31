# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-19 05:03Z: the proposal was queued from 49.4 s and never
aired. Granted the turn at 50.366, we laddered v13, v60; the gateway asked
again (52.866) and we granted it, as rows 25/44 do. Its turn carried no
source (v45, v44, v11, v10, then 0x40 fill offers), so the wait on that
handover never ended. Our requests to its offers were empty, as row 43
allows, but a counter whose body was unread drew the empty request again,
and each decoded counter (65.916, 70.266, ...) drew the handover's X27 or
V27 instead of the data body. The operator QRT'd at 131 s.

Row 28: a counter, its body read or not, is answered with the bytes that
wait (k0003 1460.011 -> 1460.937; 1534.261 -> 1535.188 `FQ\r`)."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, body, machine, word

PROPOSAL = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 92612414\r; VE3KPG DE W9SSJ (EN63BC)\r'
            b'FC EM KCVI4F1CDUP1 11608 4194 0\rF> 01\r')
BANNER = bytes.fromhex('50472028464e30345645290d5b574c324b2d352e302d4232465749484a4d24'
                       '5d0d3b50513a2037323133383335350d434d5320766961205645334b5047203e0d')
W, B, S = Kind.WORD, Kind.BODY, Kind.SHORT


def n(seconds):
    return round(seconds*FS)


def long(at, data, status):
    frame = p4frame.decode_field(p4frame.encode_field(
        data.ljust(69, b'\x1e'), p4frame.Status.from_byte(status)), data_bytes=69)
    return RegisteredObservation(Observation(Kind.LONG, FS, 0, at, at, 3.28, 0, .9, frame=frame),
                                 Registered.NEW)


def short(at, value):
    obs = replace(body(at).observation, kind=S, frame=None, value=value, header='A')
    return RegisteredObservation(obs, Registered.NEW)


class Flight:
    def __init__(self):
        self.turn, self.queue = machine(
            role='irs', data='long', long_level=3, normal_long=True, breakin='stock',
            answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079,
            managed_application=True, hold_cycles=16, spug='queued', iss_u27='repeat',
            v53_hold=24, train_policy='repeat')
        self.turn._open_receive_epoch(n(45))

    def rx(self, reg, now):
        self.turn.observe(reg, now=n(now))

    def choose(self, at):
        p = self.turn.decide(n(at) - self.turn.lead)
        return p if p is not None else self.turn.held_answer(n(at))

    def key(self, at, kind, flown=None):
        """Key what the flight keyed, which the machine must also choose."""
        p = self.choose(at)
        assert (p.kind, p.word if kind == W else None) == (kind, flown), (at, p)
        if kind == B:
            assert (p.status, p.payload) == (0x40, b''), (at, p)
        self.turn._next = replace(p, stream_sample=n(at))
        self.turn.keyed()

    def counter(self, at, status, *, read):
        """The gateway's Y27 + body in our request's answer slot."""
        request = self.turn.last.stream_sample
        self.rx(word('Y27', n(at), responds_to=request, extent=.8), at+.25)
        frame = body(n(at), data=b'', status=status).observation
        reg = RegisteredObservation(frame, Registered.ENRICHED, responds_to=request)
        if read:
            self.rx(reg, at+.85)
        return reg

    def to_first_request(self):
        """46.016-60.367 as flown; returns at the 61.292 request slot."""
        t = self.turn
        self.rx(long(n(46.016), BANNER, 0x03), 49.3)
        self.queue.on_host_data(PROPOSAL)
        self.key(49.441, W, 'Y27')
        self.rx(word('V27', n(50.366), responds_to=n(49.441)), 50.6)
        self.key(50.691, S)
        self.rx(word('X27', n(51.616), responds_to=n(50.691)), 51.85)
        self.key(51.941, S)
        assert [p.value for p in t._emissions.values() if p.kind == S][-2:] == [13, 60]
        self.counter(52.866, 0x00, read=False)
        self.key(53.791, W, 'V27')
        assert t.state == State.IRS_ANSWER and t._awaiting_peer_turn
        for at, value, flown in ((54.116, 45, 'X27'), (55.366, 44, 'T27'),
                                 (56.616, 11, 'X27'), (57.866, 10, 'T27')):
            self.rx(short(n(at), value), at+.8)
            self.key(at+.925, W, flown)
        late = ack_frame(n(59.117), b'', 0x40, header='A')
        self.key(60.042, W, 'T27')
        self.rx(late, 60.1)
        self.rx(ack_frame(n(60.367), b'', 0x40, header='B'), 61.2)


def test_the_offer_draws_the_flown_request():
    # Row 43: the offer is answered with the request, as flown.
    flight = Flight()
    flight.to_first_request()
    flight.key(61.292, B)


def test_an_unread_counter_draws_the_proposal_not_the_request_again():
    # 62.216: the counter's head was read and its body was not; the flight
    # keyed the empty request again at 63.141.
    flight = Flight()
    flight.to_first_request()
    flight.key(61.292, B)
    late = flight.counter(62.216, 0x00, read=False)
    reply = flight.choose(63.141)
    assert (reply.kind, reply.state, reply.status, reply.payload, reply.purpose) == (
        B, State.IRS_BREAKIN, 0x00, PROPOSAL[:31], 'counter-body')
    flight.turn._next = reply
    flight.turn.keyed()
    flight.rx(late, 63.2)
    assert flight.queue.tx_acked_bytes == 0


def test_a_counter_after_the_granted_idle_turn_draws_the_proposal():
    # 65.916 drew X27 and 70.266 V27: the handover granted at 53.791 still
    # owned the reply. The counter owes the waiting bytes, and a taking word
    # sends the rest.
    flight = Flight()
    flight.to_first_request()
    flight.key(61.292, B)
    assert not flight.turn._awaiting_peer_turn
    flight.counter(62.216, 0x00, read=True)
    reply = flight.choose(63.141)
    assert (reply.kind, reply.state, reply.payload, reply.purpose) == (
        B, State.IRS_BREAKIN, PROPOSAL[:31], 'counter-body')
    flight.turn._next = reply
    flight.turn.keyed()
    flight.rx(word('X27', n(64.066), responds_to=n(63.141), extent=.24), 64.3)
    sent = flight.choose(64.391)
    assert sent.state in (State.ISS_DATA, State.ISS_DATA_ACK)
    assert sent.payload == PROPOSAL[31:31+len(sent.payload)]
    assert flight.queue.tx_acked_bytes == 31


def empty_request():
    flight = Flight()
    flight.rx(ack_frame(n(173.422), b'', 0x41, header='B'), 174.25)
    flight.key(174.347, B)
    return flight


def test_k4msu_empty_request_grants_the_counter_head_without_taking_source():
    for checked in (False, True):
        flight = empty_request()
        turn = flight.turn
        flight.counter(175.270, 0, read=checked)
        p = flight.choose(176.195)
        assert turn.can_key(p)
        assert (p.kind, p.word, p.stream_sample) == (W, 'V27', n(176.195))
        assert p.current_slot_accepted is checked
        if not checked:
            assert p.ack_identity is p.accepted_target is None
            assert p.purpose == 'peer-grant'
        turn.keyed()
        assert turn.peer_watch is None and not turn._invited()
        assert flight.queue.tx_acked_bytes == 0
        flight.rx(ack_frame(n(176.520), b'', 0x41, header='B'), 177.35)
        flight.key(177.445, B)


@pytest.mark.parametrize('held', [True, False])
def test_k4msu_empty_request_needs_a_confirmed_associated_counter(held):
    # VE3KPG-40 12-18 99.063 was measured as a bare 260 ms word.
    for partial, associated, extent in ((True, True, None), (False, False, None),
                                        (False, True, .260)):
        flight = empty_request()
        turn = flight.turn
        flight.rx(word('Y27', n(175.270), partial=partial, extent=extent,
                       responds_to=turn.last.stream_sample if associated else None), 175.51)
        p = turn.held_answer(n(176.195)) if held else flight.choose(176.195)
        assert p is None or p.word != 'V27'
        assert flight.queue.tx_acked_bytes == 0


def test_k4msu_grant_keeps_the_peer_clock_and_word_through_unread_slots():
    flight = empty_request()
    turn = flight.turn
    flight.counter(175.270, 0, read=False)
    flight.key(176.195, W, 'V27')
    grant = turn.last
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.note_emission(Emission(W, Role.IRS, grant.stream_sample, .244,
                              current_slot_accepted=False, word=grant.word),
                     peer_request=grant.current_slot)
    assert (rx.clock.expects, rx.clock.next_due) == (Expect.PACKET, n(176.520))
    for i in range(1, 36):
        due = grant.stream_sample+i*n(1.25)
        turn.silence(due-turn.lead, answer_due=due)
        p = turn.decide(due-turn.lead)
        assert (p.stream_sample, p.word, p.ack_identity) == (due, 'V27', None)
        turn.keyed()
    assert flight.queue.tx_acked_bytes == 0


def test_a_late_counter_field_after_the_grant_delivers_once():
    flight = empty_request()
    turn = flight.turn
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    head = n(175.270)
    request = turn.last.stream_sample
    flight.rx(word('Y27', head, responds_to=request), 175.52)
    grant = turn.held_answer(n(176.195))
    assert (grant.word, grant.current_slot, grant.current_slot_accepted) == ('V27', head, False)
    assert grant.ack_identity is grant.accepted_target is None
    turn.keyed()
    assert delivered == []
    field = body(head, data=b'FS Y\r', status=0).observation
    late = RegisteredObservation(field, Registered.ENRICHED, responds_to=request)
    flight.rx(late, 176.21)
    flight.rx(replace(late, outcome=Registered.DUPLICATE), 176.22)
    assert delivered == [b'FS Y\r']
    assert flight.queue.tx_acked_bytes == 0
