# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input, require_one_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_client_turn_1125 import at, client, hear_body, answer
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import CAPTURES, replay
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
from hfmodem.tests.shrike.test_p4turn import machine


def test_ve3kpg_retake_replay_stops_before_the_colliding_repeat():
    capture = CAPTURES['ve3kpg-retake']
    log_path = require_one_input(OPERATOR_DATA / 'working' / capture, 'pactor*.log')
    lines = [line.split(': ', 2)[2] for line in require_input(log_path).read_text().splitlines()
             if line.startswith(('mail: we said: ', 'mail: we queued: '))]
    assert lines
    probe = replay('ve3kpg-retake', 48.82,
                   queued=(42.0, ('\r'.join(lines) + '\r').encode('ascii')))
    keys = tapes.keyed(probe, 45.5)
    request, data, rung = keys
    assert (request['kind'], request['status'], request['state']) == (
        Kind.BODY, 0x40, State.IRS_BREAKIN)
    assert abs(request['at'] - at(45.665)) < at(.02)
    assert (data['kind'], data['state']) == (Kind.BODY, State.ISS_DATA_ACK)
    assert bytes.fromhex(data['payload']).startswith(b';FW')
    assert abs(data['at'] - at(47.541)) < at(.02)
    # The unanswered first body gives way to v13/A in the next slot (o0802
    # 1716.160-1717.410), a short that ends before the gateway's raster;
    # the body is not keyed into it again.
    assert (rung['kind'], rung['value'], rung['header']) == (Kind.SHORT, 13, 'A')
    assert abs(rung['at'] - at(48.791)) < at(.02)


def retake_client():
    m, a, rx = client(data='long')
    greeting = at(42.265)
    hear_body(m, rx, greeting, b'greeting\r', 0x40)
    answer(m, rx, greeting)
    normal = greeting + at(1.25)
    peer = packet(normal, Kind.NORMAL, 1, b'prompt\r'.ljust(128, b'\x1e')).observation
    m.observe(rx.register(peer), now=normal + at(.805))
    answer(m, rx, normal)
    greeting_epoch = m._receive_epoch
    assert greeting_epoch > 0 and m._receive_active
    grant = at(46.615)
    m._body(at(45.665), 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    rx.note_emission(Emission(Kind.BODY, Role.ISS, request.stream_sample, .796,
                              packet_reply=True))
    hear_body(m, rx, grant, b'', 0x40)
    first = answer(m, rx, grant)
    assert first.stream_sample == grant + at(.926)
    assert m.state == State.ISS_DATA_ACK
    assert m._receive_epoch == greeting_epoch and not m._receive_active
    due = m.gateway_packet_due(first.stream_sample + at(1.25), at(.796))
    assert due == grant + at(2.5)
    assert m.data_kind == Kind.LONG and m._gateway_raster is not None
    m.listen_for_gateway(due)
    assert m.decide(first.stream_sample + at(1.25) - m.lead) is None
    return m, a, rx, due, greeting_epoch


@pytest.mark.parametrize('kind,status,payload', [
    (Kind.BODY, 0x40, b''),
    (Kind.BODY, 0x40, b'gateway\r'),
    (Kind.NORMAL, 0, b'gateway\r'),
    (Kind.LONG, 0x40, b'gateway\r'),
])
def test_gateway_packet_on_its_raster_retakes_turn_without_delivering_our_data(
        kind, status, payload):
    m, a, rx, onset, greeting_epoch = retake_client()
    queued = bytes(a._buffer_raw)
    delivered = []
    m.adapter.host = SimpleNamespace(deliver=delivered.append,
                                     supervisor=lambda *_: None)
    if kind == Kind.BODY:
        registered = hear_body(m, rx, onset, payload, status)
    else:
        width = 128 if kind == Kind.NORMAL else 40
        peer = packet(onset, kind, status, payload.ljust(width, b'\x1e')).observation
        registered = rx.register(peer)
        m.observe(registered, now=onset + round(m.t[kind] * m.fs) - m.lead)
    assert registered.observation.frame is not None
    assert m.pending[onset]['accepted']
    if payload:
        assert m.adapter.result.delivery == payload
        assert delivered == [payload]
    else:
        assert not delivered
    response = m.decide(onset + round(m.t[kind] * m.fs) - m.lead)
    assert m.state == State.IRS_ANSWER
    assert response is not None and (response.kind, response.state) == (
        Kind.WORD, State.IRS_ANSWER)
    assert response.word == (m.pending[onset]['answer'].word if payload else 'V27')
    assert response.stream_sample == onset + round(m.t[kind] * m.fs)
    assert response.stream_sample + at(.245) < onset + at(1.25 if kind != Kind.LONG else 3.75)
    assert m._receive_epoch > greeting_epoch and m._receive_active
    assert a.tx_acked_bytes == 0
    assert m.outbox.queued and not m.outbox.inflight
    assert bytes(a._buffer_raw) == queued


def test_after_an_idle_body_retake_the_next_gateway_fill_draws_the_request():
    m, _, rx, onset, _ = retake_client()
    hear_body(m, rx, onset, b'', 0x40)
    first = answer(m, rx, onset)
    assert (first.kind, first.word) == (Kind.WORD, 'V27')
    following = onset + at(1.25)
    peer = packet(following, Kind.NORMAL, 0, b'\x1e' * 128).observation
    m.observe(rx.register(peer), now=following + at(.805))
    response = m.decide(following + at(.926) - m.lead)
    # Gateways granted requests keyed to fill without the offer bit
    # (WS8EOC 09-29 23:27Z, 11-28; K4MSU 12-12 02:35Z; WS8EOC 12-12 04:48Z).
    assert (response.kind, response.status, response.state) == (
        Kind.BODY, 0x40, State.IRS_BREAKIN)
    assert response.stream_sample == following + at(.926)


def test_unread_long_keeps_gateway_listen_on_the_receivers_next_slot():
    m, _, rx, onset, _ = retake_client()
    unread = replace(packet(onset, Kind.LONG, 0x40, b'gateway\r'.ljust(40, b'\x1e')).observation,
                     frame=None)
    m.observe(rx.register(unread), now=onset + at(3.30))
    following = onset + at(3.75)
    m.gateway_listen_finished(following)
    assert m._gateway_listen == following
    peer = packet(following, Kind.LONG, 0x40, b'gateway\r'.ljust(40, b'\x1e')).observation
    m.observe(rx.register(peer), now=following + at(3.30))
    assert m.pending[following]['accepted']
    response = m.decide(following + round(m.t[Kind.LONG] * m.fs) - m.lead)
    assert response is not None and response.state == State.IRS_ANSWER


@pytest.mark.parametrize('kind', [Kind.BODY, Kind.CHIRP, Kind.LONG])
def test_two_unread_gateway_slots_release_listen(kind):
    m, _, rx, onset, _ = retake_client()
    width = {Kind.BODY: 31, Kind.CHIRP: 22, Kind.LONG: 40}[kind]
    cycle = at(1.25 if kind == Kind.BODY else 3.75)
    for index, slot in enumerate((onset, onset + cycle)):
        unread = replace(packet(slot, kind, 0x40, b'\x1e' * width).observation,
                         frame=None)
        m.observe(rx.register(unread), now=slot + at(.8 if kind == Kind.BODY else 3.3))
        m.gateway_listen_finished(slot + cycle)
        if index == 0:
            assert m._gateway_listen == slot + cycle
    assert m._gateway_listen is None
    m.decide(onset + 2 * cycle)
    m.silence(onset + 2 * cycle)
    assert m.decide(onset + 2 * cycle) is not None


def test_provisional_chirp_completion_is_accepted_in_retake_epoch():
    m, a, rx, onset, _ = retake_client()
    delivered = []
    m.adapter.host = SimpleNamespace(deliver=delivered.append,
                                     supervisor=lambda *_: None)
    full = packet(onset, Kind.CHIRP, 0x40, b'gateway\r'.ljust(22, b'\x1e')).observation
    head = replace(full, frame=None, provisional=True)
    m.observe(rx.register(head), now=onset + at(.3))
    m.observe(rx.register(full), now=onset + at(3.30))
    assert m.pending[onset]['accepted']
    assert delivered == [b'gateway\r']
    response = m.decide(onset + round(m.t[Kind.CHIRP] * m.fs) - m.lead)
    assert (response.kind, response.word, response.state) == (
        Kind.WORD, 'X27', State.IRS_ANSWER)
    assert a.tx_acked_bytes == 0


def test_gateway_disconnect_retake_enters_peer_close():
    m, _, rx, onset, _ = retake_client()
    hear_body(m, rx, onset, b'', 0x20)
    response = answer(m, rx, onset)
    assert (response.kind, response.word, response.state) == (
        Kind.WORD, 'X27', State.IRS_CLOSE)
    m.silence(onset + at(2.5))
    assert (m.state, m.reason) == (State.DOWN, 'peer closed')


def test_peer_energy_prevents_close_silence():
    m, _ = machine(app_done=True)
    m._data(0)
    m.keyed()
    for _ in range(3):
        m.silence(at(1))
        m.keyed()
    m.silence(at(1), peer_present=True)
    assert m.state != State.DOWN
    assert m.reason != 'close silence'
