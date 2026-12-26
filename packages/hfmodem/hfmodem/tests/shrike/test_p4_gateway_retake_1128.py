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
from hfmodem.tests.shrike.test_p4_client_turn_1125 import SID, at, client, hear_body, answer
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import CAPTURES, replay
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
from hfmodem.tests.shrike.test_p4turn import machine, word


def test_ve3kpg_retake_replay_repeats_the_request_not_the_body():
    capture = CAPTURES['ve3kpg-retake']
    log_path = require_one_input(OPERATOR_DATA / 'working' / capture, 'pactor*.log')
    lines = [line.split(': ', 2)[2] for line in require_input(log_path).read_text().splitlines()
             if line.startswith(('mail: we said: ', 'mail: we queued: '))]
    assert lines
    probe = replay('ve3kpg-retake', 48.82,
                   queued=(42.0, ('\r'.join(lines) + '\r').encode('ascii')))
    keys = tapes.keyed(probe, 45.5)
    request, data, repeat = keys
    assert (request['kind'], request['status'], request['state']) == (
        Kind.BODY, 0x40, State.IRS_BREAKIN)
    assert abs(request['at'] - at(45.665)) < at(.02)
    # Rows 28/43: VE3KPG's 46.615 body is a counter, and no taking word
    # answers our body, so it stays a request.
    assert (data['kind'], data['state'], data['purpose']) == (
        Kind.BODY, State.IRS_BREAKIN, 'counter-body')
    assert bytes.fromhex(data['payload']).startswith(b';FW')
    assert abs(data['at'] - at(47.541)) < at(.02)
    # Rows 28/30: K4MSU-80 12-12 77.859 -> 78.784 -> 80.034; the
    # unanswered counter body repeats the request without its bytes.
    assert (repeat['kind'], repeat['status'], repeat['payload'], repeat['state'],
            repeat['purpose']) == (Kind.BODY, 0x40, '', State.IRS_BREAKIN, 'counter-request')
    assert abs(repeat['at'] - at(48.791)) < at(.02)
    assert not [e for e in probe.link_events if e['event'] == 'turn']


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
    assert (first.kind, first.state, first.purpose, first.payload, first.stream_sample) == (
        Kind.BODY, State.IRS_BREAKIN, 'counter-body', SID[:31], grant + at(.926))
    assert m.state == State.IRS_BREAKIN
    # Rows 22/28: requesting never ended the IRS receive turn.
    assert m._receive_epoch == greeting_epoch and m._receive_active
    m.silence(first.stream_sample + at(.926))
    repeat = m.decide(first.stream_sample + at(1.25) - m.lead)
    assert (repeat.kind, repeat.status, repeat.payload, repeat.state, repeat.purpose,
            repeat.stream_sample) == (Kind.BODY, 0x40, b'', State.IRS_BREAKIN, 'counter-request',
                                      first.stream_sample + at(1.25))
    m.keyed(repeat.stream_sample)
    rx.note_emission(Emission(Kind.BODY, Role.ISS, repeat.stream_sample, .796, packet_reply=True))
    assert not [e for e in m.link_events if e['event'] == 'turn']
    # VE3KPG 15:57Z kept its frames on the counter's raster: 49.115.
    return m, a, rx, grant + at(2.5), greeting_epoch


def gateway_host(m):
    delivered = []
    m.adapter.host = SimpleNamespace(deliver=delivered.append,
                                     supervisor=lambda *_: None)
    return delivered


@pytest.mark.parametrize('kind,status', [(Kind.NORMAL, 0), (Kind.LONG, 0x40)])
def test_gateway_packet_on_its_raster_retakes_turn_without_delivering_our_data(kind, status):
    m, a, rx, onset, greeting_epoch = retake_client()
    queued = bytes(a._buffer_raw)
    delivered = gateway_host(m)
    width = 128 if kind == Kind.NORMAL else 40
    peer = packet(onset, kind, status, b'gateway\r'.ljust(width, b'\x1e')).observation
    registered = rx.register(peer)
    m.observe(registered, now=onset + round(m.t[kind] * m.fs) - m.lead)
    assert registered.observation.frame is not None
    assert m.pending[onset]['accepted']
    assert m.adapter.result.delivery == b'gateway\r'
    assert delivered == [b'gateway\r']
    response = m.decide(onset + round(m.t[kind] * m.fs) - m.lead)
    # Rule 1 / K4MSU-40 12-17 14:27Z: the peer's data forms remain its
    # sending turn beside our request.
    assert m.state == State.IRS_ANSWER
    assert response is not None and (response.kind, response.state) == (
        Kind.WORD, State.IRS_ANSWER)
    assert response.word == m.pending[onset]['answer'].word == 'V27'
    assert response.stream_sample == onset + round(m.t[kind] * m.fs)
    assert response.stream_sample + at(.245) < onset + at(1.25 if kind != Kind.LONG else 3.75)
    assert m._receive_epoch == greeting_epoch and m._receive_active
    assert a.tx_acked_bytes == 0
    assert m.outbox.queued and not m.outbox.inflight
    assert bytes(a._buffer_raw) == queued


def test_gateway_idle_body_on_its_raster_counters_for_the_same_bytes():
    m, a, rx, onset, greeting_epoch = retake_client()
    queued = bytes(a._buffer_raw)
    delivered = gateway_host(m)
    assert hear_body(m, rx, onset, b'', 0x40).observation.frame is not None
    assert m.pending[onset]['accepted'] and not delivered
    # Rows 28/30: a fresh counter permits these same unacknowledged
    # bytes as a request; only a taking word grants them.
    response = answer(m, rx, onset)
    assert (response.kind, response.status, response.payload, response.state, response.purpose) == (
        Kind.BODY, 0, SID[:31], State.IRS_BREAKIN, 'counter-body')
    assert response.stream_sample == onset + at(.926)
    assert m._receive_epoch == greeting_epoch and m._receive_active
    assert a.tx_acked_bytes == 0
    assert bytes(a._buffer_raw) == queued


def test_gateway_data_body_on_its_raster_is_delivered_beside_our_request():
    m, a, rx, onset, greeting_epoch = retake_client()
    queued = bytes(a._buffer_raw)
    delivered = gateway_host(m)
    assert hear_body(m, rx, onset, b'gateway\r', 0x40).observation.frame is not None
    assert m.pending[onset]['accepted']
    assert m.adapter.result.delivery == b'gateway\r'
    assert delivered == [b'gateway\r']
    response = answer(m, rx, onset)
    assert (response.kind, response.word, response.state, response.stream_sample) == (
        Kind.WORD, 'V27', State.IRS_ANSWER, onset + at(.926))
    assert m.state == State.IRS_ANSWER
    assert m._receive_epoch == greeting_epoch and m._receive_active
    assert a.tx_acked_bytes == 0
    assert m.outbox.inflight == SID[:31]
    assert bytes(a._buffer_raw) == queued


def test_after_a_gateway_retake_the_next_gateway_fill_draws_the_request():
    m, _, rx, onset, _ = retake_client()
    peer = packet(onset, Kind.NORMAL, 0, b'gateway\r'.ljust(128, b'\x1e')).observation
    m.observe(rx.register(peer), now=onset + at(.805))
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


def test_unread_long_leaves_the_receivers_next_slot_to_the_gateway():
    m, _, rx, onset, _ = retake_client()
    unread = replace(packet(onset, Kind.LONG, 0x40, b'gateway\r'.ljust(40, b'\x1e')).observation,
                     frame=None)
    m.observe(rx.register(unread), now=onset + at(3.30))
    assert m.state == State.IRS_BREAKIN and m._next is None
    assert m.decide(onset + at(3.4) - m.lead) is None
    following = onset + at(3.75)
    peer = packet(following, Kind.LONG, 0x40, b'gateway\r'.ljust(40, b'\x1e')).observation
    m.observe(rx.register(peer), now=following + at(3.30))
    assert m.pending[following]['accepted']
    response = m.decide(following + round(m.t[Kind.LONG] * m.fs) - m.lead)
    assert response is not None and (
        response.kind, response.word, response.state, response.stream_sample) == (
        Kind.WORD, 'V27', State.IRS_ANSWER, following + at(3.4))


@pytest.mark.parametrize('kind,repeat', [
    (Kind.BODY, 52.541), (Kind.CHIRP, 57.541), (Kind.LONG, 57.541)])
def test_two_unread_gateway_slots_leave_the_request_on_the_counter_raster(kind, repeat):
    m, _, rx, onset, _ = retake_client()
    width = {Kind.BODY: 31, Kind.CHIRP: 22, Kind.LONG: 40}[kind]
    cycle = at(1.25 if kind == Kind.BODY else 3.75)
    for slot in (onset, onset + cycle):
        unread = replace(packet(slot, kind, 0x40, b'\x1e' * width).observation,
                         frame=None)
        m.observe(rx.register(unread), now=slot + at(.8 if kind == Kind.BODY else 3.3))
        assert m.state == State.IRS_BREAKIN and m._next is None
    assert m.decide(onset + 2 * cycle) is None
    m.silence(onset + 2 * cycle)
    # Rows 28/30: the ungranted requester keeps the counter's 1.25 s raster.
    request = m.decide(onset + 2 * cycle)
    assert (request.kind, request.status, request.payload, request.state, request.purpose,
            request.stream_sample) == (Kind.BODY, 0x40, b'', State.IRS_BREAKIN, 'counter-request',
                                       at(repeat))


def test_provisional_chirp_completion_is_accepted_beside_our_request():
    m, a, rx, onset, _ = retake_client()
    delivered = gateway_host(m)
    full = packet(onset, Kind.CHIRP, 0x40, b'gateway\r'.ljust(22, b'\x1e')).observation
    head = replace(full, frame=None, provisional=True)
    m.observe(rx.register(head), now=onset + at(.3))
    m.observe(rx.register(full), now=onset + at(3.30))
    assert m.pending[onset]['accepted']
    assert delivered == [b'gateway\r']
    response = m.decide(onset + round(m.t[Kind.CHIRP] * m.fs) - m.lead)
    assert (response.kind, response.word, response.state) == (
        Kind.WORD, 'V27', State.IRS_ANSWER)
    assert a.tx_acked_bytes == 0


def test_gateway_disconnect_retake_enters_peer_close():
    m, _, rx, onset, _ = retake_client()
    hear_body(m, rx, onset, b'', 0x20)
    response = answer(m, rx, onset)
    assert (response.kind, response.word, response.state) == (
        Kind.WORD, 'X27', State.IRS_CLOSE)
    first = response.stream_sample + at(1.25)
    m.silence(first)
    assert m.state == State.IRS_CLOSE
    assert m.decide(first) is None
    m.silence(first + at(1.25))
    assert m.state == State.IRS_CLOSE
    assert m.decide(first + at(1.25)) is None
    m.silence(first + at(2.5))
    assert (m.state, m.reason) == (State.DOWN, 'peer closed')


def test_peer_energy_prevents_close_silence():
    m, _ = machine(app_done=True)
    m._data(0)
    close = m.keyed()
    m.observe(word('X27', close.stream_sample+at(.925), responds_to=close.stream_sample))
    for _ in range(3):
        m.silence(at(1))
        m.keyed()
    m.silence(at(1), peer_present=True)
    assert m.state != State.DOWN
    assert m.reason != 'close silence'
