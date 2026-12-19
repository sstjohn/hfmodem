# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""IRS answers name the latest accepted target while unresolved slots stay unresolved."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import NO_DECODE_LIMIT, NO_DECODE_REASON, Emission, P4Receiver, Role
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, body, machine, word
from hfmodem.tests.shrike.p4_chirp_deadline_support import replay


def unread(kind, at=FS):
    if kind == Kind.BODY:
        obs = body(at).observation
    else:
        obs = ack_frame(at, b'data', 0, kind).observation
    return RegisteredObservation(replace(obs, frame=None), Registered.NEW)


def test_long_ack_becomes_the_request_word():
    m, _ = machine(role='irs')
    m.require_long_crc = True
    m.observe(ack_frame(FS, b'long', 0, Kind.LONG))
    due = FS + round(m.t[Kind.LONG]*FS)
    assert m.decide(due-m.lead).word == 'X27'
    m.keyed()
    assert m._last_body_ack[1] == m._register == 'X27'
    m.observe(unread(Kind.LONG, FS+round(3.75*FS)))
    request = m.decide(FS+round(3.75*FS)+round(m.t[Kind.LONG]*FS)-m.lead)
    assert (request.word, request.purpose) == ('X27', 'repeat-request')


def test_body_ack_after_opening_updates_request_word():
    m, _ = machine(role='irs')
    m.observe(body(FS, b'first'))
    assert m.decide(FS+round(m.t[Kind.BODY]*FS)-m.lead).word == 'X27'
    m.keyed()
    second = FS+round(1.25*FS)
    m.observe(body(second, b'second'))
    assert m.decide(second+round(m.t[Kind.BODY]*FS)-m.lead).word == 'V27'
    m.keyed()
    assert m._last_body_ack[1] == m._register == 'V27'
    third = second+round(1.25*FS)
    m.observe(unread(Kind.BODY, third))
    request = m.decide(third+round(m.t[Kind.BODY]*FS)-m.lead)
    assert (request.word, request.purpose) == ('V27', 'repeat-request')


def test_protocol3_body_request_repeats_keyed_word_without_changing_ack_history():
    m, _ = machine(role='irs')
    expected = 'X27'
    m.observe(body(FS, b'gateway', 0x61), now=FS+round(.810*FS))
    assert m.decide(FS+round(.920*FS)-m.lead).word == expected
    m.keyed()
    history = m._register, m.acked_counter, m._last_ack, m._last_body_ack
    assert m._last_body_ack[1] == expected
    at = FS+round(1.25*FS)
    m.observe(unread(Kind.BODY, at))
    request = m.decide(at+round(m.t[Kind.BODY]*FS)-m.lead)
    assert (request.word, request.purpose) == (expected, 'repeat-request')
    m.keyed()
    assert (m._register, m.acked_counter, m._last_ack[0], m._last_body_ack) == (history[0], history[1], history[2][0], history[3])


def test_unread_body_after_v53_requests_packet_repeat_without_control_credit():
    m, _ = machine(role='irs')
    m.observe(body(FS, b'prior'))
    assert m.decide(FS+round(.920*FS)-m.lead).word == 'X27'
    m.keyed()
    at = FS+round(1.25*FS)
    control = replace(body(at).observation, kind=Kind.SHORT, frame=None, value=53)
    m.observe(RegisteredObservation(control, Registered.NEW))
    answer = m.decide(at+round(m.t[Kind.SHORT]*FS)-m.lead)
    assert (answer.word, answer.peer_control) == ('U27', 53)
    m.keyed()
    history = m._register, m.acked_counter, m._last_ack, m._last_body_ack
    assert m._last_body_ack[1] == 'X27'

    # k0006 1598.68: U27 again over the packet its short announced, unheard.
    missed = at+round(1.25*FS)
    m.observe(unread(Kind.BODY, missed))
    request = m.decide(missed+round(m.t[Kind.BODY]*FS)-m.lead)
    assert (request.word, request.purpose) == ('U27', 'repeat-request')
    assert request.peer_control is None
    m.keyed()
    assert (m._register, m.acked_counter, m._last_ack[0], m._last_body_ack) == (history[0], history[1], history[2][0], history[3])


def test_unread_normal_keeps_breakin_state_until_decode():
    m, _ = machine(role='irs')
    m.state = State.IRS_BREAKIN
    m.observe(unread(Kind.NORMAL))
    assert m.state == State.IRS_BREAKIN
    assert m.decide(FS+round(m.t[Kind.NORMAL]*FS)-m.lead) is None
    assert m.state == State.IRS_BREAKIN


def test_late_provisional_long_cancels_proposed_empty_request():
    m, _ = machine(role='irs')
    m.require_long_crc = True
    m.silence(round(3.096*FS))
    request = m.decide(round(3.096*FS))
    assert request is not None and request.purpose == 'repeat-request'
    onset = round(2.25*FS)
    long = replace(unread(Kind.LONG, onset).observation, provisional=True)
    m.observe(RegisteredObservation(long, Registered.NEW), now=round(3.10*FS))
    assert m.decide(round(3.17*FS)) is None
    due = onset+round(m.t[Kind.LONG]*FS)
    request = m.decide(due-m.lead)
    assert (request.stream_sample, request.purpose) == (due, 'repeat-request')


def test_closed_unread_long_replaces_earlier_empty_request_with_own_answer():
    """The 10-10 data-chain rule re-keys X27 in the LONG's own slot."""
    m, _ = machine(role='irs')
    m.require_long_crc = True
    m.observe(body(FS, b'prior'))
    assert m.decide(FS+round(.920*FS)-m.lead).word == 'X27'
    m.keyed()
    onset, now = round(2.25*FS), round(5.55*FS)
    m.silence(now)
    old = m.decide(now)
    assert old.purpose == 'repeat-request' and old.stream_sample == round(5.67*FS)
    long = replace(unread(Kind.LONG, onset).observation,
                   provisional=False, duration_s=3.28)
    m.observe(RegisteredObservation(long, Registered.NEW), now=now)
    due = onset+round(m.t[Kind.LONG]*FS)
    request = m.decide(due-m.lead)
    assert (request.stream_sample, request.purpose, request.ack_identity) == (
        due, 'repeat-request', None)
    assert request.stream_sample < old.stream_sample
    sent = m.keyed()
    assert (sent.stream_sample, sent.word) == (due, 'X27')
    assert m.last is sent and m._next is None


def test_contradicted_word_closed_long_replaces_earlier_empty_request():
    """The 10-10 data-chain rule re-keys X27 after the contradiction."""
    m, _ = machine(role='irs')
    m.require_long_crc = True
    rx = P4Receiver(FS)
    m.observe(body(FS, b'prior'))
    assert m.decide(FS+round(.920*FS)-m.lead).word == 'X27'
    m.keyed()
    onset, now = round(2.25*FS), round(5.55*FS)
    head = replace(word('V27', onset, partial=True).observation, provisional=True)
    m.silence(now)
    old = m.decide(now)
    assert old.purpose == 'repeat-request' and old.stream_sample == round(5.67*FS)
    m.observe(rx.register(head), now=now)
    closed = replace(unread(Kind.LONG, onset).observation,
                     provisional=False, duration_s=3.28)
    reg = rx.register(closed)
    assert reg.outcome == Registered.CONTRADICTED and reg.replaced == head
    m.observe(reg, now=now)
    due = onset+round(m.t[Kind.LONG]*FS)
    request = m.decide(due-m.lead)
    assert (request.stream_sample, request.word, request.purpose, request.ack_identity) == (
        due, 'X27', 'repeat-request', None)
    assert request.stream_sample < old.stream_sample
    assert m.keyed() == request


@pytest.mark.parametrize('prior_offset', [0, -round(.030*FS)])
def test_decoded_late_long_replaces_queued_empty_request_and_defers_ack(prior_offset):
    m, _ = machine(role='irs', prekey_lead=.049)
    m.require_long_crc = True
    delivered = []
    m.adapter.host = SimpleNamespace(deliver=delivered.append,
                                     supervisor=lambda *args: None)
    m.observe(body(FS+prior_offset, b'prior'))
    assert m.decide(FS+prior_offset+round(.920*FS)-m.lead).word == 'X27'
    m.keyed()

    onset = round(2.25*FS)
    due = onset+round(m.t[Kind.LONG]*FS)
    m.silence(round(5.55*FS))
    old = m.decide(round(5.55*FS))
    assert (old.stream_sample, old.purpose) == (round(5.67*FS)+prior_offset, 'repeat-request')

    now = due-m.lead+144
    assert due-now == 2208 and due-now >= 1796
    if prior_offset:
        assert old.stream_sample-now == 1728 < 1796
    m.observe(ack_frame(onset, b'long', 1, Kind.LONG), now=now)
    assert delivered == [b'prior', b'long']
    request = m.decide(now)
    # S2 29.960: a long read behind our X27 draws V27.
    assert (request.stream_sample, request.word, request.purpose) == (
        due, 'V27', None)
    assert request.stream_sample != old.stream_sample
    assert m._deferred is None
    assert request.ack_identity is not None
    assert m.keyed() == request
    assert m._next is None and m._deferred is None
    assert delivered == [b'prior', b'long']
    assert m.decide(due+round(3.75*FS)-m.lead) is None


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.BODY, Kind.LONG])
@pytest.mark.parametrize('form', ['provisional', 'closed', 'contradicted', 'decoded'])
@pytest.mark.parametrize('old_at', [5.64, 5.65, 5.67])
@pytest.mark.parametrize('decode_offset', ['early', 144, -1, 0, 1])
def test_registration_owns_queued_request_slot_and_device_notice(kind, form, old_at,
                                                                  decode_offset):
    m, _ = machine(role='irs', prekey_lead=.049)
    m.require_long_crc = True
    m.observe(body(FS, b'prior'))
    m.decide(FS+round(.920*FS)-m.lead)
    m.keyed()
    due = round(5.65*FS)
    onset = due-round(m.t[kind]*FS)
    m._next = Proposal(Kind.WORD, round(old_at*FS), word='X27',
                       state=State.IRS_ANSWER, current_slot_accepted=False)
    now = (due-m.lead-1 if decode_offset == 'early' else
           due-m.lead+decode_offset if decode_offset == 144 else
           due-1796+decode_offset)
    if form == 'decoded':
        reg = body(onset, b'late') if kind == Kind.BODY else ack_frame(onset, b'late', 1, kind)
    else:
        obs = replace(unread(kind, onset).observation,
                      provisional=form == 'provisional')
        if form == 'contradicted':
            replaced = replace(word('V27', onset, partial=True).observation,
                               provisional=True)
            reg = RegisteredObservation(obs, Registered.CONTRADICTED, replaced)
        else:
            reg = RegisteredObservation(obs, Registered.NEW)
    m.observe(reg, now=now)
    decision = max(now, due-m.lead)
    proposal = m.decide(decision)
    assert proposal is not None
    expected_word = 'V27' if form == 'decoded' else 'X27'
    assert (proposal.stream_sample, proposal.word) == (due, expected_word)
    requests_repeat = form != 'decoded'
    assert proposal.purpose == ('repeat-request' if requests_repeat else None)
    if requests_repeat:
        assert proposal.ack_identity is None
    assert proposal.current_slot_accepted == (form == 'decoded')
    live = SimpleNamespace(pos=decision,
                           clamp_late=lambda at: max(0, decision+1796-at))
    grid = onair._MasterGrid(due, round(1.25*FS), 0,
                             packet_n=round(.244*FS), cs_n=round(.244*FS),
                             d_max_n=round(.1*FS))
    admitted = onair._keyable_slot(live, grid, 0, 0, listen=False, shift=False) == 0
    assert admitted == (due-decision >= 1796)
    if admitted:
        sent = m.keyed()
        assert (sent.stream_sample, sent.word) == (due, expected_word)
    else:
        history = m._register, m.acked_counter, m._last_ack, m._last_body_ack
        m.refused('deadline')
        assert m.last.stream_sample != due
        assert (m._register, m.acked_counter, m._last_ack, m._last_body_ack) == history
        if form == 'decoded':
            assert m._deferred[1]['due'] == due+round((3.75 if kind == Kind.LONG else 1.25)*FS)
        else:
            assert m._deferred is None


def test_closed_decoded_long_answer_preempts_queued_empty_request():
    m, _ = machine(role='irs')
    m.require_long_crc = True
    m.observe(body(FS, b'prior'))
    assert m.decide(FS+round(.920*FS)-m.lead).word == 'X27'
    m.keyed()
    onset, now = round(2.25*FS), round(5.55*FS)
    m.silence(now)
    old = m.decide(now)
    assert (old.stream_sample, old.purpose) == (round(5.67*FS), 'repeat-request')

    m.observe(ack_frame(onset, b'long', 1, Kind.LONG), now=now)
    due = onset+round(m.t[Kind.LONG]*FS)
    answer = m.decide(due-m.lead)
    assert (answer.stream_sample, answer.word, answer.purpose) == (due, 'V27', None)
    assert answer.ack_identity is not None
    assert m.keyed() == answer
    assert m._next is None and m.last.stream_sample != old.stream_sample


def test_request_does_not_mark_provisional_receive_as_acknowledged():
    rx = P4Receiver(FS)
    ack = Emission(Kind.WORD, Role.IRS, 0, .244)
    rx.note_emission(ack)
    provisional = replace(unread(Kind.NORMAL).observation, provisional=True)
    rx.observations.append(provisional)
    request = Emission(Kind.WORD, Role.IRS, FS+round(.920*FS), .244,
                       current_slot_accepted=False)
    rx.note_emission(request)
    assert provisional.stream_sample not in rx._answered
    assert rx.last_emission is request
    following = replace(provisional, stream_sample=FS+round(1.250*FS))
    assert rx._response_target(following) is None


def test_driver_empty_long_cycle_uses_its_due_not_a_later_raster():
    m, _ = machine(role='irs')
    key_at = round(43.150208333*FS)
    m.observe(body(key_at-round(.920*FS), b'held'))
    m.decide(key_at-m.lead)
    m.keyed(key_at)
    m._peer_cycle = 3.75
    decision = round(50.607854167*FS)
    due = decision + m.lead
    assert m.next_raster(decision) > due + round(3*FS)
    m.silence(decision, answer_due=due)
    request = m.decide(decision)
    assert (request.stream_sample, request.word, request.purpose) == (
        due, 'X27', 'repeat-request')


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.BODY, Kind.LONG])
@pytest.mark.parametrize('prior', [None, 'X27'])
def test_unaccepted_packet_requests_last_keyed_word_without_ack(kind, prior):
    m, _ = machine(role='irs', data='body')
    if prior:
        m.observe(body(0, b'held'))
        m.decide(round(.920*FS)-m.lead)
        m.keyed()
    m.observe(unread(kind))
    due = FS + round(m.t[kind]*FS)
    p = m.decide(due-m.lead)
    # k0078b: V27 from link-up, keyed again while nothing decodes.
    expected = prior or 'V27'
    assert p is not None and (p.kind, p.word, p.stream_sample) == (Kind.WORD, expected, due)
    assert p.state == State.IRS_ANSWER
    assert p.purpose == 'repeat-request'
    if kind == Kind.LONG:
        assert p.ack_identity is None
    assert not p.current_slot_accepted
    assert p.accepted_target == (0 if prior else None)
    assert m.unread == 1
    old = m._register, m.acked_counter, m._last_ack, m._last_body_ack, m.first_body
    m.keyed()
    assert (m._register, m.acked_counter, m._last_ack, m._last_body_ack, m.first_body) == old


@pytest.mark.parametrize('state', [State.ISS_LADDER, State.IRS_BREAKIN, State.IRS_CLOSE,
                                    State.ISS_HOLD])
def test_unaccepted_packet_does_not_request_outside_irs_answer(state):
    m, _ = machine(role='irs')
    m.state = state
    obs = unread(Kind.NORMAL).observation
    m.pending[FS] = dict(word=None, accepted=False, text=False, body=obs)
    assert m.decide(FS+round(.920*FS)-m.lead) is None


def test_empty_irs_cycle_repeats_last_word_on_peer_raster():
    m, _ = machine(role='irs')
    p = m.decide(0)
    assert p is None
    m.silence(0)
    p = m.decide(0)
    assert (p.word, p.purpose) == ('V27', 'repeat-request')
    m.keyed()
    at = p.stream_sample+FS
    m.observe(body(at, b'held'))
    m.decide(at+round(.920*FS)-m.lead)
    held = m.keyed()
    m._peer_cycle = 3.75
    due = held.stream_sample+round(3.75*FS)
    m.silence(due-m.lead, answer_due=due)
    q = m.decide(due-m.lead)
    assert (q.stream_sample, q.word, q.purpose) == (due, 'X27', 'repeat-request')


def test_provisional_long_owns_its_full_slot():
    m, _ = machine(role='irs', data='body')
    m.observe(unread(Kind.LONG))
    m.silence(FS+round(.920*FS)-m.lead)
    assert m.decide(FS+round(.920*FS)-m.lead) is None
    p = m.decide(FS+round(3.400*FS)-m.lead)
    assert (p.stream_sample, p.purpose) == (FS+round(3.400*FS), 'repeat-request')


def test_unread_y27_head_does_not_block_later_empty_cycles():
    m, _ = machine(role='irs')
    m.observe(body(0, b'held'))
    m.decide(round(.920*FS)-m.lead)
    m.keyed()
    m._blocked_redue = True
    m.pending[FS] = dict(word=None, accepted=False, text=False)
    m._decided.add(FS)
    first = FS+round(.920*FS)-m.lead
    m.silence(first)
    assert m.decide(first) is None
    following = first+round(1.25*FS)
    m.silence(following, answer_due=following+m.lead)
    p = m.decide(following)
    assert (p.word, p.stream_sample, p.purpose) == ('X27', following+m.lead, 'repeat-request')


def test_request_does_not_advance_parity_before_next_normal():
    m, _ = machine(role='irs')
    first = ack_frame(FS, b'first', 0)
    m.observe(first)
    m.decide(FS+round(.920*FS)-m.lead)
    m.keyed()
    assert m._register == 'X27'
    m.observe(unread(Kind.NORMAL, 2*FS))
    m.decide(2*FS+round(.920*FS)-m.lead)
    m.keyed()
    assert m._register == 'X27'
    second = ack_frame(3*FS, b'second', 1)
    m.observe(second)
    p = m.decide(3*FS+round(.920*FS)-m.lead)
    assert (p.word, p.ack_reason) == ('V27', None)


def test_late_accepted_packet_answers_its_current_slot():
    m, _ = machine(role='irs')
    frame = ack_frame(FS, b'first', 0)
    m.observe(frame)
    due = FS+round(.920*FS)
    answer = m.decide(due-m.lead+1)
    assert (answer.word, answer.purpose, answer.ack_identity) == (
        'X27', None, (frame.observation.frame.status.byte, frame.observation.frame.data))
    assert m._deferred is None and m._register == 'V27'
    m.keyed()
    assert m._register == 'X27'
    assert m.decide(due+round(1.25*FS)-m.lead) is None


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.BODY, Kind.LONG])
@pytest.mark.parametrize('prior_unread', [False, True])
@pytest.mark.parametrize('prior_ack,overrun', [(False, 144), (True, 144), (True, 528)])
@pytest.mark.parametrize('refuse', [False, True])
def test_feasible_late_packet_answers_before_driver_refusal(
        kind, prior_unread, prior_ack, overrun, refuse):
    m, _ = machine(role='irs', data='body', prekey_lead=.049)
    m.require_long_crc = True
    delivered = []
    m.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    if prior_ack:
        m.observe(body(FS, b'prior'))
        assert m.decide(FS+round(.920*FS)-m.lead).word == 'X27'
        m.keyed()
    at = round(2.25*FS)
    due = at+round(m.t[kind]*FS)
    now = due-m.lead+overrun
    assert due-now >= 1796
    previous = unread(kind, at) if prior_unread else None
    if previous is not None:
        m.observe(previous, now=at)
    decoded = body(at, b'late') if kind == Kind.BODY else ack_frame(at, b'late', 1, kind)
    if previous is not None:
        decoded = RegisteredObservation(decoded.observation, Registered.ENRICHED, previous.observation)
    m.observe(decoded, now=now)
    expected_delivery = [b'prior', b'late'] if prior_ack else [b'late']
    assert delivered == expected_delivery
    history = m._register, m.acked_counter, m._last_ack, m._last_body_ack
    answer = m.decide(now)
    expected_word = 'V27' if prior_ack else 'X27'
    identity = decoded.observation.frame.status.byte, decoded.observation.frame.data
    assert (answer.kind, answer.stream_sample, answer.word, answer.purpose, answer.ack_identity) == (
        Kind.WORD, due, expected_word, None, identity)
    assert m._deferred is None
    assert (m._register, m.acked_counter, m._last_ack, m._last_body_ack) == history
    next_due = due+round((3.75 if kind == Kind.LONG else 1.25)*FS)
    if refuse:
        m.refused('deadline')
        assert m._deferred[0] == at and m._deferred[1]['due'] == next_due
        assert (m._register, m.acked_counter, m._last_ack, m._last_body_ack) == history
        # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
        # this synthetic ACK-history control also decodes the same packet
        # in the answering slot; an unobserved slot cannot carry this take.
        m.observe(RegisteredObservation(replace(decoded.observation,
            stream_sample=at+next_due-due), Registered.NEW), now=next_due-m.lead)
        answer = m.decide(next_due-m.lead)
        assert (answer.stream_sample, answer.word, answer.ack_identity) == (
            next_due, expected_word, identity)
        assert answer.purpose is None
        assert answer.current_slot_accepted
    assert m.keyed() == answer
    assert (m._register, m.acked_counter, m._last_ack, m._last_body_ack) == (
        expected_word, identity[0] & 3,
        (identity, answer), (identity, expected_word))
    assert m.decide(next_due+round(1.25*FS)) is None
    assert delivered == expected_delivery


def test_k4msu_0411_keys_each_unread_header_b_copy():
    result = replay('onair-1001-0411', stop=75*FS)
    # Rule 3 / WS8EOC-80 12-17 14:14:47Z: the greeting's repeat
    # retains its taking X27; unread slots retain that register word.
    repeat, = [e for e in result['events'] if e['event'] == 'Keyed' and e['kind'] == Kind.WORD
               and 28.1*FS <= e['at'] <= 28.2*FS]
    assert (repeat['word'], repeat['purpose']) == ('X27', None)
    keys = [e for e in result['events'] if e['event'] == 'Keyed' and e['kind'] == Kind.WORD
            and 28.49*FS <= e['at'] <= 73.17*FS]
    # The stock link loss ends it at 16 undecoded cycles (621dd2763), and the
    # second unread copy draws Z27 (row 42, db366737d), repeated in every slot.
    assert len(keys) == NO_DECODE_LIMIT
    for i, keyed_word in enumerate(keys):
        assert abs(keyed_word['at']/FS-(29.413+1.25*i)) < .005
    assert [(e['word'], e['purpose']) for e in keys[:3]] == [
        ('X27', 'repeat-request'), ('Z27', 'refuse-form'), ('Z27', 'repeat-request')]
    assert all((e['word'], e['purpose']) == ('Z27', 'repeat-request') for e in keys[2:])
    unread = [e for e in result['events'] if e['event'] == 'BREAKIN_UNREAD'
              and 28.49*FS <= e['at'] <= 72.25*FS]
    assert len(unread) == NO_DECODE_LIMIT
    assert unread[-1]['count']-unread[0]['count'] == NO_DECODE_LIMIT-1
    assert result['reason'] == NO_DECODE_REASON
    assert not [e for e in result['events'] if e['event'] == 'Refused'
                and 28.49*FS <= e['at'] <= 73.17*FS]
