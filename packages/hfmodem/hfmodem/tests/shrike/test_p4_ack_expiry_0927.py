# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Registered
from hfmodem.shrike.p4turn import CYCLE, Kind, State
from hfmodem.tests.shrike.test_p4turn import FS, machine, word


def assert_peer_close(turn, first_at, *, answer_due=None):
    second_due = turn.last.stream_sample + round(2.5 * FS)
    turn.silence(first_at, answer_due=answer_due)
    assert turn.state == State.IRS_CLOSE
    assert turn.decide(first_at) is None
    assert turn._waiting_ack is None
    turn.silence(second_due - turn.lead)
    if turn.last.word == 'X27':
        assert turn.state == State.IRS_CLOSE
        assert turn.decide(second_due - turn.lead) is None
        turn.silence(second_due + round(1.25 * FS) - turn.lead)
    assert (turn.state, turn.reason) == (State.DOWN, 'peer closed')


def waiting(step):
    turn, queue = machine(data={'ladder': 'long', 'chirp': 'chirp', 'data': 'body'}[step])
    queue.on_host_data(b'A' * 31)
    if step == 'ladder':
        turn._short(0, 1)
        name = 'U27'
    else:
        turn._data(0)
        name = 'X27'
    sent = turn.keyed()
    onset = round((3.420 if step == 'chirp' else .920) * FS)
    early = word(name, onset, partial=True, responds_to=sent.stream_sample)
    turn.observe(early, now=onset + round(.210 * FS))
    return turn, queue, sent, early


@pytest.mark.parametrize('step', ['data', 'chirp'])
def test_missing_read_expires_once_and_rolls_back_without_accepting_a_late_ack(step):
    turn, queue, sent, early = waiting(step)
    limit = early.observation.stream_sample + round((.275 + CYCLE[sent.kind]) * FS)
    if step == 'chirp':
        # Row 6 / b5efa8542: WS8EOC-80 12-13 00:21Z's whole reads landed
        # after the next key; the provisional read proposes it without commit.
        cycle = round(CYCLE[sent.kind] * FS)
        ahead = turn.decide(sent.stream_sample + cycle - turn.lead)
        assert (ahead.kind, ahead.stream_sample, ahead.payload, ahead.status,
                ahead.final, ahead.repeat) == (
            Kind.CHIRP, sent.stream_sample + round(CYCLE[sent.kind] * FS),
            b'A' * 9, 0x40 | ((sent.status + 1) % 4), True, False)
        assert turn.outbox.inflight == sent.payload and queue._buffer_raw == 31
        ahead = turn.keyed()
        # Rows 6/7 and rule 1: B is on air, so its unread answer owes B
        # again at 7.500, decided at 7.426 before A's read expires at 7.445.
        decision = ahead.stream_sample + cycle - turn.lead
        assert decision < limit
        assert turn.armed_repeat() == ahead.stream_sample + cycle
        turn.silence(decision)
        again = turn.decide(decision)
        assert (again.kind, again.stream_sample, again.payload, again.status,
                again.final, again.repeat) == (
            Kind.CHIRP, ahead.stream_sample + cycle, ahead.payload,
            ahead.status, ahead.final, True)
        turn.keyed()
        assert turn.outbox.inflight == sent.payload and queue._buffer_raw == 31
        expiry_decision = again.stream_sample + cycle - turn.lead
    else:
        # Class B / 925bf5aee, VE3KPG-40 12-17 14:46:09Z: the provisional X27
        # keys the empty successor ahead. Row 7 / rule 3: that credits no
        # body, and the body's read still waits to expire.
        cycle = round(CYCLE[sent.kind] * FS)
        ahead = turn.decide(sent.stream_sample + cycle - turn.lead)
        assert (ahead.kind, ahead.stream_sample, ahead.payload, ahead.state) == (
            Kind.NORMAL, sent.stream_sample + cycle, b'', State.ISS_HOLD)
        ahead = turn.keyed()
        assert turn._waiting_ack is not None and queue.tx_acked_bytes == 0
        assert turn.outbox.inflight == sent.payload and queue._buffer_raw == 31
        expiry_decision = limit
    turn.silence(expiry_decision)
    expired = [r for r in turn.events if r.outcome == Registered.EXPIRED]
    assert len(expired) == 1 and expired[0].replaced == early.observation
    proposal = turn.decide(expiry_decision)
    assert proposal is not None and proposal.repeat
    assert proposal.stream_sample >= expiry_decision + turn.lead
    # Class B / row 7, rule 3, 2b249479/949ba5b8: expiry cannot revive
    # the predecessor behind a keyed successor. No stock expiry tape exists.
    owed = ahead
    assert proposal.payload == owed.payload and proposal.status == owed.status
    if step == 'chirp':
        assert proposal.stream_sample == again.stream_sample + cycle
    lent = turn.outbox.inflight
    turn.observe(word(early.observation.word, early.observation.stream_sample,
                      outcome=Registered.CONFIRMED, replaced=early.observation,
                      responds_to=sent.stream_sample),
                 now=expiry_decision + 1)
    assert turn.outbox.inflight == lent and queue._buffer_raw == 31
    assert turn.decide(expiry_decision + 1) == proposal
    closing = []
    # k0078b V27 x30 / row 34 replaces the old eight-copy short budget.
    for _ in range(40):
        if turn.state == State.DOWN:
            break
        sent = turn.keyed()
        if step == 'chirp':
            assert (sent.kind, sent.status, sent.payload, sent.repeat) == (
                owed.kind, owed.status, owed.payload, True)
        if sent.state == State.ISS_CLOSE:
            closing.append(sent)
        at = sent.stream_sample + round(CYCLE[sent.kind] * FS) - turn.lead
        turn.silence(at)
        turn.decide(at)
    # Class B / rule 3: the old inferred quiet close requeued the
    # delivered predecessor. Keep both loans until the successor answers;
    # no stock tape selects a close for this unresolved speculative pair.
    # For the body, standing rule 27e2193dd (N5TW 12-16 21:17Z): silence
    # fails the body down and never closes the link.
    assert turn.state == State.ISS_DATA and not closing and turn.close_context is None
    assert queue.tx_acked_bytes == 0
    assert queue._buffer_raw == len(turn.outbox.inflight)+len(queue._outbuf) == 31
    if step == 'chirp':
        assert turn.outbox.inflight == lent
    assert sum(r.outcome == Registered.EXPIRED for r in turn.events) == 1
    keys = list(turn._emissions.values())
    if step == 'chirp':
        assert all(b.stream_sample == a.stream_sample + round(CYCLE[a.kind] * FS)
                   for a, b in zip(keys, keys[1:]))
    assert all(not (p.stream_sample <= early.observation.stream_sample
                   < p.stream_sample + round((3.175 if p.kind == Kind.CHIRP else .810) * FS))
               for p in keys)


@pytest.mark.parametrize('resolution', [Registered.CONFIRMED, Registered.CONTRADICTED,
                                      Registered.EXPIRED, None])
@pytest.mark.parametrize('after_key', [False, True])
def test_rows06_07_the_whole_read_selects_the_owed_chirp_without_a_gap(resolution, after_key):
    turn, queue, first, early = waiting('chirp')
    cycle = round(CYCLE[Kind.CHIRP] * FS)
    ahead = turn.keyed()
    decision = ahead.stream_sample + cycle - turn.lead

    def resolve():
        if resolution is not None:
            turn.observe(word('U27' if resolution == Registered.CONTRADICTED else 'X27',
                              early.observation.stream_sample, outcome=resolution,
                              replaced=early.observation, answered=turn.last.stream_sample,
                              responds_to=first.stream_sample),
                         now=turn.last.stream_sample + round(.020 * FS))

    if not after_key:
        resolve()
    # A partial answer to B cannot settle A's read or cancel B's owed repeat.
    onset = ahead.stream_sample + round(3.420 * FS)
    turn.observe(word('U27', onset, partial=True, responds_to=ahead.stream_sample),
                 now=onset + round(.210 * FS))
    turn.silence(decision)
    again = turn.decide(decision)
    # Class B / row 7, rule 3: the flutter cells require the keyed
    # successor even after contradiction/expiry; no stock late-read tape exists.
    expected = ahead
    assert (again.kind, again.stream_sample, again.payload, again.status, again.repeat) == (
        Kind.CHIRP, ahead.stream_sample + cycle, expected.payload, expected.status, True)
    turn.keyed()
    if after_key:
        resolve()
    next_due = again.stream_sample + cycle
    turn.silence(next_due - turn.lead)
    following = turn.keyed()
    expected = ahead
    assert (following.stream_sample, following.payload, following.status, following.repeat) == (
        next_due, expected.payload, expected.status, True)
    assert queue.tx_acked_bytes == (len(first.payload) if resolution == Registered.CONFIRMED else 0)
    loan = ahead if resolution == Registered.CONFIRMED else first
    assert turn.outbox.inflight == loan.payload
    assert all(not (p.stream_sample <= onset < p.stream_sample + round(3.175 * FS))
               for p in turn._emissions.values())


def test_row07_an_unkeyed_advance_is_withdrawn_when_the_whole_read_never_arrives():
    turn, queue, first, early = waiting('chirp')
    limit = turn._waiting_until
    turn.silence(limit)
    again = turn.keyed()
    assert (again.payload, again.status, again.repeat) == (first.payload, first.status, True)
    assert turn._data_ahead is None and queue.tx_acked_bytes == 0
    assert turn.outbox.inflight == first.payload and queue._buffer_raw == 31
    assert [r.replaced for r in turn.events if r.outcome == Registered.EXPIRED] == [early.observation]


@pytest.mark.parametrize('state,reason', [(State.IRS_CLOSE, 'peer closed'),
                                         (State.ISS_CLOSE, 'close silence')])
def test_close_silence_is_not_suppressed_by_a_pending_word(state, reason):
    turn, queue, sent, early = waiting('data')
    turn.state = state
    at = early.observation.stream_sample + round(.330 * FS)
    if state == State.ISS_CLOSE:
        turn.last = replace(sent, kind=Kind.SHORT, value=37)
        turn.repeats = 2
        turn.silence(at)
    else:
        turn.last = replace(sent, kind=Kind.WORD, word='X27')
        assert_peer_close(turn, at)
    assert turn.state == State.DOWN and turn.reason == reason
    assert turn._waiting_ack is None
    assert queue._buffer_raw == len(queue._outbuf) == 31 and not queue._p4_lent
