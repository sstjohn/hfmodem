# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Keep the 1114 unread-slot fixes within their receive context."""

from dataclasses import replace

import pytest

from hfmodem.shrike.p4receiver import Kind, P4Receiver, Registered
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, body, machine, word


@pytest.mark.parametrize('extent', [None, .796])
@pytest.mark.parametrize('normal_ack', ['toggle', 'parity'])
@pytest.mark.parametrize('kind', [None, Kind.NORMAL, Kind.BODY])
def test_opening_unread_form_keeps_gap_answers(extent, normal_ack, kind):
    m, _ = machine(normal_ack=normal_ack)
    m.seed_opening([dict(audio_start=0, value=7)], [], values=(7, 38))
    at = round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=extent), now=due - m.lead)
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    unknown = extent is None
    assert m._unread_opening_breakin() is (unknown and normal_ack == 'toggle')
    assert m._repeating_opening_breakin() is unknown
    for _ in range(8):
        at += 60000
        due += 60000
        if kind is None:
            m.silence(due - m.lead, answer_due=due)
        else:
            incoming = body(at)
            m.observe(replace(incoming, observation=replace(
                incoming.observation, kind=kind, frame=None)), now=at + round(.81 * FS))
        answer = m.decide(due - m.lead)
        assert (answer.stream_sample, answer.word, answer.state) == (
            due, 'V27' if normal_ack == 'toggle' else 'U27', None)
        assert answer.ack_identity is None and not answer.current_slot_accepted
        assert m.can_key(answer) and m.keyed() == answer
        assert m.state == State.ISS_LADDER and m.first_body and m._ack_chain is None


@pytest.mark.parametrize('resolution', ['extent', 'body'])
@pytest.mark.parametrize('normal_ack,first_ack,repeat_word', [
    ('toggle', 'x27', 'V27'), ('toggle', 'v27', 'X27'), ('parity', 'x27', 'U27'),
])
def test_opening_extent_keeps_repeat_and_body_resolution_preserves_grant(
        resolution, normal_ack, first_ack, repeat_word):
    m, _ = machine(normal_ack=normal_ack, first_ack=first_ack)
    m.seed_opening([dict(audio_start=0, value=7)], [], values=(7, 38))
    at = round(.920 * FS)
    due = at + round(.920 * FS)
    head = word('Y27', at)
    m.observe(head, now=due - m.lead)
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    if resolution == 'extent':
        m.observe(replace(head, observation=replace(head.observation, extent_s=.796),
                          outcome=Registered.EXTENDED, replaced=head.observation),
                  now=due - m.lead + 1)
    else:
        m.observe(body(at, b'', 0x40), now=due + 1)
    assert not m._unread_opening_breakin()
    due += 60000
    m.silence(due - m.lead, answer_due=due)
    answer = m.decide(due - m.lead)
    if resolution == 'extent':
        assert (answer.stream_sample, answer.word, answer.state) == (due, repeat_word, None)
        assert answer.ack_identity is None and not answer.current_slot_accepted
    else:
        assert (answer.stream_sample, answer.kind, answer.status, answer.state) == (
            due, Kind.BODY, 0x40, State.ISS_GRANT)


@pytest.mark.parametrize('values', [(7, 38), (7, 38, 7)])
@pytest.mark.parametrize('extent', [None, .796])
@pytest.mark.parametrize('normal_ack', ['toggle', 'parity'])
def test_completed_opening_repeats_unread_answer(values, extent, normal_ack):
    # KO4HJO 1117 26.011: the greeting broke in after the v38 train; one V27
    # at 26.931 and sixteen silent slots ended the arm "peer silent".
    m, _ = machine(normal_ack=normal_ack)
    m.seed_opening([dict(audio_start=i * 60000, value=value)
                    for i, value in enumerate(values)], [], values=(7, 38))
    at = (len(values) - 1) * 60000 + round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=extent), now=due - m.lead)
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    assert m._owes_opening_answer() is (extent is not None)
    assert m._repeating_opening_breakin() is (extent is None)
    due += 60000
    m.silence(due - m.lead, answer_due=due)
    answer = m.decide(due - m.lead)
    assert (answer.stream_sample, answer.word, answer.purpose) == (
        due, 'V27' if normal_ack == 'toggle' else 'U27', 'repeat-request')
    assert m.state == State.ISS_LADDER


@pytest.mark.parametrize('held_kind', [None, Kind.BODY, Kind.NORMAL])
def test_head_only_answer_requires_a_held_body(held_kind):
    m, _ = machine(role='irs')
    if held_kind is not None:
        held = body(FS)
        m.observe(replace(held, observation=replace(held.observation, kind=held_kind)))
        assert m.decide(FS + round(.920 * FS) - m.lead).ack_identity is not None
        m.keyed()
    at = FS + 60000
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=.796), now=due - m.lead)
    answer = m.decide(due - m.lead)
    if held_kind == Kind.BODY:
        assert (answer.stream_sample, answer.current_slot) == (due, at)
        assert answer.purpose == 'repeat-request' and answer.ack_identity is None
    else:
        assert answer is None


@pytest.mark.parametrize('flag', ['provisional', 'weak'])
def test_uncertain_head_cannot_repeat_a_held_body(flag):
    m, _ = machine(role='irs')
    m.observe(body(FS))
    m.decide(FS + round(.920 * FS) - m.lead)
    m.keyed()
    at = FS + 60000
    due = at + round(.920 * FS)
    head = word('Y27', at, extent=.796)
    m.observe(replace(head, observation=replace(head.observation, **{flag: True})),
              now=due - m.lead)
    assert m.decide(due - m.lead) is None


def test_measured_bare_opening_grant_resolves_the_repeat_obligation():
    m, _ = machine()
    m.seed_opening([dict(audio_start=0, value=7), dict(audio_start=60000, value=38)],
                   [], values=(7, 38))
    at = 60000 + round(.920 * FS)
    due = at + round(.920 * FS)
    head = word('Y27', at, extent=.796)
    m.observe(head, now=due - m.lead)
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    assert m._owes_opening_answer()
    at += 60000
    due += 60000
    m.observe(word('Y27', at, extent=.245), now=due - m.lead)
    answer = m.decide(due - m.lead)
    assert (answer.kind, answer.status, answer.state) == (Kind.BODY, 0x40, State.ISS_GRANT)
    assert not m._owes_opening_answer()


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
@pytest.mark.parametrize('normal_ack,first_ack', [
    ('toggle', 'x27'), ('toggle', 'v27'), ('parity', 'x27'),
])
def test_opening_repeat_obligation_respects_a_pending_long_span(kind, normal_ack, first_ack):
    m, _ = machine(normal_ack=normal_ack, first_ack=first_ack)
    m.seed_opening([dict(audio_start=0, value=7), dict(audio_start=60000, value=38)],
                   [], values=(7, 38))
    at = 60000 + round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=.796), now=due - m.lead)
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    at += 60000
    due += 60000
    incoming = body(at)
    m.observe(replace(incoming, observation=replace(incoming.observation,
                      kind=kind, frame=None)), now=at + round(.81 * FS))
    m.silence(due - m.lead, answer_due=due)
    assert m.decide(due - m.lead) is None


@pytest.mark.parametrize('normal_ack,first_ack,extent,repeat_word', [
    ('parity', 'x27', None, 'U27'), ('parity', 'x27', .796, 'U27'),
    ('toggle', 'v27', .796, 'X27'),
])
@pytest.mark.parametrize('kind', [None, Kind.NORMAL, Kind.BODY])
def test_other_opening_ack_policies_keep_every_unread_answer_slot(
        normal_ack, first_ack, extent, repeat_word, kind):
    m, _ = machine(normal_ack=normal_ack, first_ack=first_ack)
    m.seed_opening([dict(audio_start=0, value=7), dict(audio_start=60000, value=38)],
                   [], values=(7, 38))
    at = 60000 + round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=extent), now=due - m.lead)
    answer = m.decide(due - m.lead)
    assert (answer.word, answer.purpose) == (repeat_word, 'repeat-request')
    m.keyed()
    assert m._owes_opening_answer() is (extent is not None)
    assert m._repeating_opening_breakin() is (extent is None)
    ack_state = (m._ack_chain, m._last_ack, m.acked_counter, m.counter,
                 m.adapter._source_counter)
    for _ in range(8):
        at += 60000
        due += 60000
        if kind is None:
            m.silence(due - m.lead, answer_due=due)
        else:
            incoming = body(at)
            m.observe(replace(incoming, observation=replace(
                incoming.observation, kind=kind, frame=None)), now=at + round(.81 * FS))
        answer = m.decide(due - m.lead)
        assert answer is not None
        assert (answer.stream_sample, answer.kind, answer.word, answer.purpose,
                answer.state) == (due, Kind.WORD, repeat_word, 'repeat-request', None)
        assert answer.ack_identity is None and not answer.current_slot_accepted
        assert answer.accepted_target is None and m.can_key(answer)
        assert m.keyed() == answer
        assert m.state == State.ISS_LADDER and m._opening and m.first_body
        assert (m._ack_chain, m._last_ack, m.acked_counter, m.counter,
                m.adapter._source_counter) == ack_state
        assert not m._accepted_roots
    at += 60000
    due += 60000
    m.observe(ack_frame(at, b'resolved', 0, kind or Kind.BODY),
              now=at + round(.81 * FS))
    answer = m.decide(due - m.lead)
    assert (answer.stream_sample, answer.word, answer.state) == (
        due, first_ack.upper(), State.IRS_ANSWER)
    assert answer.ack_identity is not None and answer.current_slot_accepted
    m.keyed()
    assert not m._opening and not m.first_body
    assert not m._owes_opening_answer() and not m._repeating_opening_breakin()


def test_long_opening_head_does_not_create_a_short_answer_obligation():
    m, _ = machine(normal_ack='toggle', first_ack='x27')
    m.seed_opening([dict(audio_start=0, value=7), dict(audio_start=60000, value=38)],
                   [], values=(7, 38))
    at = 60000 + round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=3.355), now=due - m.lead)
    assert m.decide(due - m.lead) is None
    assert not m._owes_opening_answer()
    assert not m._repeating_opening_breakin()
    due += 60000
    assert due < at + round(3.355 * FS)
    m.silence(due - m.lead, answer_due=due)
    assert m.decide(due - m.lead) is None


@pytest.mark.parametrize('normal_ack', ['toggle', 'parity'])
def test_measured_opening_keeps_unread_normal_answers_under_each_policy(normal_ack):
    m, _ = machine(normal_ack=normal_ack)
    m.seed_opening([dict(audio_start=0, value=7), dict(audio_start=60000, value=38)],
                   [], values=(7, 38))
    at = 60000 + round(.920 * FS)
    due = at + round(.920 * FS)
    m.observe(word('Y27', at, extent=.796), now=due - m.lead)
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    assert not m._repeating_opening_breakin()
    assert m._owes_opening_answer()
    at += 60000
    due += 60000
    incoming = body(at)
    m.observe(replace(incoming, observation=replace(incoming.observation,
                      kind=Kind.NORMAL, frame=None)), now=at + round(.81 * FS))
    answer = m.decide(due - m.lead)
    assert (answer.stream_sample, answer.word, answer.state) == (
        due, 'V27' if normal_ack == 'toggle' else 'U27', None)
    assert answer.ack_identity is None and not answer.current_slot_accepted


@pytest.mark.parametrize('normal_ack,first_ack', [
    ('toggle', 'x27'), ('toggle', 'v27'), ('parity', 'x27'),
])
@pytest.mark.parametrize('initial_extent', [None, .796])
@pytest.mark.parametrize('long_extents', [(3.355,), (1.500, 3.355), (2.500, 3.355)])
def test_opening_measurement_extended_to_a_long_span_cancels_short_answers(
        normal_ack, first_ack, initial_extent, long_extents):
    m, _ = machine(normal_ack=normal_ack, first_ack=first_ack)
    m.seed_opening([dict(audio_start=0, value=7), dict(audio_start=60000, value=38)],
                   [], values=(7, 38))
    at = 60000 + round(.920 * FS)
    due = at + round(.920 * FS)
    receiver = P4Receiver(FS, admitted=True, breakin=True)
    head = receiver.register(word('Y27', at, extent=initial_extent).observation)
    assert head.outcome == Registered.NEW
    m.observe(head, now=due - m.lead)
    if initial_extent is None:
        measured = receiver.register(replace(head.observation, extent_s=.796))
        assert measured.outcome == Registered.EXTENDED
        assert measured.replaced is head.observation
        m.observe(measured, now=due - m.lead)
        head = measured
    assert m.decide(due - m.lead).purpose == 'repeat-request'
    m.keyed()
    assert m._owes_opening_answer()
    due += 60000
    m.silence(due - m.lead, answer_due=due)
    withdrawn = m.decide(due - m.lead)
    assert withdrawn is not None and withdrawn.purpose == 'repeat-request'
    for extent in long_extents:
        revision = receiver.register(replace(head.observation, extent_s=extent))
        assert revision.outcome == Registered.EXTENDED
        assert revision.replaced is head.observation
        assert receiver.observations == [revision.observation]
        m.observe(revision, now=due - m.lead)
        assert m.can_key(withdrawn) is (due >= at + round(extent * FS))
        events = len(m.events)
        m.observe(revision, now=due - m.lead)
        assert len(m.events) == events
        assert receiver.register(revision.observation).outcome == Registered.DUPLICATE
        head = revision
    assert not m.can_key(withdrawn)
    assert not m._owes_opening_answer()
    for answer_due in range(due, at + round(3.355 * FS), 60000):
        assert at < answer_due < at + round(3.355 * FS)
        assert not m.can_key(replace(withdrawn, stream_sample=answer_due))
        m.silence(answer_due - m.lead, answer_due=answer_due)
        assert m.decide(answer_due - m.lead) is None
    end = at + round(3.355 * FS)
    assert not m.can_key(replace(withdrawn, stream_sample=end - 1))
    assert m.can_key(replace(withdrawn, stream_sample=end))
    interior = at + 60000
    m.observe(receiver.register(word('Y27', interior, extent=.796).observation),
              now=due - m.lead)
    assert m.decide(due - m.lead) is None
    assert not m.can_key(withdrawn)
    assert m._ack_chain is None and m._last_ack is None and m.first_body
    after = at + 3 * 60000
    after_due = after + round(.920 * FS)
    m.observe(receiver.register(word('Y27', after, extent=.796).observation),
              now=after_due - m.lead)
    answer = m.decide(after_due - m.lead)
    assert answer is not None and answer.purpose == 'repeat-request'
    assert m.can_key(answer)
