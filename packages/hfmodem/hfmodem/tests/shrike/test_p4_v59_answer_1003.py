# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A peer's v59 draws U27 (S1 94.600); a control answer is neither data nor a turn grant."""

from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from hfmodem.tests.float_reference import fingerprint, assert_fingerprint
from hfmodem.shrike import p4robusttx
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import CAPTURES, require_input
from hfmodem.tests.shrike import p4_chirp_deadline_support as support
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack


def archived_emission_reference(row):
    """Recover a portable waveform reference from a recorded control's fields.

    Flight metadata keeps lengths and protocol fields exact. Its historical
    SHA identifies unavailable renderer samples, so rerender the declared
    control on this Mac when migrating the numerical reference. The flights
    keyed zero-offset words.
    """
    row = dict(row)
    if isinstance(row['waveform_sha256'], str):
        wave = (p4robusttx.robust_word(row['word'], word_render='off') if row.get('word') else
                p4robusttx.robust_short(row['value'], row.get('header', 'A')))
        row['waveform_sha256'] = fingerprint(wave)
    return row


def control(m, header='A'):
    at = m.last.stream_sample + round((3.75-m.t[Kind.SHORT] if m._announced_phase
                                      else .330)*FS)
    obs = Observation(Kind.SHORT, FS, 0, at, at, .758, 0., .95,
                      value=59, header=header, walsh_peak=64, placed=True)
    return RegisteredObservation(obs, Registered.NEW,
                                 responds_to=m.last.stream_sample)


def answering(**options):
    m, a = machine(role='irs', **options)
    propose_ack(m, ack_frame(FS, b'ordinary peer bytes', 1))
    m.keyed()
    return m, a


def proposal(m, reg):
    at = reg.observation.stream_sample
    m.observe(reg, now=at+round(.810*FS))
    due = at+round(m.t[Kind.SHORT]*FS)
    if m._announced_phase is not None:
        phase = m._announced_phase
        first = phase.onset+round(m.t[phase.kind]*FS)
        due = first+round((due-first)/phase.cycle)*phase.cycle
    return m.decide(due-m.lead)


def ownership(m, a):
    return (m.state, m.counter, m.acked_counter, m._last_ack,
            m._last_body_ack, m._receive_epoch,
            m.outbox.inflight, bytes(a._outbuf), a._buffer_raw)


@pytest.mark.parametrize('allowed', [True, False])
def test_queued_mail_keeps_its_existing_turn_permission(allowed):
    m, a = answering(data='body')
    a.on_host_data(b'queued mail')
    m.allow_breakin = allowed
    before = ownership(m, a)
    # Class B, rows 35b/36: VE3KPG-40 12-12 19:39Z, K4MSU-80
    # 12:52Z and WS8EOC-40 14:23Z retain U27 across announcements.
    for header, word in (('A', 'U27'), ('B', 'U27'), ('A', 'U27')):
        p = proposal(m, control(m, header=header))
        assert p.state == State.IRS_ANSWER and p.kind == Kind.WORD
        assert p.word == word
        assert p.ack_identity is None and p.ack_reason is None
        assert not p.payload and not m.outbox.inflight
        m.keyed()
        assert ownership(m, a) == before
        assert bytes(a._outbuf) == b'queued mail' and a._buffer_raw == 11
    assert not [e for e in m.link_events if e['event'] in ('turn', 'data-reply-ack')]


@pytest.mark.parametrize('evidence', ['idle', 'invitation'])
def test_queued_mail_requests_on_checked_link_evidence_and_waits_for_grant(evidence):
    m, a = answering(data='body')
    queued = b'queued mail'
    a.on_host_data(queued)
    m.allow_breakin = True
    assert proposal(m, control(m)).word == 'U27'
    m.keyed()
    assert m.state == State.IRS_ANSWER and not m.outbox.inflight
    at = m.last.stream_sample+round(.330*FS)
    status, payload = {'idle': (2, b''), 'invitation': (0x42, b'')}[evidence]
    p = propose_ack(m, ack_frame(at, payload, status, Kind.BODY))
    assert (p.kind, p.state, p.status) == (Kind.BODY, State.IRS_BREAKIN, 0x40)
    assert p.stream_sample == at+round(.920*FS)
    assert not p.payload and not m.outbox.inflight
    assert bytes(a._outbuf) == queued and a._buffer_raw == len(queued)
    m.keyed()
    retry_at = m.last.stream_sample+round(1.25*FS)-m.lead
    m.silence(retry_at)
    retry = m.decide(retry_at)
    assert (retry.kind, retry.state, retry.status) == (Kind.BODY, State.IRS_BREAKIN, 0x40)
    assert not retry.payload and not m.outbox.inflight
    assert bytes(a._outbuf) == queued and a._buffer_raw == len(queued)
    m.keyed()
    # Only a checked BODY grant associated with the keyed request releases the
    # queued bytes into an outbound proposal. They still lack peer ACK credit.
    grant = replace(ack_frame(m.last.stream_sample+round(.330*FS), b'', 0x40, Kind.BODY),
                    responds_to=m.last.stream_sample)
    data = propose_ack(m, grant)
    assert data.kind == Kind.BODY and data.state == State.ISS_DATA_ACK
    assert data.payload == m.outbox.inflight == queued
    assert not a._outbuf and a._buffer_raw == len(queued)
    m.keyed()
    assert m.outbox.inflight == queued and a._buffer_raw == len(queued)


@pytest.mark.parametrize('allowed', [True, False])
def test_answered_counter_repeat_is_acked_again_without_a_turn_request(allowed):
    m, a = answering(data='body')
    a.on_host_data(b'queued mail')
    m.allow_breakin = allowed
    proposal(m, control(m))
    m.keyed()
    p = propose_ack(m, ack_frame(m.last.stream_sample+round(.330*FS),
                                b'ordinary peer bytes', 1, Kind.BODY))
    assert p.kind == Kind.WORD and p.state == State.IRS_ANSWER and not p.payload
    assert not m.outbox.inflight and bytes(a._outbuf) == b'queued mail'


@pytest.mark.parametrize('evidence', ['idle', 'answered-repeat'])
def test_checked_link_evidence_cannot_request_turn_without_breakin_permission(evidence):
    m, a = answering(data='body')
    a.on_host_data(b'queued mail')
    m.allow_breakin = False
    proposal(m, control(m))
    m.keyed()
    status, payload = (2, b'') if evidence == 'idle' else (1, b'ordinary peer bytes')
    p = propose_ack(m, ack_frame(m.last.stream_sample+round(.330*FS),
                                payload, status, Kind.BODY))
    assert p.kind == Kind.WORD and p.state == State.IRS_ANSWER and not p.payload
    m.keyed()
    assert not m.outbox.inflight and bytes(a._outbuf) == b'queued mail'
    assert a._buffer_raw == 11


def replay_1123():
    tx_factory = support.Tx

    def configured(stream):
        tx = tx_factory(stream)
        # 1123 was flown before --p4-word-render, every word at zero offset.
        tx.p4_link_options.p4_word_render = 'off'
        return tx

    with patch.object(support, 'Tx', configured):
        result = support.replay('onair-1003-1123', stop=round(47.2 * FS))
    # The opening came from flight metadata, rather than the live test renderer.
    result['emissions'] = [archived_emission_reference(e) for e in result['emissions']]
    return result


def test_1123_replay_keys_the_flown_words_until_c1_repeats_then_every_slot():
    """Rule 3 / WS8EOC-80 12-17 14:14:47Z: the repeated c1 retains
    its taking V27, as the flight keyed at 29.435 and 31.935. Slots the
    flight left unkeyed key the register: V27 to the unread opening body
    (w0913 493.5). The first unread normal holds X27 and the second draws
    Z27 (row 42)."""
    result = replay_1123()
    original = json.loads((CAPTURES / 'onair-1003-1123' / 'p4-probe.json').read_text())
    emissions = support.prerender(result['emissions'], 'off')
    opening = [{k: v for k, v in e.items() if k in original['emissions'][1]} for e in emissions[:2]]
    flown = list(map(archived_emission_reference, original['emissions'][:2]))
    assert [{k: v for k, v in e.items() if k != 'audio_end'} for e in opening] == [
        {k: v for k, v in e.items() if k != 'audio_end'} for e in flown]
    assert [a['audio_end'] - b['audio_end'] for a, b in zip(opening, flown)] == [0, 88]
    answers = emissions[2:]
    assert all(abs(e['audio_start'] / FS - (21.934 + 1.25 * k)) < .015
               for k, e in enumerate(answers[:11]))
    # Rows 4/35b/36, rule 1: v59/A 33.514 is taken with U27, and its
    # repeats keep U27 only in the announced SL4 long's answer slots,
    # 3.750 s apart from its 34.764 onset at ENTRY_1125's 3.400 long
    # offset (12-12 VE3KPG/K4MSU/WS8EOC). The 47.2 s crop ends before
    # the slot after 45.664.
    assert all(abs(e['audio_start'] / FS - (38.164 + 3.75 * k)) < .015
               for k, e in enumerate(answers[11:]))
    assert len(answers) == 14
    assert [e['word'] for e in answers] == [
        'V27', 'V27', 'V27', 'X27', 'X27', 'Z27', 'X27', 'X27', 'X27', 'V27'] + ['U27']*4


def test_1123_headerless_v59_cannot_reacquire_inside_the_announced_long():
    from hfmodem.shrike import p4oracle
    from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
    capture = CAPTURES / 'onair-1003-1123'
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    previous = next(h for h in recorded['heard'] if h.get('value') == 59
                    and not h['provisional'] and 43 * FS < h['onset_sample'] < 44 * FS)
    later = next(h for h in recorded['heard'] if h.get('value') == 59
                 and not h['provisional'] and 46 * FS < h['onset_sample'] < 47 * FS)
    assert (later['onset_sample'], later['header']) == (2208669, '?')
    audio = support.onair.session.load_wav(str(capture / 'stream.flac'), FS)
    for e in recorded['emissions']:
        audio[e['audio_start']:e['audio_end']] = 0
    field = p4oracle.robust_at(audio, FS, later['onset_sample'] / FS, previous['cfo_hz'])
    assert (field['p4_value'], field['p4_hdr']) == (59, '?')
    rx = P4Receiver(FS, admitted=True)
    rx.observations.append(Observation(Kind.SHORT, FS, 0, previous['onset_sample'],
        previous['onset_sample'], .758, previous['cfo_hz'], previous['coherence'],
        value=59, header='B', placed=True))
    rx.clock = Clock(Expect.PACKET, previous['onset_sample'] + round(1.25 * FS),
                     3.425, 3.75, previous['cfo_hz'])
    before = replace(rx.clock)
    assert rx.read_repeat_short(audio, 0, onset=later['onset_sample']) == []
    assert rx.clock == before and len(rx.observations) == 1


@pytest.mark.parametrize('header', ['A', 'B'])
def test_repeat_after_v59_is_neutral_and_cannot_accept_another_control(header):
    m, a = answering(data='body')
    a.on_host_data(b'queued mail')
    reg = control(m, header=header)
    accepted = proposal(m, reg)
    assert accepted.word == 'U27'
    m.keyed()
    before = ownership(m, a), m._register, m._held_answer
    for shift in (0, 100):
        due = m.last.stream_sample+round(1.25*FS)
        m.silence(due-m.lead, answer_due=due)
        request = m.decide(due-m.lead)
        # B1: the unread slot repeats the held v59 answer without accepting it.
        assert (request.kind, request.state, request.word, request.purpose) == (
            Kind.WORD, State.IRS_ANSWER, accepted.word, None)
        assert request.ack_reason is request.ack_identity is None
        assert (request.peer_control, request.accepted_target) == (59, reg.observation.stream_sample)
        assert not request.current_slot_accepted
        assert not request.payload and not m.outbox.inflight
        m.keyed(due+shift)
        assert (ownership(m, a), m._register, m._held_answer) == before
        assert bytes(a._outbuf) == b'queued mail' and a._buffer_raw == 11
    assert not [e for e in m.link_events if e['event'] in ('turn', 'data-reply-ack')]


def test_waveform_reference_rejects_changed_block():
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    import numpy as np
    from hfmodem.shrike import p4robusttx
    wave = p4robusttx.robust_word('X27').copy()
    reference = fingerprint(wave)
    peak = int(np.argmax(np.abs(wave)))
    wave[max(0, peak - 24):peak + 24] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(wave, reference)


def test_ws8eoc_v13_keeps_x27_across_refused_repeats():
    m, _ = machine(role='irs', breakin='stock', answer_offset=.925)
    for i in range(10):
        at = round((102.826 + i*1.25)*FS)
        obs = Observation(Kind.SHORT, FS, 0, at, at, .758, 0., .95,
                          value=13, header='B' if i else 'A', walsh_peak=64, placed=True)
        answer = proposal(m, RegisteredObservation(obs, Registered.NEW))
        assert answer.word == 'X27'
        if i in (3, 8, 9):
            m.keyed()
        else:
            m.refused('deadline', now=at+round(.870*FS))
    assert m.acked_counter is None
