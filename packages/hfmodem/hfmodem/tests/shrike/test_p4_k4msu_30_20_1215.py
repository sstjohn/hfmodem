# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json

import pytest

from hfmodem.shrike import p4oracle
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import (
    Clock, Emission, Expect, P4Receiver, Registered, RegisteredObservation, Role,
)
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORDS = {
    '30': 'onair-20261215T202851268476Z-846a7bfb-76f8-4984-b455-6c53057e4301',
    '20': 'onair-20261215T203324485488Z-0d0b72ba-284c-4bd3-8517-16218e12c579',
}


def n(seconds):
    return round(seconds * FS)


@cache
def recording(band):
    capture = OPERATOR_DATA / 'captures' / RECORDS[band]
    return (json.loads(require_input(capture / 'p4-probe.json').read_text()),
            tape(capture), tape(capture, 'submitted-tx.json'))


def read(rx, audio, at, expect=Expect.PACKET):
    rx.clock = Clock(expect, at, .330 if expect == Expect.PACKET else .925, 1.25, -3.)
    origin = at-n(.12)
    return rx.read_window(audio[origin:at+n(1.04)], origin, whole=True, reacquire=False)


def emitted(band, at):
    result = min(recording(band)[0]['emissions'], key=lambda e: abs(e['audio_start']-n(at)))
    assert result['audio_start']/FS == pytest.approx(at, abs=.002)
    return result


def submitted_body(band, event):
    at = event['audio_start']-2532
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rows = read(rx, recording(band)[2], at)
    body = next(r.observation for r in rows if r.observation.frame)
    assert body.frame.status.byte == event['status']
    assert body.frame.data == bytes.fromhex(event['payload']).ljust(31, b'\x1e')
    return bytes.fromhex(event['payload'])


@pytest.mark.parametrize('key_retry', [False, True])
def test_k4msu_30m_counter_unread_keeps_sender_slot(key_retry):
    _, audio, _ = recording('30')
    rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=-3.)
    rx.enable_hold()
    rows = read(rx, audio, n(157.807250))
    request = next(r.observation for r in rows if r.observation.frame)
    assert request.frame.status.byte == 0x40 and request.frame.data == b'\x1e'*31
    event = emitted('30', 158.732250)
    payload = submitted_body('30', event)
    m, queue = machine(data='long', long_level=3, breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425, prekey_lead=.079)
    m._opening = False
    queue.on_host_data(payload)
    # Class B / row 22: seed the captured 158.732 BODY counter for
    # this unread-answer control. Rows 25/44's renewed-request helper now
    # grants V27 behind a ladder, so it cannot recreate this flown counter.
    m._begin_data_turn(event['audio_start'])
    m._train_initial_data = False
    m._next = replace(m._next, purpose='peer-counter', current_slot=request.stream_sample)
    counter = m.keyed()
    assert (counter.kind, counter.status, counter.payload) == (Kind.BODY, 0, payload)
    rx.note_emission(Emission(Kind.BODY, Role.ISS, counter.stream_sample, .797625,
                             packet_reply=True))
    assert rx.clock.next_due == counter.stream_sample+n(.925)
    first = rx.read_window(audio[n(159.5):n(159.95)], n(159.5), whole=True, reacquire=False)
    assert not [r for r in first if r.observation.frame or r.observation.word]
    due = counter.stream_sample+n(1.25)
    m.silence(due-m.lead, answer_due=due)
    retry = m.decide(due-m.lead)
    # Audit 3 / row 7: a counted BODY repeat carries its keyed retry root.
    assert retry == replace(counter, stream_sample=n(159.982250), repeat=True,
                            retry_of=counter.stream_sample)
    assert m._counter_answer is None and queue.tx_acked_bytes == 0
    if key_retry:
        retry = m.keyed()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, retry.stream_sample, .797625,
                                 packet_reply=True))
        assert m._counter_answer is None
    else:
        m._next = None
    rows = read(rx, audio, n(160.907021), Expect.WORD)
    word = next(r for r in rows if r.observation.word == 'V27' and not r.observation.provisional)
    assert word.responds_to == (retry.stream_sample if key_retry else None)
    m.observe(word, now=word.observation.stream_sample+n(.245))
    assert queue.tx_acked_bytes == 0 and m.state != State.DOWN
    if key_retry:
        p = m.decide(retry.stream_sample+n(1.25)-m.lead)
        assert (p.kind, p.value, p.header, p.stream_sample) == (
            Kind.SHORT, 13, 'A', n(161.232250))
        assert bytes(queue._outbuf) == payload
        for value, header in ((13, 'B'), (49, 'A'), (49, 'B'), (53, 'A'), (53, 'B'), (None, 'A')):
            sent = m.keyed()
            rx.note_emission(Emission(Kind.SHORT, Role.ISS, sent.stream_sample, .330))
            rows = read(rx, audio, sent.stream_sample+n(.925), Expect.WORD)
            word = next(r for r in rows if r.observation.word == 'V27'
                        and not r.observation.provisional)
            assert word.responds_to == sent.stream_sample
            m.observe(word, now=word.observation.stream_sample+n(.245))
            p = m.decide(sent.stream_sample+n(1.25)-m.lead)
            assert p is not None
            assert (p.kind, p.value, p.header) == (
                Kind.SHORT if value is not None else Kind.CHIRP, value, header)
            assert queue.tx_acked_bytes == 0 and m.close_context is None
    else:
        assert m.outbox.inflight == payload


@pytest.mark.parametrize('fallback', [False, True])
def test_k4msu_20m_refused_grant_preserves_request_raster(fallback):
    _, audio, _ = recording('20')
    rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=-3.)
    rx.enable_hold()
    old = read(rx, audio, n(89.108896))
    assert any(r.observation.frame and r.observation.frame.status.byte == 0x40 for r in old)
    m, queue = machine(data='long', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425, prekey_lead=.079)
    m._opening = False
    event = emitted('20', 103.783896)
    m._next = Proposal(Kind.LONG, event['audio_start'], status=event['status'],
                       payload=bytes.fromhex(event['payload']), state=State.ISS_DATA)
    m.keyed()
    heads = []
    for seconds in (107.208396, 108.458542):
        at = n(seconds)
        origin = at-n(.12)
        head = p4oracle.word_at(audio[origin:at+n(.85)], FS, origin,
            at/FS-origin/FS, cfo_hz=-3., whole=True, reacquire=True,
            expected_words=('Y27',), slack_s=.15)
        assert head is not None and head.word == 'Y27' and not head.weak
        heads.append(head)
    m._answer_peer_request(n(108.133396), heads[0].stream_sample)
    assert m._next.purpose == 'peer-grant'
    m.refused('deadline', now=n(108.14))
    assert m._next is None
    m.observe(RegisteredObservation(heads[1], Registered.NEW), now=n(109.30))
    if fallback:
        m._next = None
        grant = m.held_answer(n(109.383542))
    else:
        m._answer_peer_request(n(109.383542), heads[1].stream_sample)
        grant = m._next
    assert (grant.kind, grant.word, grant.purpose, grant.current_slot) == (
        Kind.WORD, 'V27', 'peer-grant', heads[1].stream_sample)
    grant = m.keyed()
    assert m._peer_grant_request is None
    rx.note_emission(Emission(Kind.WORD, Role.IRS, grant.stream_sample, .244, word='V27'),
                     peer_request=grant.current_slot)
    assert rx.clock.next_due/FS == pytest.approx(109.708542, abs=.002)
    assert rx.clock.next_due/FS != pytest.approx(110.358896, abs=.01)
    reads, answers = [], []
    for k in range(17):
        at = rx.clock.next_due
        rows = rx.read_window(audio[at-n(.12):at+n(1.04)], at-n(.12),
                              whole=True, reacquire=False)
        shorts = [r for r in rows if r.observation.kind == Kind.SHORT
                  and r.observation.value is not None and not r.observation.provisional]
        if shorts:
            short = shorts[-1]
            assert short.observation.value == 13
            assert short.observation.stream_sample/FS == pytest.approx(109.708417+k*1.25, abs=.003)
            reads.append(k)
            m.observe(short, now=at+n(.8))
        due = at+n(.925)
        p = m.decide(due-m.lead)
        if p is None:
            m.silence(due-m.lead, answer_due=due)
            p = m.decide(due-m.lead)
        assert p is not None and p.kind == Kind.WORD
        assert p.stream_sample == due or abs(p.stream_sample-due) < n(.003)
        answer = m.keyed()
        assert answer.purpose != 'peer-grant'
        answers.append(answer)
        rx.note_emission(Emission(Kind.WORD, Role.IRS, answer.stream_sample, .244, word=answer.word))
        assert rx.clock.next_due/FS == pytest.approx(109.708417+(k+1)*1.25, abs=.003)
    assert reads == [0, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16]
    for answer in answers:
        for k in range(17):
            onset = n(109.708417+k*1.25)
            assert answer.stream_sample+n(.244) <= onset or answer.stream_sample >= onset+n(.330)
    assert m.state == State.IRS_ANSWER and queue.tx_acked_bytes == 0
