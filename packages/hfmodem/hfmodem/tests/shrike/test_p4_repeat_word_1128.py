# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import replay
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack


def test_ws8eoc_unread_long_rekeys_the_last_data_answer():
    probe = replay('ws8eoc-repeat-word', 45.72)
    keys = tapes.keyed(probe)
    assert [(key['kind'], key['word']) for key in keys] == (
        [(Kind.WORD, 'V27'), (Kind.WORD, 'X27')] + [(Kind.WORD, 'V27')] * 17
        + [(Kind.WORD, 'X27')] * 4 + [(Kind.WORD, 'V27')])
    assert all(abs(key['at'] / FS - (14.434 + index * 1.25)) < .015
               for index, key in enumerate(keys[:-1]))
    assert abs(keys[-1]['at'] / FS - 45.658) < .015
    assert keys[-1]['purpose'] == 'repeat-request'


def test_k4msu_repeat_requests_rekey_the_last_data_answer():
    # K4MSU 2026-11-28 16:55Z: c1 0x01 was acked V27 at 34.436. The flight,
    # under host load, missed the 34.760 long and keyed T27 then V27, and the
    # gateway skipped to c3. The replay reads that long (c2) and acks it X27,
    # so each later unread long must re-key X27, the last data answer.
    probe = replay('k4msu-repeat-word', 45.72)
    keys = [key for key in tapes.keyed(probe) if 38.1 <= key['at'] / FS <= 45.7]
    assert [(key['kind'], key['word'], key.get('purpose')) for key in keys] == [
        (Kind.WORD, 'X27', None),
        (Kind.WORD, 'X27', 'repeat-request'),
        (Kind.WORD, 'X27', 'repeat-request')]
    assert all(abs(key['at'] / FS - expected) < .015
               for key, expected in zip(keys, [38.159, 41.909, 45.660]))


@pytest.mark.parametrize('kind,speedlevel', [
    (Kind.NORMAL, None), (Kind.BODY, None), (Kind.LONG, None),
    (Kind.LONG, 'SL5-long'),
])
@pytest.mark.parametrize('last_word', ['X27', 'V27'])
def test_unread_packet_rekeys_data_despite_the_last_control_answer(kind, speedlevel, last_word):
    m, _ = machine(role='irs', normal_ack='toggle')
    propose_ack(m, ack_frame(FS, b'first', 0))
    m.keyed()
    propose_ack(m, ack_frame(2 * FS, b'second', 1))
    assert m.keyed().word == 'V27'
    if last_word == 'X27':
        for value in (8, 59):
            onset = m.last.stream_sample + round(.330 * FS)
            control = Observation(Kind.SHORT, FS, 0, onset, onset, .758, 0., .95,
                                  value=value, header='A', walsh_peak=64, placed=True)
            m.observe(RegisteredObservation(control, Registered.NEW,
                                            responds_to=m.last.stream_sample),
                      now=onset + round(.920 * FS) - m.lead)
            answer = m.decide(onset + round(.920 * FS) - m.lead)
            assert answer.word == 'X27' and answer.peer_control == value
            m.keyed()
    onset = m.last.stream_sample + round(1.25 * FS)
    unread = replace(ack_frame(onset, b'unknown', 2, kind).observation,
                     frame=None, speedlevel=speedlevel)
    m.observe(RegisteredObservation(unread, Registered.NEW),
              now=onset + round(m.t[kind] * FS) - m.lead)
    proposal = m.decide(onset + round(m.t[kind] * FS) - m.lead)
    assert (proposal.kind, proposal.word, proposal.purpose) == (
        Kind.WORD, 'V27', 'repeat-request')


def test_a_repeat_request_is_repeated_across_a_long_form_change():
    m, _ = machine(role='irs')
    m.require_long_crc = True
    words = []
    for onset, speedlevel in ((FS, None), (round(4.75 * FS), 'SL5-long')):
        unread = replace(ack_frame(onset, b'unknown', 0, Kind.LONG).observation,
                         frame=None, speedlevel=speedlevel)
        due = onset + round(m.t[Kind.LONG] * FS)
        m.observe(RegisteredObservation(unread, Registered.NEW), now=due - m.lead)
        proposal = m.decide(due - m.lead)
        assert (proposal.stream_sample, proposal.purpose) == (due, 'repeat-request')
        words.append(m.keyed().word)
    assert words == ['V27', 'V27']


def test_decoded_long_after_control_and_repeat_toggles_the_data_chain():
    m, _ = machine(role='irs', normal_ack='parity')

    def answer(reg):
        obs = reg.observation
        due = obs.stream_sample + round(m.t[obs.kind] * FS)
        m.observe(reg, now=due - m.lead)
        proposal = m.decide(due - m.lead)
        assert m.keyed() == proposal
        return proposal

    assert answer(ack_frame(48000, b'first', 1, Kind.LONG)).word == 'X27'
    assert answer(ack_frame(228000, b'second', 2, Kind.LONG)).word == 'V27'
    control = Observation(Kind.SHORT, FS, 0, 407040, 407040, .758, 0., .95,
                          value=13, header='A', walsh_peak=64, placed=True)
    proposal = answer(RegisteredObservation(control, Registered.NEW,
                                            responds_to=m.last.stream_sample))
    assert (proposal.word, proposal.peer_control) == ('X27', 13)
    history = m._ack_chain, m.acked_counter, m._last_ack, m._last_body_ack
    unread = replace(ack_frame(467040, b'unknown', 3, Kind.LONG).observation,
                     frame=None)
    request = answer(RegisteredObservation(unread, Registered.NEW))
    assert (request.word, request.purpose, request.ack_identity) == (
        'V27', 'repeat-request', None)
    assert (m._ack_chain, m.acked_counter, m._last_ack, m._last_body_ack) == history

    decoded = answer(ack_frame(647040, b'third', 3, Kind.LONG))
    assert (decoded.word, decoded.ack_reason) == ('X27', 'new packet after V27')
    repeated = answer(ack_frame(827040, b'third', 3, Kind.LONG))
    assert (repeated.word, repeated.ack_reason) == ('X27', 'repeat keeps X27')
