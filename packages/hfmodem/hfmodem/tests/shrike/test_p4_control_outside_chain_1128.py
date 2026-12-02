# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""WS8EOC 15:49Z advances past control X27; controls do not join the data chain."""

from dataclasses import replace
from unittest.mock import patch

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.shrike import test_p4_offered_turn_1128 as offered
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_ack_toggle_1110 import registrations, registered, short
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack


CAPTURE = 'onair-20261121T154904071898Z-7a4af208-183f-437b-863f-de1265649081'


def test_ws8eoc_1549_control_then_two_data_advances():
    with patch.dict(offered.CAPTURES, {'ws8eoc-1549': CAPTURE}):
        probe = offered.replay('ws8eoc-1549', 25.95)
    keys = tapes.keyed(probe, 18.)
    assert [(round(k['at'] / FS, 3), k['word']) for k in keys] == [
        (18.179, 'X27'), (21.909, 'X27'), (25.659, 'V27')]
    assert [k['answers_counter'] for k in keys] == [None, 1, 2]


@pytest.mark.parametrize('control', [7, 8, 13, 59])
def test_ws8eoc_1549_data_v27_survives_a_control_and_unread_long(control):
    # Replay the recorded registrations through c2. The actual prefix has
    # data X27 before control X27, so making c1 unread cannot distinguish H1
    # from H2. This synthetic continuation puts a control after c2's V27.
    m, _ = machine(role='irs', normal_ack='x27')

    def answer(reg):
        proposal = propose_ack(m, reg)
        assert proposal is not None
        assert m.keyed() == proposal
        return proposal

    rows = registrations('operator-data/captures/' + CAPTURE, 26 * FS)
    keys = [answer(registered(row)) for row in rows]
    assert [(round(p.stream_sample / FS, 3), p.word) for p in keys[-3:]] == [
        (18.179, 'X27'), (21.909, 'X27'), (25.659, 'V27')]
    onset = m.last.stream_sample + round(.330 * FS)
    reg = short(onset, control)
    reg = replace(reg, observation=replace(reg.observation, placed=True),
                  responds_to=m.last.stream_sample)
    reply = answer(reg)
    assert (reply.word, reply.peer_control) == ('X27', control)
    history = m._ack_chain, m.acked_counter, m._last_ack, m._last_body_ack
    onset = reply.stream_sample + round(.330 * FS)
    unread = replace(ack_frame(onset, b'next', 3, Kind.LONG).observation, frame=None)
    for copy in range(2):
        request = answer(RegisteredObservation(
            replace(unread, stream_sample=onset + copy * round(3.75 * FS)), Registered.NEW))
        assert (request.word, request.purpose, request.peer_control) == (
            'V27', 'repeat-request', None)
        assert request.receive_epoch == m._receive_epoch
        assert request.ack_identity is None and not request.current_slot_accepted
        assert (m._ack_chain, m.acked_counter, m._last_ack, m._last_body_ack) == history
    decoded = answer(ack_frame(onset + round(7.5 * FS), b'next', 3, Kind.LONG))
    assert (decoded.word, decoded.ack_reason) == ('X27', 'new packet after V27')


# K4MSU 2026-11-25 15:05Z: T27 on unread normal-long c2 preceded its repeat.
@pytest.mark.parametrize('scope,expected', [
    ('same-epoch', 'T27'), ('new-epoch', 'T27'), ('v53', 'T27'),
    ('non-toggle', 'U27'), ('cannot-ack', 'V27'), ('unkeyed', 'T27'),
])
def test_data_repeat_selection_keeps_its_scope(scope, expected):
    m, _ = machine(role='irs', long_ack='counter-even-t27' if scope == 'non-toggle'
                   else 'toggle')
    first = propose_ack(m, ack_frame(FS, b'first', 0))
    assert first.word == 'X27'
    if scope == 'unkeyed':
        m.refused('deadline')
    else:
        m.keyed()
    if scope == 'new-epoch':
        m._close_receive_epoch('peer turn')
        m._open_receive_epoch(3 * FS)
    if scope == 'cannot-ack':
        for index in range(2):
            reg = ack_frame((4 + index * 4) * FS, b'long', index, Kind.LONG)
            reg = replace(reg, observation=replace(reg.observation, speedlevel='SL5-long'))
            assert propose_ack(m, reg).word == ('X27' if index == 0 else 'T27')
            m.keyed()
    onset = 13 * FS
    reg = short(onset, 53 if scope == 'v53' else 13)
    assert propose_ack(m, reg) is not None
    m.keyed()
    kind = Kind.NORMAL if scope == 'cannot-ack' else Kind.LONG
    unread = replace(ack_frame(15 * FS, b'unknown', 2, kind).observation,
                     frame=None, speedlevel=None if kind == Kind.NORMAL else 'SL5-long')
    request = m._held_proposal(unread.stream_sample + round(m.t[kind] * FS), unread)
    assert (request.word, request.purpose, request.ack_identity) == (
        expected, 'repeat-request', None)
    assert request.receive_epoch == m._receive_epoch


def test_seeded_data_repeat_survives_a_control_and_form_change():
    m, _ = machine(role='irs')
    m.require_long_crc = True
    unread = replace(ack_frame(FS, b'unknown', 0, Kind.LONG).observation, frame=None)
    request = propose_ack(m, RegisteredObservation(unread, Registered.NEW))
    assert (request.word, request.purpose, request.receive_epoch) == (
        'V27', 'repeat-request', m._receive_epoch)
    m.keyed()
    control = propose_ack(m, short(6 * FS))
    assert (control.word, control.peer_control) == ('X27', 13)
    m.keyed()
    unread = replace(unread, stream_sample=8 * FS, speedlevel='SL5-long')
    request = propose_ack(m, RegisteredObservation(unread, Registered.NEW))
    assert (request.word, request.purpose, request.ack_identity) == (
        'V27', 'repeat-request', None)
    assert m._ack_chain is None


def test_incompatible_historical_repeat_falls_back_to_normal_seed():
    m, _ = machine(role='irs', chain_reset='turn')

    def answer(reg):
        proposal = propose_ack(m, reg)
        assert proposal is not None
        assert m.keyed() == proposal
        return proposal

    for onset, counter, expected in ((48000, 0, 'X27'), (228000, 1, 'T27')):
        reg = ack_frame(onset, b'data', counter, Kind.LONG)
        reg = replace(reg, observation=replace(reg.observation, speedlevel='SL5-long'))
        assert answer(reg).word == expected
    control = short(408000, 13)
    control = replace(control, observation=replace(control.observation, placed=True))
    assert answer(control).word == 'X27'
    unread = replace(ack_frame(468000, b'next', 2).observation, frame=None)
    # T27 cannot ack a NORMAL and the control X27 is outside the chain: seed.
    request = answer(RegisteredObservation(unread, Registered.NEW))
    assert (request.kind, request.stream_sample, request.word, request.purpose) == (
        Kind.WORD, 512160, 'V27', 'repeat-request')


def test_u27_nak_request_leaves_the_chain_start_seed():
    m, _ = machine(role='irs', first_ack='v27', chirp_ack='parity')
    m.require_long_crc = True
    unread = replace(ack_frame(48000, b'first', 0, Kind.CHIRP).observation, frame=None)
    request = propose_ack(m, RegisteredObservation(unread, Registered.NEW))
    assert (request.word, request.purpose) == ('U27', 'repeat-request')
    m.keyed()
    reply = propose_ack(m, ack_frame(228000, b'first', 0, Kind.LONG))
    assert (reply.word, reply.ack_reason) == ('V27', 'chain start')
