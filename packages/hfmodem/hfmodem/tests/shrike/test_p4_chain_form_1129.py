# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Acknowledgement compatibility at receive-form boundaries."""

from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from hfmodem.shrike import p4turn
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_client_turn_1125 import k4msu_1125
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike import test_p4_offered_turn_1128 as offered
from hfmodem.tests.shrike.test_p4_unread_repeat_request_1107 import decide, short
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack


def unread_decode(onset):
    observed = p4turn.P4Turn.observe
    suppressed = []

    def observe(turn, registration, *, now=None):
        packet = registration.observation
        if (packet.kind == Kind.LONG and packet.frame is not None
                and abs(packet.stream_sample / FS - onset) < .04):
            suppressed.append(registration)
            return None
        return observed(turn, registration, now=now)

    return observe, suppressed


def test_k4msu_1125_unread_normal_long_repeats_with_t27():
    observe, suppressed = unread_decode(59.752)
    tape = tapes.tape
    with (patch.object(p4turn.P4Turn, 'observe', observe),
          patch.object(tapes, '_cache', offered.NoCache()),
          patch.object(tapes, 'tape', lambda path: tape(path)[:round(63.4 * FS)])):
        _, probe = k4msu_1125()
    assert suppressed
    keys = [key for key in tapes.keyed(probe, 63., 63.4)
            if key['kind'] == Kind.WORD]
    assert [(key['word'], key.get('answers_counter')) for key in keys] == [('T27', None)]
    assert abs(keys[0]['at'] / FS - 63.152) < .03


def test_ws8eoc_1128_0513_unread_normal_long_repeats_with_t27():
    capture = 'onair-20261128T051302448833Z-6ddb9573-1501-4579-85be-731bd1cfbbdc'
    observe, suppressed = unread_decode(16.010)
    with (patch.dict(offered.CAPTURES, {'ws8eoc-0513': capture}),
          patch.object(p4turn.P4Turn, 'observe', observe)):
        probe = offered.replay('ws8eoc-0513', 19.7)
    assert suppressed
    keys = [key for key in tapes.keyed(probe, 19.3, 19.5)
            if key['kind'] == Kind.WORD]
    assert [(round(key['at'] / FS, 3), key['word'], key.get('answers_counter'))
            for key in keys] == [(19.410, 'T27', None)]


def test_k4msu_1128_1655_unread_form_changes_skip_c2():
    capture = 'onair-20261128T165528772831Z-26316668-2d11-40e8-ade0-a74ab50926b2'
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    heard = [(round(h['onset_sample'] / FS, 3), h['form'],
              h['status'] & 3 if h.get('status') is not None else None)
             for h in recorded['heard'] if h['kind'] in ('normal', 'long')
             and h['outcome'] in ('confirmed', 'expired')
             and 33. < h['onset_sample'] / FS < 50.]
    assert heard == [
        (34.759, 'normal-long', None),
        (38.509, 'normal-long', None),
        (46.010, 'robust-long', None),
        (49.760, 'robust-long/SL4', 3),
    ]
    keys = [(round(k['at'] / FS, 3), k['word']) for k in recorded['link_events']
            if k.get('event') == 'Keyed' and k.get('kind') == 'word'
            and 38. < k['at'] / FS < 50.]
    assert keys == [(38.159, 'T27'), (41.909, 'T27'), (45.660, 'T27'),
                    (49.410, 'V27')]


def test_ws8eoc_1027_0634_long_form_is_unclassified_and_c2_is_lost():
    capture = 'onair-20261027T063407663476Z-3435ae7d-f8b1-4b34-b8ea-b1b8e916e6f1'
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    keys = [(round(k['at'] / FS, 3), k['word']) for k in recorded['link_events']
            if k.get('event') == 'Keyed' and k.get('kind') == 'word'
            and 19. < k['at'] / FS < 36.]
    assert keys == [(19.433, 'V27'), (20.683, 'V27'), (24.412, 'V27'),
                    (28.163, 'V27'), (31.913, 'V27'), (35.663, 'V27')]
    heard = [(round(h['onset_sample'] / FS, 3), h['kind'], h.get('form'),
              h['status'] & 3 if h.get('status') is not None else None)
             for h in recorded['heard'] if h['kind'] in ('normal', 'long')
             and h.get('status') is not None and 18. < h['onset_sample'] / FS < 33.]
    assert heard == [(18.513, 'normal', None, 1),
                     (32.263, 'long', None, 3)]


def test_k4msu_1125_live_unread_c2_repeats_and_replay_reads_it():
    """K4MSU 11-25 15:05Z: live c2 repeats after T27; replay reads its first copy."""
    capture = 'onair-20261125T150545547960Z-a6dbde1e-617e-4937-aee5-935e52dafd73'
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    live = [key for key in recorded['link_events'] if key.get('event') == 'Keyed'
            and key.get('kind') == 'word' and 59. <= key['at'] / FS < 67.]
    assert [(round(key['at'] / FS, 3), key['word'], key.get('answers_counter'))
            for key in live] == [
        (59.428, 'X27', 1),
        (63.152, 'T27', None),
        (66.901, 'X27', 2),
    ]
    first = [h for h in recorded['heard'] if h.get('kind') == 'long'
             and h.get('outcome') == 'new' and 59.7 < h['onset_sample'] / FS < 59.8]
    repeated = [h for h in recorded['heard'] if h.get('kind') == 'long'
                and h.get('outcome') == 'confirmed'
                and 63.4 < h['onset_sample'] / FS < 63.6]
    assert len(first) == len(repeated) == 1
    assert first[0].get('status') is None and repeated[0]['status'] & 3 == 2
    _, probe = k4msu_1125()
    keys = [key for key in tapes.keyed(probe, 63., 63.4)
            if key['kind'] == Kind.WORD]
    assert [(key['word'], key.get('answers_counter')) for key in keys] == [('X27', 2)]


def test_ws8eoc_1128_unread_robust_long_requests_repeat():
    """WS8EOC 11-28 16:49Z: unread robust-long, a gap, then decoded c0."""
    probe = offered.replay('ws8eoc-repeat-word', 49.5)
    keys = tapes.keyed(probe, 42., 49.5)
    assert [(round(key['at'] / FS, 3), key['word'], key.get('answers_counter'))
            for key in keys if key['kind'] == Kind.WORD] == [
        (45.658, 'V27', None),
        (49.408, 'X27', 0),
    ]


def test_k4spb_1114_unread_robust_long_then_decoded_c3():
    """K4SPB 11-14 05:11Z: unread longs request V27 before c3."""
    capture = 'onair-20261114T051147493217Z-5e953a6c-b9f9-4a64-b262-a275de796517'
    with patch.dict(offered.CAPTURES, {'k4spb-form': capture}):
        probe = offered.replay('k4spb-form', 86.2)
    keys = tapes.keyed(probe, 51., 86.2)
    selected = [(round(key['at'] / FS, 3), key['word'], key.get('answers_counter'))
                for key in keys if key['kind'] == Kind.WORD
                and any(abs(key['at'] / FS - at) < .02 for at in (51.91, 55.66, 59.41, 85.66))]
    assert [(word, counter) for _, word, counter in selected] == [
        ('V27', None), ('V27', None), ('X27', 3), ('V27', 0)]
    assert all(abs(actual - expected) < .015 for (actual, _, _), expected in zip(
        selected, (51.910, 55.660, 59.410, 85.660)))


def test_normal_copy_after_t27_receives_a_compatible_word():
    """Synthetic: a T27-answered normal long c1 returns as NORMAL c1."""
    turn, _ = machine(role='irs')

    def normal_long(at, counter):
        registration = ack_frame(at, b'packet', counter, Kind.LONG)
        return replace(registration, observation=replace(
            registration.observation, speedlevel='SL5-long'))

    words = []
    for registration in (normal_long(FS, 0), normal_long(5 * FS, 1),
                         ack_frame(9 * FS, b'packet', 1)):
        proposal = propose_ack(turn, registration)
        assert proposal is not None and turn.can_key(proposal)
        words.append(turn.keyed().word)
    assert words == ['X27', 'T27', 'X27']


def test_unread_chirp_after_t27_keeps_compatible_history():
    """Synthetic: an unread CHIRP after long c1/T27 receives V27."""
    turn, _ = machine(role='irs')

    def normal_long(at, counter):
        registration = ack_frame(at, b'packet', counter, Kind.LONG)
        return replace(registration, observation=replace(
            registration.observation, speedlevel='SL5-long'))

    words = []
    for registration in (normal_long(FS, 0), normal_long(5 * FS, 1)):
        proposal = propose_ack(turn, registration)
        assert proposal is not None and turn.can_key(proposal)
        words.append(turn.keyed().word)
    unread = replace(ack_frame(9 * FS, b'unknown', 2, Kind.CHIRP).observation,
                     frame=None)
    turn.observe(RegisteredObservation(unread, Registered.NEW))
    answer = turn.decide(9 * FS + round(turn.t[Kind.CHIRP] * FS) - turn.lead)
    assert answer is not None and turn.can_key(answer)
    words.append(turn.keyed().word)
    assert words == ['X27', 'T27', 'V27']


def _words_then_unread(turn, read, unread_kind, unread_form=None):
    words = []
    for registration in read:
        proposal = propose_ack(turn, registration)
        assert proposal is not None and turn.can_key(proposal)
        words.append(turn.keyed().word)
    at = read[-1].observation.stream_sample + 4 * FS
    unread = replace(ack_frame(at, b'unknown', 9, unread_kind).observation, frame=None)
    if unread_form is not None:
        unread = replace(unread, speedlevel=unread_form)
    turn.observe(RegisteredObservation(unread, Registered.NEW))
    answer = turn.decide(at + round(turn.t[unread_kind] * FS) - turn.lead)
    assert answer is not None and turn.can_key(answer)
    words.append(turn.keyed().word)
    return words


def test_unread_robust_after_a_t27_ack_keeps_the_base_word():
    """Synthetic, unpinned: base behaviour. Normal-long c0 X27, c1 T27, then an
    unread robust long repeats T27, as it did before the crossover change."""
    turn, _ = machine(role='irs')
    read = [ack_frame(FS * (1 + 4 * i), b'packet', i, Kind.LONG) for i in (0, 1)]
    read = [replace(r, observation=replace(r.observation, speedlevel='SL5-long')) for r in read]
    assert _words_then_unread(turn, read, Kind.LONG) == ['X27', 'T27', 'T27']


def test_crossover_t27_needs_the_flown_chain_reset():
    """Synthetic, unpinned: with chain_reset=turn alone (not the turn,form the
    K4MSU 11-25 flights used) an unread normal long after NORMAL X27 keeps X27."""
    turn, _ = machine(role='irs', chain_reset='turn')
    words = _words_then_unread(turn, [ack_frame(FS, b'normal', 0)], Kind.LONG, 'SL5-long')
    assert words == ['X27', 'X27']


@pytest.mark.parametrize('first_ack, late_kind, prefix, request_word, deferred_word, next_word', [
    ('x27', Kind.NORMAL, ('X27', 'T27'), 'V27', 'X27', 'V27'),
    ('v27', Kind.NORMAL, ('V27', 'X27', 'T27'), 'X27', 'V27', 'X27'),
    ('x27', Kind.LONG, ('X27',), 'T27', 'X27', 'T27'),
    ('v27', Kind.LONG, ('V27', 'X27'), 'T27', 'V27', 'X27'),
])
def test_late_decode_after_t27_credits_the_packet_ack(
        first_ack, late_kind, prefix, request_word, deferred_word, next_word):
    """Synthetic: a deferred answer moves the next packet past an unread request."""
    turn, _ = machine(role='irs', ack_flip=0, first_ack=first_ack)

    def normal_long(at, counter, data=b'packet', header='A'):
        registration = ack_frame(round(at * FS), data, counter, Kind.LONG, header)
        return replace(registration, observation=replace(
            registration.observation, speedlevel='SL5-long'))

    for counter, expected in enumerate(prefix):
        registration = (normal_long(1 + 3.75 * counter, counter)
                        if late_kind == Kind.NORMAL else
                        ack_frame(round((1 + 3.75 * counter) * FS), b'packet', counter))
        proposal = propose_ack(turn, registration)
        assert proposal is not None and turn.can_key(proposal)
        assert turn.keyed().word == expected

    at = round((9.73 + 3.75 * (len(prefix) - 2)) * FS)
    control = propose_ack(turn, short(at - round(1.25 * FS), 13))
    assert control is not None and turn.can_key(control)
    assert (turn.keyed().word, control.peer_control) == ('X27', 13)
    turn._held_answer = None

    counter = len(prefix) - 1 if late_kind == Kind.NORMAL else len(prefix)
    read = (ack_frame(at, b'packet', counter) if late_kind == Kind.NORMAL
            else normal_long(at / FS, counter))
    unread = replace(read.observation, frame=None)
    turn.observe(RegisteredObservation(unread, Registered.NEW))
    cycle = 3.75 if late_kind == Kind.LONG else 1.25
    due = at + round(turn.t[late_kind] * FS)
    request = turn.decide(due - turn.lead) if late_kind == Kind.LONG else decide(turn, at)
    assert (request.word, request.purpose) == (request_word, 'repeat-request')
    assert turn.keyed().word == request_word

    turn.observe(replace(read, outcome=Registered.ENRICHED, replaced=unread),
                 now=due + round(.1 * FS) if late_kind == Kind.LONG else at + FS)
    deferred = turn.decide(due + round(cycle * FS) - turn.lead)
    assert deferred.word == deferred_word
    assert turn.keyed().word == deferred_word
    assert turn._moved_by(counter) == deferred_word

    next_at = at + round(2 * cycle * FS)
    next_read = (ack_frame(next_at, b'next', counter + 1)
                 if late_kind == Kind.NORMAL else normal_long(next_at / FS, counter + 1, b'next'))
    next_packet = propose_ack(turn, next_read)
    assert next_packet is not None and turn.can_key(next_packet)
    assert turn.keyed().word == next_word
    for offset in (cycle, 2 * cycle):
        repeat_at = next_at + round(offset * FS)
        repeat_read = (ack_frame(repeat_at, b'next', counter + 1, header='B')
                       if late_kind == Kind.NORMAL else
                       normal_long(repeat_at / FS, counter + 1, b'next', 'B'))
        repeated = propose_ack(turn, repeat_read)
        assert repeated is not None and turn.can_key(repeated)
        assert turn.keyed().word == next_word
