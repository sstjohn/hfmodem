# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""K4MSU 40 m 12-07 04:33Z: its opening body went unread, and it stepped down
v8, v59, v58, v57 under a V27 we keyed in every slot."""

import json

import pytest

from hfmodem.shrike.p4receiver import Kind
from hfmodem.shrike.p4turn import ANSWER_S, LONG_ANSWER_S, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_ack_toggle_1110 import registered
from hfmodem.tests.shrike.test_p4turn import FS, machine, word

CAPTURE = 'onair-20261207T043301310111Z-8fa00008-b6c9-4f3b-a8cc-44ae4db62091'
CYCLE = round(1.25 * FS)


FLYING = dict(breakin='stock', answer_offset=ANSWER_S, long_answer_offset=LONG_ANSWER_S)


@pytest.mark.parametrize('entry', [{}, FLYING], ids=['entry-1125', 'flying'])
def test_shorts_after_an_unread_opening_body_draw_x27_v27_then_u27_as_receiver(entry):
    tape = json.loads(require_input(OPERATOR_DATA / 'captures' / CAPTURE / 'p4-probe.json').read_text())
    head = next(h for h in tape['heard'] if h['word'] == 'Y27' and not h['provisional'])
    shorts = [h for h in tape['heard'] if h['kind'] == 'short' and h['onset_sample'] < 86 * FS]
    m, _ = machine(**entry)
    m.seed_opening(tape['emissions'][:2], [], values=(7, 38))
    onset = head['onset_sample']
    m.observe(word('Y27', onset, responds_to=head['responds_to']), now=onset + round(.81 * FS))
    held = m.decide(onset + round(m.t[Kind.BODY] * FS) - m.lead)
    assert (held.word, held.purpose) == ('V27', 'repeat-request')
    m.keyed()
    answers = []
    while shorts:
        due = m.last.stream_sample + CYCLE
        row = shorts[0] if shorts[0]['onset_sample'] < due else None
        if row is None:
            m.silence(due - m.lead, answer_due=due)
        else:
            shorts.pop(0)
            m.observe(registered(row), now=row['onset_sample'] + round(.81 * FS))
        answer = m.decide(due - m.lead)
        # A short's answer follows its onset; a silent slot's follows our last word.
        assert answer.kind == Kind.WORD and abs(answer.stream_sample - due) < round(.03 * FS)
        if row is not None:
            answers.append((row['value'], row['header'], answer.word))
        elif answers:
            assert answer.word == answers[-1][2]
        m.keyed()
    # The v8 repeat draws the other plain word (mon 4064.474 X27, 4068.219
    # V27); shorts from 48 draw U27 (o0802 1722.410), and X27 behind our U27
    # (WS8EOC-80 12-11 06:02Z).
    assert answers[:4] == [(8, 'A', 'X27'), (8, 'B', 'V27'), (59, 'A', 'U27'), (59, 'B', 'X27')]
    assert {value for value, _, _ in answers} == {8, 59, 58, 57}
    replies = [reply for *_, reply in answers[2:]]
    assert set(replies) == {'U27', 'X27'} and all(a != b for a, b in zip(replies, replies[1:]))
    assert m.state == State.IRS_ANSWER
