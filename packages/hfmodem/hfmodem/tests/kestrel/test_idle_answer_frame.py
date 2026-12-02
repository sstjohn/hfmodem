# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The 11-symbol idle answer is answer-stream frame 20, and where it starts on
the stream is each callsign's own.

Every idle answer recorded from a stock station, both roles, starts at the
pair below. Before frame 20 the stream draws frames 14 to 17 onto the BW2300
alphabet whatever the link's bandwidth, so at BW500 and BW2750 the place moves
with the callsign; at BW2300 it is pair 140 for every call.
"""
import pytest

from hfmodem.kestrel.vara import vara_frames as F

CALLER, RESPONDER = 0, 1

# (called, bw, role, pair, recording)
RECORDED = [
    ('WI9YZA', '500', RESPONDER, 136, 'bw500-chat-answer-1018 chat-clean-40-b2a'),
    ('WI9YZA', '500', CALLER, 137, 'bw500-chat-answer-1018 chat-clean-23-a2b; '
                                   '1020 BW500 resend ladders, 26 handbacks'),
    ('W9SSJ', '500', CALLER, 134, 'varac-answer-1020 r4-l13-handover, 2026-10-21 458.205'),
    ('W9SSJ', '500', RESPONDER, 137, '2026-10-20 greeting traces'),
    ('W9SSJ-15', '500', RESPONDER, 137, '2026-10-20 greeting traces'),
    ('W9SSJ-12', '500', RESPONDER, 137, '2026-10-20 greeting traces'),
    ('W9SSJ-1', '500', RESPONDER, 137, '2026-10-20 greeting traces, the held-out call'),
    ('N5YYF', '500', RESPONDER, 135, 'n5yyf-turn-1025 stock-drop-requests and stock-drop-ack B'),
    ('N5YYF', '500', CALLER, 134, 'n5yyf-turn-1025 stock-clean, stock-drop-ack, stock-drop-requests A'),
    ('KI5IXX', '500', CALLER, 135, 'ki5ixx-k5cg-qsy-1025 stock-caller b2a 29.51'),
    ('W9SSJ', '2300', CALLER, 140, 'varac-chat-wide-1022 s2300-caller-idle-11'),
    ('W9SSJ', '2750', CALLER, 141, 'varac-chat-wide-1022 s2750-caller-idle-11'),
    ('WI9YZA', '2750', CALLER, 141, '1020 BW2750 resend ladders, 12 handbacks'),
]


@pytest.mark.parametrize('called,bw,role,pair,recording', RECORDED,
                         ids=[f'{c}-{bw}-{"caller" if r == CALLER else "responder"}'
                              for c, bw, r, *_ in RECORDED])
def test_the_idle_answer_is_where_the_recording_has_it(called, bw, role, pair, recording):
    on_air = F.CONNECTED_ACK_PREAMBLE + F.answer_pairs(called, F._ANSWER_SEED[role], bw, pair)
    assert F.idle_answer(called, bw)[role] == on_air, recording


@pytest.mark.parametrize('called', ['W1AW', 'KC9GHZ', 'K0ABS', 'N0CALL', 'N1CALL', 'VK3XYZ'])
def test_bw2300_keeps_pair_140_for_every_call(called):
    for role in (CALLER, RESPONDER):
        assert F.idle_answer(called, '2300')[role] == F.CONNECTED_ACK_PREAMBLE + F.answer_pairs(
            called, F._ANSWER_SEED[role], '2300', 140)


def test_frames_before_the_wide_ones_are_the_answer_frames():
    """Frames 0 to 13 keep the stream's own alphabet: the continue, NAK and
    grant read every recorded link, so the codebook leaves them where they are."""
    for bw in ('500', '2300', '2750'):
        for role in (CALLER, RESPONDER):
            assert F.answer_frame('KC9GHZ', F._ANSWER_SEED[role], bw, 13) == F.answer_tail(
                'KC9GHZ', F._ANSWER_SEED[role], bw, 13)


def test_an_off_lattice_idle_answer_has_no_pair_offset():
    """W1AW's BW2750 caller form starts between pairs of the uniform stream:
    no fixed offset reproduces it."""
    form = F.idle_answer('W1AW', '2750')[CALLER]
    assert all(form != F.CONNECTED_ACK_PREAMBLE + F.answer_pairs('W1AW', 62, '2750', p)
               for p in range(120, 160))
