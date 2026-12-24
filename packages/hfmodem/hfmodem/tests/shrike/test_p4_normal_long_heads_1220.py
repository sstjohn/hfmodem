# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-80 12-20 04:05Z: unread normal longs placed by their trainings
are copies, and the second draws Z27 (row 42).

V27 keyed at 1113.591 for SL6 c2. Every normal long after it, 1113.916 to
1170.166, placed its trainings at 0.47-0.87 and never read; only those heads
reached the answer decision, never a placed whole field, and we keyed V27 to
each until the link fell silent. Onsets and placement coherences are the
flight's registrations; nothing registered at 1136.416.
"""
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.tests.shrike.test_p4_downfix_1218 import answer, irs
from hfmodem.tests.shrike.test_p4turn import FS

CFO = -0.18868246426772162
HEADS = ((53467972, .738), (53648012, .557), (53827972, .629), (54008015, .719),
         (54187972, .705), (54367969, .657), (54727972, .527), (54908012, .472),
         (55088012, .589), (55268019, .705), (55448015, .752), (55628015, .745),
         (55808015, .872), (55988019, .774), (56167975, .752))


def head(onset, coherence):
    return Observation(Kind.LONG, FS, 0, onset, onset, .85, CFO, coherence,
                       provisional=True, placed=False, lattice=coherence, form='normal-long')


def test_ve3kpg_0405_unread_normal_long_heads_hold_once_then_draw_z27():
    turn, _ = irs('V27')
    words = [answer(turn, head(*h)) for h in HEADS]
    assert words[0].word == 'V27'
    assert words[1].word == 'Z27' and words[1].purpose == 'refuse-form'
    assert {w.word for w in words[2:]} == {'Z27'}
    assert b''.join(turn.delivered) == b''


def test_a_normal_long_head_below_the_candidate_knee_is_no_copy():
    turn, _ = irs('V27')
    words = [answer(turn, head(onset, .44)).word for onset, _ in HEADS[:3]]
    assert words == ['V27'] * 3


# WS8EOC-80 12-20 04:29Z: c3 read at 115.916 (X27) and c0 at 119.666 drew T27;
# the trial's normal longs then placed their trainings at 0.52-0.74 from
# 123.417, never read, and every answer was T27 again.
TRIAL = ((123.417, .739), (127.167, .632), (130.916, .535), (134.666, .586),
         (138.417, .521), (142.167, .618))


def test_ws8eoc_0429_unread_normal_long_trial_is_refused_then_drawn_down():
    from hfmodem.tests.shrike.test_p4_trial_refusal_1220 import climbed, n
    from hfmodem.tests.shrike.test_p4_stayup_1218 import answer as key
    turn = climbed()
    words = [key(turn, n(at), head(n(at), coherence), 'timely').word for at, coherence in TRIAL]
    # S2: T holds the first unread trial copy, the opposite of the saved X27
    # refuses the second, the re-cut's first copy holds and Z27 follows.
    assert words == ['T27', 'V27', 'V27', 'Z27', 'Z27', 'Z27']
