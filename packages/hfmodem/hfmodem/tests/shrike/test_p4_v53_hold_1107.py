# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
# Class B, rows 35b/36: VE3KPG-40 12-12 19:39Z, K4MSU-80
# 12:52Z and WS8EOC-40 14:23Z retain U27 across announcements.
import pytest

from hfmodem.shrike.p4observation import Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, body, machine
from hfmodem.tests.shrike.test_p4_v53_0929 import control

CYCLE = 180000


def irs(**options):
    m, arq = machine(**options)
    m.state = State.IRS_ANSWER
    return m, arq


def copy(m, k, header=None):
    """The k-th v53 copy (0-based), stock shape: A first, B after."""
    at = FS + k*CYCLE
    m.observe(RegisteredObservation(control(at, header=header or ('A' if k == 0 else 'B')),
                                    Registered.NEW), now=at+round(.81*FS))
    due = at+44160
    if m._announced_phase is not None:
        first = m._announced_phase.onset+round(m.t[m._announced_phase.kind]*FS)
        due = first+round((due-first)/CYCLE)*CYCLE
    p = m.decide(due-m.lead)
    if p is not None and p.state == State.IRS_ANSWER:
        assert (p.stream_sample, p.peer_control) == (due, 53)
    return p


def retained(n, first='U27'):
    return ['U27'] * n


def words(m, n):
    out = []
    for k in range(n):
        p = copy(m, k)
        out.append(p.word)
        m.keyed()
    return out


def test_default_answers_u27_until_the_hold_bound():
    m, _ = irs()
    assert words(m, 23) == retained(23)
    assert m.state == State.IRS_ANSWER


def test_unchanged_hold_keeps_answering_at_its_bound():
    m, _ = irs(v53_hold=6)
    assert words(m, 5) == retained(5)
    p = copy(m, 5)
    # Class B / row 34, WS8EOC 11-07's 41 v53 copies: the former
    # six-copy close was local policy, not a stock limit. Standing rule.
    assert m.state == p.state == State.IRS_ANSWER
    assert p.word == retained(6)[-1] and m.close_context is None
    exit_ = [e for e in m.link_events if e['event'] == 'v53-hold-exit']
    assert [(e['copies'], e['action']) for e in exit_] == [(6, 'answer')]


def test_default_bound_keeps_answering_a_41_copy_hold():
    m, _ = irs()
    words(m, 23)
    p = copy(m, 23)
    # Class B / row 34, WS8EOC-80 12-11 06:02Z: 24 decoded
    # v53s cannot authorize the former untaped count close. Standing rule.
    assert m.state == p.state == State.IRS_ANSWER
    assert p.word == retained(24)[-1] and m.close_context is None
    assert [e['action'] for e in m.link_events if e['event'] == 'v53-hold-exit'] == ['answer']


def test_queued_mail_breaks_in_at_the_bound():
    m, arq = irs(v53_hold=4)
    m.allow_breakin = True
    arq.on_host_data(b'mail remains queued')
    words(m, 3)
    p = copy(m, 3)
    assert p.state == State.IRS_BREAKIN
    assert m.state != State.DOWN
    assert [e['action'] for e in m.link_events if e['event'] == 'v53-hold-exit'] == ['break-in']


def test_progress_restarts_the_count():
    m, _ = irs(v53_hold=4)
    words(m, 3)
    m.observe(body(FS+3*CYCLE), now=FS+3*CYCLE+round(.81*FS))
    assert not m._unsupported_copies
    for k, expected in zip(range(4, 7), retained(3, first='X27')):
        assert copy(m, k).word == expected
        m.keyed()
    assert m.state == State.IRS_ANSWER


def test_zero_holds_to_the_link_timeout():
    m, _ = irs(v53_hold=0)
    assert words(m, 60) == retained(60)


@pytest.mark.parametrize('bad', [dict(v53_hold=-1)])
def test_negative_bounds_are_refused(bad):
    with pytest.raises(ValueError):
        machine(**bad)
