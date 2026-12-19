# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike.onair import _p4_link_due
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import Kind, State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_flights_1211 import keyed
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import BASE, FS
from hfmodem.tests.shrike.test_p4turn import body, machine, word

NAME = 'ws8eoc-80-1213-0055'
CAPTURE = 'onair-20261213T005546660616Z-9c5b188d-a4ec-4e5d-ab2e-f007812a7ae8-recovered'
PROPOSAL = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 86980144\r; WS8EOC DE W9SSJ (EN63BC)\r'
            b'FC EM A7K8J6WTIYPX 575 429 0\rF> 58\r')


def n(seconds):
    return round(seconds * FS)


def granted(chirp=78.518271, request=105.961562):
    m, a = machine(data='chirp', breakin='stock', answer_offset=.925,
                   long_answer_offset=3.425)
    a.on_host_data(b'offered')
    m._opening = m._first_data = False
    m._data(n(request) - n(3.425))
    sent = m.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True)
    old = body(n(chirp)).observation
    rx.observations.append(Observation(Kind.CHIRP, FS, 0, n(chirp), n(chirp),
                                       3.3, 0., .9, frame=old.frame))
    rx.clock = Clock(Expect.WORD, n(request), 3.425, 3.75, 0.)
    rx.peer_onset = n(chirp)
    rx.note_emission(Emission(sent.kind, Role.ISS, sent.stream_sample, 3.3))
    m.observe(word('Y27', n(request), extent=.8, responds_to=sent.stream_sample))
    p = m.decide(n(request + .925) - m.lead)
    assert (p.kind, p.word, p.state) == (Kind.WORD, 'V27', State.IRS_ANSWER)
    grant = m.keyed()
    assert (grant.purpose, grant.current_slot) == ('peer-grant', n(request))
    rx.note_emission(Emission(grant.kind, Role.IRS, grant.stream_sample, .244),
                     peer_request=grant.current_slot)
    return m, rx, n(request)


@pytest.mark.parametrize('chirp,asked', [(78.518271, 105.961562), (67.266, 91.6116)])
def test_row26_after_our_grant_the_peer_raster_is_its_request_plus_1250ms(chirp, asked):
    _, rx, onset = granted(chirp, asked)
    assert rx.clock.expects == Expect.PACKET
    assert rx.clock.cycle_s == 1.25
    assert rx.clock.next_due == onset + n(1.25)


def test_rule1_the_slot_after_our_grant_is_answered():
    m, rx, request = granted()
    for k in range(1, 4):
        assert rx.clock.next_due == request + k * n(1.25)
        due = _p4_link_due(m, {}, rx.clock.next_due, .925,
                           rx.clock.next_due, m.lead, False)
        assert due == m.last.stream_sample + n(1.25)
        # Row 34/rule 1: an unread slot repeats the grant word on the peer's raster.
        m.silence(due - m.lead, answer_due=due)
        p = m.decide(due - m.lead)
        assert (p.kind, p.word, p.stream_sample) == (Kind.WORD, 'V27', due)
        sent = m.keyed()
        rx.note_emission(Emission(sent.kind, Role.IRS, sent.stream_sample, .244))


def test_row33_a_new_v13_on_the_granted_raster_changes_v27_to_x27():
    m, rx, request = granted()
    onset = request + n(1.25)
    short = Observation(Kind.SHORT, FS, 0, onset, onset, .76, 0., .7,
                        value=13, header='A', placed=True, walsh_peak=62)
    m.observe(rx.register(short), now=onset + n(.8))
    answer = m.decide(onset + n(.925) - m.lead)
    assert (answer.kind, answer.word, answer.stream_sample) == (Kind.WORD, 'X27', onset + n(.925))


@cache
def flown():
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(flights.CAPTURES, {NAME: CAPTURE}), \
            patch.dict(owed.FLIGHTS, {NAME: 111}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        return owed.replay(NAME, BASE, queue=((80., PROPOSAL),))


@pytest.mark.slow
def test_row26_ws8eoc_0055_after_our_grant_we_key_on_the_request_raster():
    sent = keyed(flown())
    grant = next(e for at, e in sent if at == pytest.approx(106.887, abs=.005))
    assert (grant['kind'], grant['word']) == (Kind.WORD, 'V27')
    first = next(e for at, e in sent if at == pytest.approx(108.137, abs=.005))
    assert (first['kind'], first['word']) == (Kind.WORD, 'V27')
    assert [at for at, _ in sent if abs(at - 109.386) < .005]
    assert not [at for at, _ in sent if abs(at - 109.443) < .005]


# The robust-short coherence knee (0.25) still refuses this v13: Walsh 60 of
# 64 at coherence 0.222. The same refusals stood behind 00:21Z 23.5-33.2 and
# 01:10Z 38.511.
@pytest.mark.xfail(strict=True, reason='robust-short coherence knee refuses v13 at Walsh 60/64')
def test_row33_ws8eoc_0055_v13_after_our_grant_is_read_and_answered_x27():
    probe = flown()
    assert any(r['kind'] == Kind.SHORT and r.get('value') == 13 and not r['provisional']
               and r['onset_sample'] / FS == pytest.approx(108.461, abs=.005)
               for r in probe.heard)
    answer = next(e for at, e in keyed(probe) if at == pytest.approx(109.386, abs=.005))
    assert (answer['kind'], answer['word']) == (Kind.WORD, 'X27')
